#!/usr/bin/env python3
"""Topology-aware routed execution for the refined SkillCAT TTE stage.

TTE first routes each task on the compiled skill graph, materializes the
corresponding compact skill context, then runs all routed tasks with a unified
task-level scheduler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from react_agent.models import Message, ModelSettings, OpenAIClient  # noqa: E402
from run_spreadsheetbench import create_agent, instance_has_outputs, _serialize_results  # noqa: E402
from scripts.lib.libreoffice_cleanup import (  # noqa: E402
    remove_profile_dirs,
    remove_stale_lock_files,
    scoped_libreoffice_pids,
    terminate_scoped_libreoffice,
)
from spreadsheet_agent.runner import BenchmarkInstance, InstanceResult, SpreadsheetBenchRunner, TestCaseResult  # noqa: E402
from spreadsheetbench_support import load_dataset  # noqa: E402

SPREADSHEET_SKILL_NAMES = ("xlsx", "xlsx-122B", "xlsx-35B")
ROUTER_TIMEOUT_SECONDS = 600.0
ROUTER_TEMPERATURE = 0.0
ROUTER_MAX_TOKENS = 1200
ROUTER_NODE_MAX_CHARS = 520
ROUTER_MAX_WORKERS = 128
DEFAULT_DETERMINISTIC_RECALL_EXTRA = 4
DEFAULT_EMBEDDING_MODEL_PATH = "the_path_of_xxx"
DEFAULT_EMBEDDING_MODEL_NAME = "Qwen3-Embedding-0.6B"
DEFAULT_EMBEDDING_BASE_URL = "http://127.0.0.1:8271/v1"
SEMANTIC_CONSTRAINT_GUARD_ENV = "TTE_ROUTER_SEMANTIC_GUARD"
FORMAT_ONLY_NODE_TITLE_RE = re.compile(
    r"\b(color coding standards|number formatting standards|financial models?)\b",
    flags=re.IGNORECASE,
)
RUNTIME_UNSAFE_NODE_MARKERS = (
    # openpyxl Cell objects do not expose a .formula attribute. Exclude AAE
    # nodes that recommend it so pruning does not amplify faulty guidance.
    "never assign formula strings to .value",
)
RUNTIME_UNSAFE_NODE_REGEXES = (
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.formula\s*="),
    re.compile(r"`?\.formula\s*=`?"),
)
INTENT_ANCHOR_TITLES: dict[str, tuple[str, ...]] = {
    "formula_or_calculation": (
        "critical use formulas not hardcoded values",
        "formula construction rules",
        "critical verify formulas actually evaluated",
        "formula testing strategy",
        "zero formula errors",
    ),
    "existing_workbook_edit": (
        "preserve existing templates when updating templates",
        "sheet name specification",
        "working with openpyxl",
    ),
    "row_column_or_grid_change": (
        "structural change verification row column manipulation",
        "grid integrity rules",
        "final grid validation",
    ),
    "filtering_or_bulk_data": (
        "data analysis with pandas",
        "verify operation impact",
    ),
    "text_or_static_cell_edit": (
        "cell level text operations",
    ),
}
FORMAT_INTENT_ANCHORS = (
    "number formatting standards",
)
COLOR_FORMAT_INTENT_ANCHORS = (
    "color coding standards",
)
HEADER_ANCHORS = (
    "critical header handling",
    "header protection",
)
SEMANTIC_FACET_PATTERNS: dict[str, tuple[str, ...]] = {
    "formula": (
        r"\bformulas?\b",
    ),
    "code": (
        r"\bcode\b",
        r"\bscripts?\b",
        r"\bprogram(?:ming)?\b",
    ),
    "python": (
        r"\bpython\b",
    ),
    "external_tool": (
        r"\bexternal tools?\b",
        r"\btools?\b",
    ),
    "formatting": (
        r"\bformat(?:ting)?\b",
        r"\bstyles?\b",
        r"\blayout\b",
    ),
    "calculator": (
        r"\bcalculators?\b",
    ),
}
EXPLICIT_NEGATION_PATTERNS: dict[str, tuple[str, ...]] = {
    "formula": (
        r"\b(?:do not|don't|without|no|not)\s+(?:use|write|create|insert|generate|a|any|the)?\s*formulas?\b",
        r"\bstatic\s+(?:number|value|result|output)\b",
        r"\bvalue\s+only\b",
    ),
    "code": (
        r"\b(?:do not|don't|without|no)\s+(?:use|write|run|execute|any)?\s*(?:code|scripts?|programming)\b",
    ),
    "python": (
        r"\b(?:do not|don't|without|no)\s+(?:use|run|execute|any)?\s*python\b",
    ),
    "external_tool": (
        r"\b(?:do not|don't|without|no)\s+(?:use|call|invoke|any)?\s*external tools?\b",
    ),
    "formatting": (
        r"\b(?:do not|don't|without|no)\s+(?:change|modify|alter|touch|preserve)?\s*(?:formatting|styles?|layout)\b",
    ),
    "calculator": (
        r"\b(?:do not|don't|without|no)\s+(?:use|any)?\s*calculators?\b",
    ),
}
FORCEFUL_REQUIREMENT_RE = re.compile(
    r"\b(?:always|must|mandatory|required|requires?|critical)\b",
    flags=re.IGNORECASE,
)
ROUTER_FALLBACK_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "onto",
    "cell",
    "cells",
    "row",
    "rows",
    "column",
    "columns",
    "sheet",
    "excel",
    "spreadsheet",
    "data",
    "value",
    "values",
    "output",
    "input",
    "range",
    "using",
    "use",
    "need",
    "want",
    "should",
    "please",
    "create",
    "make",
    "how",
    "can",
}

MARKDOWN_HEADING_BOUNDARY_RE = re.compile(r"(?<!\n)(?P<heading>#{1,6}\s+(?=[A-Za-z0-9`]))")
RUNTIME_CONTEXT_HEADING_BOUNDARY_RE = re.compile(
    r"(?P<prefix>[A-Za-z0-9).!?:`])(?P<heading>#{1,6}\s+(?=[A-Z0-9`]))"
)
SEVERE_GLUED_HEADING_PATTERNS = (
    "TASK_COMPLETE# ",
    ".## Useful Tools",
    "stated### Lookup Patterns",
    "checking### Working with",
    "type checking### Working with",
    "loop.## ",
)


def normalize_markdown_boundaries(text: str) -> str:
    """Repair joined headings when composing a routed skill."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not any(pattern in normalized for pattern in SEVERE_GLUED_HEADING_PATTERNS):
        return normalized.strip()
    normalized = MARKDOWN_HEADING_BOUNDARY_RE.sub(r"\n\n\g<heading>", normalized)
    normalized = "\n".join(
        line for line in normalized.splitlines()
        if not re.fullmatch(r"\s*#{1,6}\s*", line)
    )
    return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def repair_runtime_context_markdown(text: str) -> str:
    """Repair displayed headings without changing topology node selection."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    repaired_lines: list[str] = []
    in_fence = False
    for line in normalized.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if not in_fence:
            line = RUNTIME_CONTEXT_HEADING_BOUNDARY_RE.sub(
                r"\g<prefix>\n\n\g<heading>",
                line,
            )
        repaired_lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(repaired_lines)).strip()


COPY_IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
)


@dataclass(frozen=True)
class RouteDecision:
    instance: dict[str, Any]
    route_id: str
    primary_node_ids: tuple[str, ...]
    selected_node_ids: tuple[str, ...]
    dependency_node_ids: tuple[str, ...]
    foundational_node_ids: tuple[str, ...]
    scores: dict[str, float]
    evidence: dict[str, Any]
    route_reason: str
    loaded_tokens_est: int
    router_mode: str
    router_model: str
    router_response: str = ""
    semantic_guard: dict[str, Any] | None = None


@dataclass(frozen=True)
class RoutedTaskJob:
    index: int
    decision: RouteDecision
    task_label: str
    task_skill_root: Path


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_generation_config(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if "</think>" in stripped:
        stripped = stripped.split("</think>", 1)[1].strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()
    decoder = json.JSONDecoder()
    parsed_candidates: list[dict[str, Any]] = []
    for match in re.finditer(r"\{", stripped):
        try:
            parsed, _ = decoder.raw_decode(stripped[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            if any(key in parsed for key in ("selected_node_ids", "selected_nodes", "nodes")):
                return parsed
            parsed_candidates.append(parsed)
    partial = extract_router_selection_fields(stripped)
    if partial:
        return partial
    if parsed_candidates:
        return parsed_candidates[0]
    raise ValueError("router response does not contain a JSON object")


def extract_router_selection_fields(text: str) -> dict[str, Any]:
    """Recover routing fields from partially malformed JSON.

    Some models emit unescaped quotes in the rationale, invalidating the full
    object while selected_node_ids and node_scores remain valid fragments. TTE
    does not execute the rationale, so recover only fields required for routing.
    """

    decoder = json.JSONDecoder()
    recovered: dict[str, Any] = {}
    for key in ("selected_node_ids", "selected_nodes", "nodes"):
        match = re.search(rf'"{key}"\s*:\s*\[', text)
        if not match:
            continue
        try:
            value, _ = decoder.raw_decode(text[match.end() - 1 :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            recovered["selected_node_ids"] = value
            break
    score_match = re.search(r'"(?:node_scores|scores)"\s*:\s*\{', text)
    if score_match:
        try:
            scores, _ = decoder.raw_decode(text[score_match.end() - 1 :])
        except json.JSONDecodeError:
            scores = None
        if isinstance(scores, dict):
            recovered["node_scores"] = scores
    return recovered


def estimate_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text)))


def slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return value or "route"


def normalize_lookup_text(value: object) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).split())


def answer_position_kind(answer_position: str) -> str:
    text = answer_position or ""
    if ":" in text or "," in text:
        return "range"
    if re.search(r"[A-Za-z]+\d+", text):
        return "cell"
    return ""


# The router needs only lightweight task signals; do not put full workbook
# contents into its prompt.
def inspect_sheet_signals(spreadsheet_dir: Path | None) -> set[str]:
    signals: set[str] = set()
    if spreadsheet_dir is None:
        return signals
    input_files = sorted(spreadsheet_dir.glob("*_input.xlsx"))
    if not input_files:
        input_files = sorted(spreadsheet_dir.glob("*_init.xlsx"))
    if not input_files:
        input_files = [p for p in (spreadsheet_dir / "input.xlsx", spreadsheet_dir / "initial.xlsx") if p.exists()]
    if not input_files:
        return signals

    try:
        import openpyxl

        wb = openpyxl.load_workbook(input_files[0], data_only=False, read_only=False)
        if len(wb.sheetnames) > 1:
            signals.add("multiple sheets")
        for ws in wb.worksheets[:3]:
            if ws.max_row >= 8 or ws.max_column >= 6:
                signals.add("large table")
            values = []
            formulas = 0
            formatted = 0
            blanks = 0
            for row in ws.iter_rows(
                min_row=1,
                max_row=min(ws.max_row, 20),
                min_col=1,
                max_col=min(ws.max_column, 12),
            ):
                for cell in row:
                    value = cell.value
                    values.append(value)
                    if isinstance(value, str) and value.startswith("="):
                        formulas += 1
                    if value is None:
                        blanks += 1
                    if cell.fill.fill_type or cell.font.bold or cell.number_format not in ("General", ""):
                        formatted += 1
            if any(isinstance(v, (int, float)) for v in values if v is not None):
                signals.add("numeric columns")
            if any(isinstance(v, str) and v.strip() for v in values[: max(1, ws.max_column)]):
                signals.add("header row")
            if formulas:
                signals.add("formula cells")
            if blanks:
                signals.add("blank cells")
            if formatted:
                signals.add("formatted cells")
        wb.close()
    except Exception:
        return signals
    return signals


def find_spreadsheet_dir(data_path: Path, instance: dict[str, Any]) -> Path | None:
    data_dir = data_path if data_path.is_dir() else data_path.parent
    instance_id = str(instance["id"])
    spreadsheet_path = str(instance.get("spreadsheet_path", instance_id))
    candidates = [
        data_dir / "spreadsheet" / spreadsheet_path,
        data_dir / spreadsheet_path,
        data_dir / "spreadsheet" / instance_id,
        data_dir / instance_id,
    ]
    return next((path for path in candidates if path.exists()), None)


def instance_context(data_path: Path, instance: dict[str, Any]) -> dict[str, Any]:
    answer_position = str(instance.get("answer_position", "") or "")
    instruction = str(instance.get("instruction", ""))
    instruction_lc = instruction.lower()
    spreadsheet_dir = find_spreadsheet_dir(data_path, instance)
    sheet_signals = sorted(inspect_sheet_signals(spreadsheet_dir))
    answer_kind = answer_position_kind(answer_position)
    if answer_kind == "range":
        sheet_signals.append("answer range")
    elif answer_kind == "cell":
        sheet_signals.append("answer cell")
    task_intents: list[str] = []
    intent_patterns = [
        ("formula_or_calculation", r"\b(formula|calculate|calculation|sumif|sumifs|sumproduct|vlookup|xlookup|lookup|average|countif|recalculate|forecast)\b|\b(if|date)\s*\("),
        ("existing_workbook_edit", r"\b(existing|attached|workbook|worksheet|modify|update|change|edit|fill|write|place|put)\b"),
        ("row_column_or_grid_change", r"\b(insert|delete|remove|move|shift|row|column|range|grid|transpose|split|merge)\b"),
        ("filtering_or_bulk_data", r"\b(filter|exclude|remove rows|delete rows|group|sort|deduplicate|duplicate|criteria|condition)\b"),
        ("formatting", r"\b(format|color|colour|font|bold|percent|percentage|currency|date format|number format|decimal)\b"),
        ("text_or_static_cell_edit", r"\b(text|label|static|replace|rename|cell value|string)\b"),
    ]
    for name, pattern in intent_patterns:
        if re.search(pattern, instruction_lc):
            task_intents.append(name)
    return {
        "instance_id": str(instance.get("id", "")),
        "instruction": instruction,
        "instruction_type": str(instance.get("instruction_type", "") or ""),
        "answer_position": answer_position,
        "answer_position_kind": answer_kind,
        "spreadsheet_dir": str(spreadsheet_dir) if spreadsheet_dir else None,
        "sheet_signals": sorted(set(sheet_signals)),
        "task_intents": task_intents,
    }


def expand_dependencies(selected: list[str], nodes_by_id: dict[str, dict[str, Any]]) -> tuple[list[str], list[str]]:
    expanded = list(selected)
    dependencies: list[str] = []
    seen = set(expanded)

    def add_deps(node_id: str) -> None:
        for dep in nodes_by_id.get(node_id, {}).get("requires") or []:
            if dep not in seen and dep in nodes_by_id:
                seen.add(dep)
                dependencies.append(dep)
                expanded.append(dep)
                add_deps(dep)

    for node_id in list(selected):
        add_deps(node_id)
    return expanded, dependencies


def ordered_unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def topology_foundational_node_ids(
    topology: dict[str, Any],
    nodes_by_id: dict[str, dict[str, Any]],
    *,
    source_tokens: int | None = None,
    always_on_tokens: int | None = None,
) -> list[str]:
    defaults = topology.get("direct_load_defaults") or {}
    if defaults.get("always_include_foundational") is False:
        return []
    candidates = [
        str(node_id)
        for node_id in defaults.get("foundational_node_ids") or []
        if str(node_id) in nodes_by_id
    ]
    if source_tokens is None or always_on_tokens is None or source_tokens <= 0:
        return candidates

    # Foundational nodes come from the final AAE skill and provide a general
    # execution/validation base. Budget nodes together with their DAG
    # dependencies so declared prerequisites are not pruned.
    budget = max(0, source_tokens - max(0, always_on_tokens) - 1)
    selected: list[str] = []
    used = 0
    used_node_ids: set[str] = set()
    for node_id in candidates:
        expanded, _dependencies = expand_dependencies(selected + [node_id], nodes_by_id)
        new_node_ids = [item for item in expanded if item not in used_node_ids]
        tokens = sum(int(nodes_by_id[item].get("content_tokens_est") or 0) for item in new_node_ids)
        if used + tokens > budget:
            continue
        selected.append(node_id)
        used_node_ids.update(new_node_ids)
        used += tokens
    return selected


def node_tokens(nodes_by_id: dict[str, dict[str, Any]], node_id: str) -> int:
    return max(1, int(nodes_by_id.get(node_id, {}).get("content_tokens_est") or 1))


def prune_selected_nodes_to_budget(
    *,
    primary_node_ids: list[str],
    foundational_node_ids: list[str],
    nodes: list[dict[str, Any]],
    nodes_by_id: dict[str, dict[str, Any]],
    always_on_tokens: int,
    source_tokens: int,
) -> tuple[list[str], list[str], list[str]]:
    """Prune routing results to a compact subset of original AAE text.

    Primary nodes and dependencies are retained first; foundational nodes fill
    the remaining space as a stability base. The budget adapts to retrieved
    nodes rather than a fixed context ratio. Node content is never rewritten,
    so TTE remains a pruning operation over the final AAE skill.
    """

    primary = ordered_unique([node_id for node_id in primary_node_ids if node_id in nodes_by_id])
    foundational = ordered_unique([
        node_id for node_id in foundational_node_ids
        if node_id in nodes_by_id and node_id not in primary
    ])
    primary_expanded, primary_dependency_nodes = expand_dependencies(primary, nodes_by_id)
    foundational_expanded, foundational_dependency_nodes = expand_dependencies(foundational, nodes_by_id)
    dependency_nodes = ordered_unique(primary_dependency_nodes + foundational_dependency_nodes)
    primary_set = set(primary)
    dependency_set = set(dependency_nodes)
    foundational_set = set(foundational)
    order = {str(node["id"]): index for index, node in enumerate(nodes)}
    # This adaptive ceiling only prevents degeneration into the full skill;
    # compact contexts come from the retrieved node set itself.
    max_loaded_tokens = max(1, source_tokens - max(0, always_on_tokens) - 1)

    selected: list[str] = []
    used = 0

    def try_add(node_id: str, *, required: bool = False) -> None:
        nonlocal used
        if node_id in selected or node_id not in nodes_by_id:
            return
        tokens = node_tokens(nodes_by_id, node_id)
        if not required and used + tokens > max_loaded_tokens and selected:
            return
        selected.append(node_id)
        used += tokens

    for node_id in primary_expanded:
        # Primary nodes and dependencies form one retrieved capability fragment;
        # missing dependencies often produce incomplete workbooks.
        try_add(node_id, required=node_id in primary_set or node_id in dependency_set)
    for node_id in foundational_expanded:
        try_add(node_id, required=False)

    selected = sorted(set(selected), key=lambda node_id: order.get(node_id, 10_000))
    return (
        selected,
        [node_id for node_id in selected if node_id in dependency_set],
        [node_id for node_id in selected if node_id in foundational_set],
    )


def route_id_for_selected(selected: list[str], nodes_by_id: dict[str, dict[str, Any]]) -> str:
    route_key = "__".join(slugify(nodes_by_id[node_id].get("title") or node_id) for node_id in selected)
    route_hash = hashlib.sha1("||".join(selected).encode("utf-8")).hexdigest()[:8]
    return f"route_{slugify(route_key)[:80]}_{route_hash}"


def compact_node_for_router(node: dict[str, Any], max_chars: int) -> dict[str, Any]:
    def clipped(value: object) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        return text[:max_chars].rstrip()

    rules = [clipped(rule) for rule in node.get("distilled_rules") or [] if str(rule).strip()]
    return {
        "id": str(node["id"]),
        "title": clipped(node.get("title") or node["id"]),
        "summary": clipped(node.get("summary") or ""),
        "tags": node.get("tags") or [],
        "keywords": (node.get("keywords") or [])[:24],
        "requires": node.get("requires") or [],
        "specificity_score": node.get("specificity_score"),
        "generality_score": node.get("generality_score"),
        "rules": rules[:4],
    }


def build_router_messages(
    *,
    context: dict[str, Any],
    nodes: list[dict[str, Any]],
    top_k: int,
    node_max_chars: int,
    foundational_node_ids: list[str],
) -> list[Message]:
    # Core TTE step: retrieve a small relevant set from the AAE skill graph for
    # each task, expand dependencies, and build a task-specific skill context.
    # Automatically included foundational nodes are omitted from the router
    # graph so they do not consume the primary-node budget.
    graph = [compact_node_for_router(node, node_max_chars) for node in nodes]
    payload = {
        "task": context,
        "skill_graph_nodes": graph,
        "selection_budget": {
            "min_nodes": 1,
            "adaptive_max_primary_nodes": top_k,
            "dependency_expansion": "The runtime will add each selected node's requires dependencies automatically.",
            "foundational_nodes": "Execution/protocol foundation nodes are auto-injected and are not listed in skill_graph_nodes.",
        },
        "selection_policy": [
            "Select the AAE source-skill nodes the execution model must see to solve this task reliably.",
            "Optimize for sufficient recall under the primary-node budget: omitting a critical node is worse than including one extra relevant short node.",
            "Cover the actual operation, not just surface words: workbook access/editing, target sheet/cell/range selection, formula behavior, structural edits, formatting, filtering, text operations, and final verification when relevant.",
            "Prefer nodes that prevent known spreadsheet failure modes: wrong sheet, header corruption, shifted grid, formula not recalculated, #REF/#VALUE/#NAME errors, missing output file, and output saved to the wrong path.",
            "Select formatting-only or color-convention nodes only when the user explicitly asks for formatting, colors, dates, percentages, currency, decimals, or when preserving an existing visible format is central to the task.",
            "Prefer task-specific capability nodes; generic execution/protocol nodes are already injected separately.",
            "Avoid broad, contradictory, or risky nodes unless they are necessary for this task's operation.",
        ],
        "task_type_hints": {
            "formula_or_calculation": "If the task asks for Excel formulas, dynamic calculations, SUMIF/SUMPRODUCT/VLOOKUP/XLOOKUP/IF logic, or recalculated values, include formula construction/testing/error-prevention nodes when available.",
            "existing_workbook_edit": "If the task modifies an existing workbook, include nodes for preserving templates, explicit sheet names, openpyxl/editing workflow, and final read-back verification when available.",
            "row_column_or_grid_change": "If the task inserts/deletes/moves rows or columns, maps outputs to columns, or fills a range, include structural/grid/header protection nodes when available.",
            "filtering_or_bulk_data": "If the task filters rows, groups data, removes records, or transforms a table, include dataframe/batch filtering and validation nodes when available.",
            "formatting": "If the task explicitly asks for colors, number formats, dates, percentages, currencies, or visual conventions, include formatting nodes; otherwise do not select formatting-only nodes.",
            "text_or_static_cell_edit": "If the task writes static text or cell-level values, include cell-level editing and verification nodes rather than formula-only nodes unless formulas are requested.",
        },
        "runtime_defaults": {
            "auto_loaded_foundational_node_ids": foundational_node_ids,
            "instruction": "These foundational nodes are injected automatically; select them only when directly task-specific.",
        },
        "return_schema": {
            "task_category": "one compact category label",
            "query_understanding": "short description of the spreadsheet operation required by the task",
            "coverage_check": ["short capability that the selected nodes cover"],
            "selected_node_ids": ["node id from skill_graph_nodes"],
            "node_scores": {"node id": "0.0 to 1.0 relevance score"},
            "rationale": "why these nodes are sufficient and why unrelated nodes were omitted",
        },
    }
    system = (
        "You are the SkillCAT TTE graph router. "
        "Given one task and a topology compiled from the final AAE skill, retrieve a compact but sufficient subset of source-skill nodes. "
        "This routing step controls which AAE skill context will be injected before inference. "
        "Favor task-critical recall over overly aggressive pruning, but keep the task context short and specific. "
        "Return only valid JSON and use node ids exactly as provided."
    )
    user = (
        "Select task-relevant skill graph nodes for this one task. "
        "Do not solve the spreadsheet task. Do not invent node ids. "
        "Read node titles, summaries, keywords, requires, and rules before deciding. "
        "Order selected_node_ids from most essential to least essential; dependencies will be expanded by the runtime. "
        "If two nodes are both relevant, prefer the one that directly prevents a likely failure for this task.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return [Message(role="system", content=system), Message(role="user", content=user)]


def build_router_client(args: argparse.Namespace) -> OpenAIClient:
    generation_config = parse_generation_config(args.router_generation_config)
    return OpenAIClient(
        model=args.router_model,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        cache_path=str(args.router_cache_path) if args.router_cache_path else None,
        use_cache=True,
        generation_config=generation_config or None,
        timeout=ROUTER_TIMEOUT_SECONDS,
    )


def route_model_label(args: argparse.Namespace) -> str:
    if getattr(args, "router_mode", "llm_graph") == "embedding":
        if getattr(args, "embedding_provider", "local") == "openai":
            return f"openai_embeddings:{args.embedding_model}@{args.embedding_base_url}"
        return str(getattr(args, "embedding_model_path", "") or DEFAULT_EMBEDDING_MODEL_PATH)
    return str(args.router_model)


def normalize_llm_selected_ids(parsed: dict[str, Any], nodes_by_id: dict[str, dict[str, Any]], top_k: int) -> list[str]:
    raw = parsed.get("selected_node_ids")
    if raw is None:
        raw = parsed.get("selected_nodes")
    if raw is None:
        raw = parsed.get("nodes")
    if isinstance(raw, dict):
        nested = raw.get("selected_node_ids") or raw.get("node_ids") or raw.get("ids")
        raw = nested if isinstance(nested, list) else list(raw.keys())
    elif isinstance(raw, str):
        raw = [part.strip() for part in re.split(r"[,;]\s*", raw) if part.strip()]
    if not isinstance(raw, list):
        raise ValueError("router JSON must contain selected_node_ids as a list")

    selected: list[str] = []
    for item in raw:
        node_id = str(item.get("id") if isinstance(item, dict) else item).strip()
        if not node_id:
            continue
        if node_id not in nodes_by_id:
            continue
        if node_id not in selected:
            selected.append(node_id)
        if len(selected) >= top_k:
            break
    if not selected:
        raise ValueError("router selected no valid nodes")
    return selected


def normalize_llm_scores(parsed: dict[str, Any], selected: list[str]) -> dict[str, float]:
    raw = parsed.get("node_scores") or parsed.get("scores") or {}
    scores: dict[str, float] = {}
    if isinstance(raw, dict):
        for node_id in selected:
            try:
                scores[node_id] = round(float(raw.get(node_id, 1.0)), 4)
            except (TypeError, ValueError):
                scores[node_id] = 1.0
    else:
        scores = {node_id: 1.0 for node_id in selected}
    return scores


def task_complexity_score(context: dict[str, Any]) -> int:
    intents = set(context.get("task_intents") or [])
    signals = set(context.get("sheet_signals") or [])
    answer_kind = str(context.get("answer_position_kind") or "")
    score = 0
    if answer_kind == "range" or "answer range" in signals:
        score += 1
    if "formula_or_calculation" in intents or "formula cells" in signals:
        score += 1
    if "filtering_or_bulk_data" in intents or "large table" in signals:
        score += 1
    if "row_column_or_grid_change" in intents:
        score += 1
    if "formatting" in intents or "formatted cells" in signals:
        score += 1
    if "multiple sheets" in signals:
        score += 1
    return score


def adaptive_primary_budget(context: dict[str, Any], requested_top_k: int, candidate_count: int) -> int:
    """Adapt the primary-node budget to task complexity.

    TTE_TOP_K is only an upper bound. Simple tasks retrieve fewer nodes, while
    complex table, formula, or formatting tasks may retrieve more. This reduces
    dependence on manual hyperparameters and keeps pruning compact and precise.
    """

    if candidate_count <= 0:
        return 1
    budget = 4 + task_complexity_score(context)
    return max(1, min(max(1, requested_top_k), candidate_count, budget))


def deterministic_recall_limit(primary_budget: int, candidate_count: int) -> int:
    extra = max(2, min(DEFAULT_DETERMINISTIC_RECALL_EXTRA, (primary_budget + 1) // 2))
    return max(1, min(candidate_count, primary_budget + extra))


def fallback_tokens(text: str) -> set[str]:
    tokens = {
        token
        for token in re.findall(r"[a-zA-Z0-9_]{3,}", str(text or "").lower())
        if token not in ROUTER_FALLBACK_STOPWORDS
    }
    return tokens


def fallback_node_text(node: dict[str, Any]) -> str:
    fields: list[str] = [
        str(node.get("title") or ""),
        str(node.get("summary") or ""),
        " ".join(str(item) for item in node.get("tags") or []),
        " ".join(str(item) for item in node.get("keywords") or []),
        " ".join(str(item) for item in node.get("distilled_rules") or []),
    ]
    return " ".join(fields)


def embedding_query_text(context: dict[str, Any]) -> str:
    return "\n".join(
        [
            "Represent this SpreadsheetBench task for retrieving relevant spreadsheet-agent skill guidance.",
            f"Instruction: {context.get('instruction') or ''}",
            f"Instruction type: {context.get('instruction_type') or ''}",
            f"Answer position: {context.get('answer_position') or ''}",
            "Sheet signals: " + ", ".join(str(item) for item in context.get("sheet_signals") or []),
            "Task intents: " + ", ".join(str(item) for item in context.get("task_intents") or []),
        ]
    )


def embedding_document_text(node: dict[str, Any]) -> str:
    return "\n".join(
        [
            "Represent this spreadsheet-agent skill node for retrieval.",
            f"Title: {node.get('title') or node.get('id') or ''}",
            f"Summary: {node.get('summary') or ''}",
            "Tags: " + ", ".join(str(item) for item in node.get("tags") or []),
            "Keywords: " + ", ".join(str(item) for item in node.get("keywords") or []),
            "Rules: " + " ".join(str(item) for item in node.get("distilled_rules") or []),
        ]
    )


def l2_normalize_vector(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(float(value) * float(value) for value in values))
    if norm <= 0:
        return [0.0 for _value in values]
    return [float(value) / norm for value in values]


def dot_product(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


_EMBEDDING_MODEL_CACHE: dict[tuple[str, str], tuple[str, Any]] = {}
_EMBEDDING_TEXT_CACHE: dict[tuple[Any, ...], list[list[float]]] = {}


def load_embedding_backend(model_path: Path, device: str | None) -> tuple[str, Any]:
    cache_key = (str(model_path), device or "")
    cached = _EMBEDDING_MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if not model_path.exists():
        raise FileNotFoundError(f"embedding model path not found: {model_path}")

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        try:
            model = SentenceTransformer(str(model_path), device=device or None, trust_remote_code=True)
        except TypeError:
            model = SentenceTransformer(str(model_path), device=device or None)
        backend = ("sentence_transformers", model)
        _EMBEDDING_MODEL_CACHE[cache_key] = backend
        return backend
    except Exception as sentence_transformers_error:
        try:
            import torch  # type: ignore
            from transformers import AutoModel, AutoTokenizer  # type: ignore
        except Exception as transformers_error:
            raise RuntimeError(
                "embedding router requires sentence-transformers or transformers+torch. "
                f"sentence-transformers error: {type(sentence_transformers_error).__name__}: {sentence_transformers_error}; "
                f"transformers/torch error: {type(transformers_error).__name__}: {transformers_error}"
            ) from transformers_error

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        model = AutoModel.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype="auto",
        )
        model.to(resolved_device)
        model.eval()
        backend = ("transformers", (tokenizer, model, resolved_device, torch))
        _EMBEDDING_MODEL_CACHE[cache_key] = backend
        return backend


def last_token_pool(last_hidden_state: Any, attention_mask: Any, torch: Any) -> Any:
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[batch_indices, sequence_lengths]


def embedding_service_model_name(args: argparse.Namespace) -> str:
    return str(getattr(args, "embedding_model", None) or Path(args.embedding_model_path).name)


def openai_embedding_base_url(args: argparse.Namespace) -> str:
    return str(args.embedding_base_url).rstrip("/")


def openai_embedding_vectors(response: Any) -> list[list[float]]:
    data = getattr(response, "data", None)
    if data is None and isinstance(response, dict):
        data = response.get("data")
    if not isinstance(data, list):
        raise RuntimeError("embedding service returned no data list")

    def item_index(item: Any) -> int:
        if isinstance(item, dict):
            return int(item.get("index", 0))
        return int(getattr(item, "index", 0))

    vectors: list[list[float]] = []
    for item in sorted(data, key=item_index):
        embedding = item.get("embedding") if isinstance(item, dict) else getattr(item, "embedding", None)
        if embedding is None:
            raise RuntimeError("embedding service returned an item without embedding")
        vectors.append(l2_normalize_vector(list(map(float, embedding))))
    return vectors


def encode_openai_embeddings(args: argparse.Namespace, texts: list[str]) -> list[list[float]]:
    base_url = openai_embedding_base_url(args)
    model = embedding_service_model_name(args)
    cache_key = ("openai", base_url, model, tuple(texts))
    cached = _EMBEDDING_TEXT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise RuntimeError("embedding_provider=openai requires the openai Python package") from exc

    client = OpenAI(
        api_key=str(args.embedding_api_key or "EMPTY"),
        base_url=base_url,
        timeout=ROUTER_TIMEOUT_SECONDS,
    )
    response = client.embeddings.create(model=model, input=texts)
    vectors = openai_embedding_vectors(response)
    if len(vectors) != len(texts):
        raise RuntimeError(f"embedding service returned {len(vectors)} vectors for {len(texts)} texts")
    _EMBEDDING_TEXT_CACHE[cache_key] = vectors
    return vectors


def encode_embeddings(args: argparse.Namespace, texts: list[str]) -> list[list[float]]:
    if args.embedding_provider == "openai":
        return encode_openai_embeddings(args, texts)

    model_path = Path(args.embedding_model_path).resolve()
    cache_key = ("local", str(model_path), args.embedding_device or "", tuple(texts))
    cached = _EMBEDDING_TEXT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    backend_name, backend = load_embedding_backend(model_path, args.embedding_device)
    batch_size = max(1, int(args.embedding_batch_size))
    if backend_name == "sentence_transformers":
        encoded = backend.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = [list(map(float, row)) for row in encoded.tolist()]
        _EMBEDDING_TEXT_CACHE[cache_key] = vectors
        return vectors

    tokenizer, model, device, torch = backend
    vectors: list[list[float]] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            outputs = model(**inputs)
            pooled = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"], torch)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.extend(pooled.detach().cpu().float().tolist())
    normalized = [l2_normalize_vector(list(map(float, vector))) for vector in vectors]
    _EMBEDDING_TEXT_CACHE[cache_key] = normalized
    return normalized


def embedding_primary_node_ids(
    *,
    context: dict[str, Any],
    nodes: list[dict[str, Any]],
    top_k: int,
    args: argparse.Namespace,
) -> tuple[list[str], dict[str, float]]:
    if not nodes:
        return [], {}
    query = embedding_query_text(context)
    docs = [embedding_document_text(node) for node in nodes]
    vectors = encode_embeddings(args, [query, *docs])
    query_vector = l2_normalize_vector(vectors[0])
    scored: list[tuple[float, int, str]] = []
    for index, (node, vector) in enumerate(zip(nodes, vectors[1:])):
        score = dot_product(query_vector, l2_normalize_vector(vector))
        scored.append((score, -index, str(node["id"])))
    selected = [node_id for _score, _order, node_id in sorted(scored, reverse=True)[:top_k]]
    scores = {
        node_id: round(float(score), 4)
        for score, _order, node_id in scored
        if node_id in selected
    }
    return selected, scores


def semantic_guard_enabled(args: argparse.Namespace) -> bool:
    arg_value = getattr(args, "semantic_guard", None)
    if arg_value is True:
        return True
    raw = str(os.getenv(SEMANTIC_CONSTRAINT_GUARD_ENV, "0")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def explicit_negative_facets(text: str) -> list[str]:
    text_lc = str(text or "").lower()
    facets: list[str] = []
    for facet, patterns in EXPLICIT_NEGATION_PATTERNS.items():
        if any(re.search(pattern, text_lc) for pattern in patterns):
            facets.append(facet)
    return facets


def node_facets(node: dict[str, Any]) -> set[str]:
    text = fallback_node_text(node).lower()
    facets: set[str] = set()
    for facet, patterns in SEMANTIC_FACET_PATTERNS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            facets.add(facet)
    return facets


def node_has_forceful_requirement(node: dict[str, Any]) -> bool:
    return bool(FORCEFUL_REQUIREMENT_RE.search(fallback_node_text(node)))


def apply_explicit_constraint_guard(
    *,
    context: dict[str, Any],
    nodes: list[dict[str, Any]],
    min_candidates: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter only nodes that directly conflict with explicit task constraints.

    This guard is domain-agnostic by design: it does not know task ids, datasets,
    node ids, or success statistics. It only uses explicit negative constraints
    in the task text and forceful requirements in node text.
    """

    forbidden_facets = explicit_negative_facets(str(context.get("instruction") or ""))
    info: dict[str, Any] = {
        "enabled": True,
        "forbidden_facets": forbidden_facets,
        "removed_node_ids": [],
        "removed_reasons": {},
        "fallback": None,
    }
    if not forbidden_facets:
        return nodes, info

    kept: list[dict[str, Any]] = []
    forbidden = set(forbidden_facets)
    for node in nodes:
        node_id = str(node.get("id") or "")
        conflict = sorted(forbidden & node_facets(node))
        if conflict and node_has_forceful_requirement(node):
            info["removed_node_ids"].append(node_id)
            info["removed_reasons"][node_id] = f"explicit task constraint forbids: {', '.join(conflict)}"
            continue
        kept.append(node)

    if len(kept) < min_candidates:
        info["fallback"] = "too_few_candidates"
        info["removed_node_ids"] = []
        info["removed_reasons"] = {}
        return nodes, info

    return kept, info


def deterministic_node_allowed_for_context(node: dict[str, Any], context: dict[str, Any]) -> bool:
    """Apply lightweight pruning to deterministic supplemental retrieval.

    The LLM router may still select any node semantically. This filter only
    prevents lexical retrieval from adding formatting or color nodes to plain
    formula and cell-editing tasks that do not request formatting.
    """

    title = str(node.get("title") or "")
    if FORMAT_ONLY_NODE_TITLE_RE.search(title):
        return "formatting" in set(context.get("task_intents") or [])
    return True


def node_content_is_runtime_unsafe(compiled_skill_dir: Path, node: dict[str, Any]) -> bool:
    reference = str(node.get("content_file") or node.get("reference") or "")
    if not reference:
        return False
    content_path = compiled_skill_dir / reference
    if not content_path.is_file():
        return False
    raw_text = content_path.read_text(encoding="utf-8", errors="replace")
    text = raw_text.lower()
    return (
        any(marker in text for marker in RUNTIME_UNSAFE_NODE_MARKERS)
        or any(pattern.search(raw_text) for pattern in RUNTIME_UNSAFE_NODE_REGEXES)
    )


def filter_deployable_nodes(compiled_skill_dir: Path, topology: dict[str, Any]) -> list[dict[str, Any]]:
    """Load nodes that are safe to deploy through TTE.

    New topologies filter runtime-invalid nodes during compilation. Repeat the
    check here so reused legacy topologies do not pass known-invalid AAE nodes
    to the router or final task skill.
    """

    nodes = list(topology.get("nodes") or [])
    safe_nodes: list[dict[str, Any]] = []
    filtered: list[str] = []
    for node in nodes:
        if node_content_is_runtime_unsafe(compiled_skill_dir, node):
            filtered.append(str(node.get("title") or node.get("id")))
            continue
        safe_nodes.append(node)
    if filtered:
        print(
            "[skillcat tte] filtered runtime-unsafe topology node(s): "
            + ", ".join(filtered),
            flush=True,
        )
    return safe_nodes


def filter_node_ids_for_context(
    node_ids: list[str],
    *,
    nodes_by_id: dict[str, dict[str, Any]],
    context: dict[str, Any],
) -> list[str]:
    selected: list[str] = []
    for node_id in node_ids:
        if node_id not in nodes_by_id:
            continue
        if not deterministic_node_allowed_for_context(nodes_by_id[node_id], context):
            continue
        if node_id not in selected:
            selected.append(node_id)
    return selected


def fallback_primary_node_ids(
    *,
    context: dict[str, Any],
    nodes: list[dict[str, Any]],
    foundational_node_ids: list[str],
    top_k: int,
) -> tuple[list[str], dict[str, float]]:
    """Retrieve graph nodes when the LLM routing response is unusable.

    This fallback runs only after an LLM returns malformed output or invalid
    nodes. It still selects a small relevant subset from the topology and never
    falls back to loading the full skill.
    """

    query_text = " ".join(
        [
            str(context.get("instruction") or ""),
            str(context.get("instruction_type") or ""),
            str(context.get("answer_position") or ""),
            " ".join(str(item) for item in context.get("sheet_signals") or []),
        ]
    )
    query_tokens = fallback_tokens(query_text)
    foundational = set(foundational_node_ids)
    scored: list[tuple[float, int, str]] = []
    for index, node in enumerate(nodes):
        node_id = str(node["id"])
        if not deterministic_node_allowed_for_context(node, context):
            continue
        node_tokens = fallback_tokens(fallback_node_text(node))
        overlap = query_tokens & node_tokens
        keyword_tokens = fallback_tokens(" ".join(str(item) for item in node.get("keywords") or []))
        title_tokens = fallback_tokens(str(node.get("title") or ""))
        score = float(len(overlap))
        score += 0.8 * len(query_tokens & keyword_tokens)
        score += 0.6 * len(query_tokens & title_tokens)
        try:
            score += 0.05 * float(node.get("specificity_score") or 0.0)
        except (TypeError, ValueError):
            pass
        if node_id in foundational:
            score -= 0.25
        scored.append((score, -index, node_id))

    positive = [item for item in sorted(scored, reverse=True) if item[0] > 0]
    selected = [node_id for _score, _order, node_id in positive[:top_k]]
    if not selected:
        # With no lexical overlap, select the earliest non-foundational nodes so
        # one routing failure does not stop the full pipeline.
        selected = [
            str(node["id"])
            for node in nodes
            if str(node["id"]) not in foundational and deterministic_node_allowed_for_context(node, context)
        ][:top_k]
    if not selected:
        selected = [str(node["id"]) for node in nodes[:top_k]]

    raw_scores = {node_id: 0.0 for node_id in selected}
    max_score = max((score for score, _order, node_id in scored if node_id in selected), default=1.0)
    for score, _order, node_id in scored:
        if node_id in raw_scores:
            raw_scores[node_id] = round((score / max_score) if max_score > 0 else 0.0, 4)
    return selected, raw_scores


def deterministic_candidate_node_ids(
    *,
    context: dict[str, Any],
    nodes: list[dict[str, Any]],
    foundational_node_ids: list[str],
    limit: int,
) -> tuple[list[str], dict[str, float]]:
    """Supplement LLM routing with deterministic graph retrieval.

    The LLM interprets the task; deterministic retrieval prevents omission of
    source-skill nodes with strong lexical evidence. This is not task-specific:
    it uses only task text, answer_position, sheet signals, and node metadata.
    """

    selected, scores = fallback_primary_node_ids(
        context=context,
        nodes=nodes,
        foundational_node_ids=foundational_node_ids,
        top_k=max(1, limit),
    )
    return selected, scores


def anchor_node_ids_for_context(
    *,
    context: dict[str, Any],
    nodes_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    """Add stable semantic anchors when the LLM misses core capabilities.

    Anchors depend only on general intents and sheet signals, never answers or
    task IDs. Their content remains the original final AAE skill text.
    """

    title_to_id = {
        normalize_lookup_text(node.get("title")): str(node_id)
        for node_id, node in nodes_by_id.items()
    }
    selected: list[str] = []

    def add_titles(titles: tuple[str, ...]) -> None:
        for title in titles:
            node_id = title_to_id.get(normalize_lookup_text(title))
            if node_id and node_id not in selected:
                selected.append(node_id)

    intents = set(context.get("task_intents") or [])
    signals = set(context.get("sheet_signals") or [])
    instruction_lc = str(context.get("instruction") or "").lower()
    for intent, titles in INTENT_ANCHOR_TITLES.items():
        if intent in intents:
            add_titles(titles)
    if "header row" in signals or "row_column_or_grid_change" in intents:
        add_titles(HEADER_ANCHORS)
    if "formatting" in intents:
        add_titles(FORMAT_INTENT_ANCHORS)
        if re.search(r"\b(color|colour|font|fill|background|highlight)\b", instruction_lc):
            add_titles(COLOR_FORMAT_INTENT_ANCHORS)
    return selected


def merge_primary_node_ids(
    *,
    llm_primary: list[str],
    context: dict[str, Any],
    nodes: list[dict[str, Any]],
    nodes_by_id: dict[str, dict[str, Any]],
    foundational_node_ids: list[str],
    top_k: int,
) -> tuple[list[str], dict[str, float]]:
    """Prioritize LLM choices, then fill to top_k deterministically."""

    deterministic_limit = deterministic_recall_limit(top_k, len(nodes))
    if task_complexity_score(context) <= 1:
        deterministic_limit = min(deterministic_limit, top_k + 1)
    deterministic, deterministic_scores = deterministic_candidate_node_ids(
        context=context,
        nodes=nodes,
        foundational_node_ids=foundational_node_ids,
        limit=deterministic_limit,
    )
    llm_primary = filter_node_ids_for_context(llm_primary, nodes_by_id=nodes_by_id, context=context)
    anchors = filter_node_ids_for_context(
        anchor_node_ids_for_context(context=context, nodes_by_id=nodes_by_id),
        nodes_by_id=nodes_by_id,
        context=context,
    )
    deterministic = filter_node_ids_for_context(deterministic, nodes_by_id=nodes_by_id, context=context)
    merged = ordered_unique(llm_primary + anchors + deterministic)
    return merged[:deterministic_limit], deterministic_scores


def fallback_route_decision(
    *,
    instance: dict[str, Any],
    context: dict[str, Any],
    nodes: list[dict[str, Any]],
    nodes_by_id: dict[str, dict[str, Any]],
    candidate_nodes: list[dict[str, Any]],
    candidate_nodes_by_id: dict[str, dict[str, Any]],
    top_k: int,
    foundational_node_ids: list[str],
    source_tokens: int,
    always_on_tokens: int,
    args: argparse.Namespace,
    error: Exception,
    response: str,
    semantic_guard: dict[str, Any] | None = None,
) -> RouteDecision:
    fallback_limit = deterministic_recall_limit(top_k, len(candidate_nodes))
    primary, scores = fallback_primary_node_ids(
        context=context,
        nodes=candidate_nodes,
        foundational_node_ids=[],
        top_k=fallback_limit,
    )
    primary = filter_node_ids_for_context(
        ordered_unique(anchor_node_ids_for_context(context=context, nodes_by_id=candidate_nodes_by_id) + primary),
        nodes_by_id=candidate_nodes_by_id,
        context=context,
    )
    selected, dependency_nodes, foundational_nodes = prune_selected_nodes_to_budget(
        primary_node_ids=primary,
        foundational_node_ids=foundational_node_ids,
        nodes=nodes,
        nodes_by_id=nodes_by_id,
        always_on_tokens=always_on_tokens,
        source_tokens=source_tokens,
    )
    route_id = route_id_for_selected(selected, nodes_by_id)
    for node_id in selected:
        scores.setdefault(node_id, 0.0)
    loaded_tokens = sum(int(nodes_by_id[node_id].get("content_tokens_est") or 0) for node_id in selected)
    reason = f"LLM graph retrieval fallback after router error: {error}"
    print(
        f"[skillcat tte] router fallback for instance {context['instance_id']}: {error}",
        file=sys.stderr,
        flush=True,
    )
    return RouteDecision(
        instance=instance,
        route_id=route_id,
        primary_node_ids=tuple(primary),
        selected_node_ids=tuple(selected),
        dependency_node_ids=tuple(dependency_nodes),
        foundational_node_ids=tuple(foundational_nodes),
        scores=scores,
        evidence={
            "query_understanding": "fallback keyword routing after invalid LLM graph retrieval",
            "sheet_signals": context["sheet_signals"],
            "task_intents": context.get("task_intents", []),
            "router_error": str(error),
        },
        route_reason=reason,
        loaded_tokens_est=loaded_tokens,
        router_mode="llm_graph_retrieval_fallback",
        router_model=route_model_label(args),
        router_response=response[:4000],
        semantic_guard=semantic_guard,
    )


def decide_route(
    instance: dict[str, Any],
    *,
    data_path: Path,
    nodes: list[dict[str, Any]],
    nodes_by_id: dict[str, dict[str, Any]],
    top_k: int,
    foundational_node_ids: list[str],
    source_tokens: int,
    always_on_tokens: int,
    args: argparse.Namespace,
) -> RouteDecision:
    context = instance_context(data_path, instance)
    route_top_k = adaptive_primary_budget(context, top_k, len(nodes))
    foundational_set = set(foundational_node_ids)
    router_nodes = [
        node for node in nodes
        if str(node.get("id")) not in foundational_set
    ]
    if not router_nodes:
        router_nodes = nodes
    semantic_guard: dict[str, Any] | None = None
    if semantic_guard_enabled(args):
        router_nodes, semantic_guard = apply_explicit_constraint_guard(
            context=context,
            nodes=router_nodes,
            min_candidates=max(1, min(len(router_nodes), route_top_k * 2)),
        )
    router_nodes_by_id = {str(node["id"]): node for node in router_nodes}
    if args.router_mode == "embedding":
        try:
            embedding_limit = deterministic_recall_limit(route_top_k, len(router_nodes))
            embedding_primary, embedding_scores = embedding_primary_node_ids(
                context=context,
                nodes=router_nodes,
                top_k=embedding_limit,
                args=args,
            )
            primary = filter_node_ids_for_context(
                ordered_unique(
                    anchor_node_ids_for_context(context=context, nodes_by_id=router_nodes_by_id)
                    + embedding_primary
                ),
                nodes_by_id=router_nodes_by_id,
                context=context,
            )
            selected, dependency_nodes, foundational_nodes = prune_selected_nodes_to_budget(
                primary_node_ids=primary,
                foundational_node_ids=foundational_node_ids,
                nodes=nodes,
                nodes_by_id=nodes_by_id,
                always_on_tokens=always_on_tokens,
                source_tokens=source_tokens,
            )
            route_id = route_id_for_selected(selected, nodes_by_id)
            for node_id in selected:
                embedding_scores.setdefault(node_id, 0.0)
            loaded_tokens = sum(int(nodes_by_id[node_id].get("content_tokens_est") or 0) for node_id in selected)
            return RouteDecision(
                instance=instance,
                route_id=route_id,
                primary_node_ids=tuple(primary),
                selected_node_ids=tuple(selected),
                dependency_node_ids=tuple(dependency_nodes),
                foundational_node_ids=tuple(foundational_nodes),
                scores=embedding_scores,
                evidence={
                    "query_understanding": "embedding retrieval over topology node metadata",
                    "sheet_signals": context["sheet_signals"],
                    "task_intents": context.get("task_intents", []),
                    "adaptive_primary_budget": route_top_k,
                    "embedding_top_k": embedding_limit,
                    "embedding_primary_node_ids": embedding_primary,
                    "anchor_node_ids": anchor_node_ids_for_context(context=context, nodes_by_id=router_nodes_by_id),
                },
                route_reason="embedding similarity retrieval over compiled skill topology",
                loaded_tokens_est=loaded_tokens,
                router_mode="embedding_retrieval",
                router_model=route_model_label(args),
                router_response="",
                semantic_guard=semantic_guard,
            )
        except Exception as exc:
            raise RuntimeError(
                "embedding router failed; refusing to fall back to lexical routing for the embedding comparison"
            ) from exc

    router_client = build_router_client(args)
    messages = build_router_messages(
        context=context,
        nodes=router_nodes,
        top_k=route_top_k,
        node_max_chars=ROUTER_NODE_MAX_CHARS,
        foundational_node_ids=foundational_node_ids,
    )
    settings = ModelSettings(
        temperature=ROUTER_TEMPERATURE,
        max_tokens=ROUTER_MAX_TOKENS,
    )
    response = ""
    try:
        response = router_client.chat(messages, settings=settings)
        parsed = extract_json_object(response)
        llm_primary = normalize_llm_selected_ids(parsed, router_nodes_by_id, route_top_k)
        primary, deterministic_scores = merge_primary_node_ids(
            llm_primary=llm_primary,
            context=context,
            nodes=router_nodes,
            nodes_by_id=router_nodes_by_id,
            foundational_node_ids=[],
            top_k=route_top_k,
        )
        selected, dependency_nodes, foundational_nodes = prune_selected_nodes_to_budget(
            primary_node_ids=primary,
            foundational_node_ids=foundational_node_ids,
            nodes=nodes,
            nodes_by_id=nodes_by_id,
            always_on_tokens=always_on_tokens,
            source_tokens=source_tokens,
        )
        route_id = route_id_for_selected(selected, nodes_by_id)
        scores = normalize_llm_scores(parsed, llm_primary)
        for node_id, score in deterministic_scores.items():
            scores.setdefault(node_id, round(float(score) * 0.6, 4))
        for node_id in selected:
            scores.setdefault(node_id, 0.0)
        loaded_tokens = sum(int(nodes_by_id[node_id].get("content_tokens_est") or 0) for node_id in selected)
        return RouteDecision(
            instance=instance,
            route_id=route_id,
            primary_node_ids=tuple(primary),
            selected_node_ids=tuple(selected),
            dependency_node_ids=tuple(dependency_nodes),
            foundational_node_ids=tuple(foundational_nodes),
            scores=scores,
            evidence={
                "task_category": parsed.get("task_category", ""),
                "query_understanding": parsed.get("query_understanding", ""),
                "coverage_check": parsed.get("coverage_check", []),
                "sheet_signals": context["sheet_signals"],
                "task_intents": context.get("task_intents", []),
                "adaptive_primary_budget": route_top_k,
                "router_rationale": parsed.get("rationale", ""),
                "llm_primary_node_ids": llm_primary,
                "deterministic_candidate_node_ids": [
                    node_id for node_id in deterministic_scores if node_id in primary
                ],
            },
            route_reason=str(parsed.get("rationale", "") or "LLM graph retrieval"),
            loaded_tokens_est=loaded_tokens,
            router_mode="llm_graph_retrieval",
            router_model=route_model_label(args),
            router_response=response[:4000],
            semantic_guard=semantic_guard,
        )
    except Exception as exc:
        return fallback_route_decision(
            instance=instance,
            context=context,
            nodes=nodes,
            nodes_by_id=nodes_by_id,
            candidate_nodes=router_nodes,
            candidate_nodes_by_id=router_nodes_by_id,
            top_k=route_top_k,
            foundational_node_ids=foundational_node_ids,
            source_tokens=source_tokens,
            always_on_tokens=always_on_tokens,
            args=args,
            error=exc,
            response=response,
            semantic_guard=semantic_guard,
        )


def read_frontmatter_and_body(skill_md: Path) -> tuple[str, str]:
    text = skill_md.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return "", text
    end = text.find("---", 3)
    if end == -1:
        return "", text
    return text[: end + 3], text[end + 3 :].lstrip()


def extract_always_on_body(compiled_skill_dir: Path) -> str:
    _frontmatter, body = read_frontmatter_and_body(compiled_skill_dir / "SKILL.md")
    markers = [
        "\n## Compact AAE Subskills",
        "\n## Context Budget",
        "\n## Routable Source Skill Blocks",
        "\n## Topology Metadata",
    ]
    positions = [body.find(marker) for marker in markers if marker in body]
    if positions:
        body = body[: min(positions)].rstrip()
    return repair_runtime_context_markdown(normalize_markdown_boundaries(body))


def render_route_skill(
    *,
    compiled_skill_dir: Path,
    route_skill_dir: Path,
    skill_name: str,
    topology: dict[str, Any],
    selected_node_ids: list[str],
    decision: RouteDecision | None = None,
) -> None:
    if route_skill_dir.exists():
        shutil.rmtree(route_skill_dir)
    shutil.copytree(compiled_skill_dir, route_skill_dir, ignore=COPY_IGNORE_PATTERNS)

    source_frontmatter, _body = read_frontmatter_and_body(compiled_skill_dir / "SKILL.md")
    if not source_frontmatter:
        source_frontmatter = (
            "---\n"
            f"name: {skill_name}\n"
            "description: \"Topology-routed SkillCAT spreadsheet skill.\"\n"
            "---"
        )
    always_on = extract_always_on_body(compiled_skill_dir)
    route_recalc = (route_skill_dir / "recalc.py").resolve()
    always_on = re.sub(r"/[^\s`'\")]+/recalc\.py", str(route_recalc), always_on)
    always_on_tokens = estimate_tokens(always_on)
    source_tokens = int((topology.get("metrics") or {}).get("source_skill_tokens_est") or 0)
    lines = [
        source_frontmatter.rstrip(),
        "",
        always_on,
        "",
    ]

    nodes_by_id = {str(node["id"]): node for node in topology.get("nodes") or []}
    for node_id in selected_node_ids:
        node = nodes_by_id[node_id]
        reference = str(node.get("content_file") or node.get("reference") or "")
        if reference:
            content_path = route_skill_dir / reference
            if content_path.is_file():
                node_content = repair_runtime_context_markdown(
                    normalize_markdown_boundaries(
                        content_path.read_text(encoding="utf-8", errors="replace")
                    )
                )
                if node_content:
                    # TTE prunes the AAE skill, so append only original source
                    # blocks without summaries, generated rules, or rationales.
                    lines.append(node_content)
                    lines.append("")

    (route_skill_dir / "SKILL.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    if decision is not None:
        audit = {
            "instance_id": str(decision.instance.get("id", "")),
            "instruction_type": decision.instance.get("instruction_type", ""),
            "answer_position": decision.instance.get("answer_position", ""),
            "primary_node_ids": list(decision.primary_node_ids),
            "selected_node_ids": list(decision.selected_node_ids),
            "dependency_node_ids": list(decision.dependency_node_ids),
            "foundational_node_ids": list(decision.foundational_node_ids),
            "scores": decision.scores,
            "evidence": decision.evidence,
            "semantic_guard": decision.semantic_guard,
            "route_reason": decision.route_reason,
            "loaded_tokens_est": decision.loaded_tokens_est,
            "always_on_tokens_est": always_on_tokens,
            "task_skill_tokens_est": always_on_tokens + decision.loaded_tokens_est,
            "source_skill_tokens_est": source_tokens,
            "context_ratio_est": round(
                (always_on_tokens + decision.loaded_tokens_est) / source_tokens,
                4,
            )
            if source_tokens > 0
            else None,
            "router_mode": decision.router_mode,
        }
        (route_skill_dir / "task_route_audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def prepare_route_root(
    *,
    compiled_skill_dir: Path,
    route_root: Path,
    skill_name: str,
    topology: dict[str, Any],
    selected_node_ids: list[str],
    decision: RouteDecision | None = None,
) -> Path:
    route_root.mkdir(parents=True, exist_ok=True)
    for name in SPREADSHEET_SKILL_NAMES:
        skill_dir = route_root / name
        if name == skill_name:
            render_route_skill(
                compiled_skill_dir=compiled_skill_dir,
                route_skill_dir=skill_dir,
                skill_name=skill_name,
                topology=topology,
                selected_node_ids=selected_node_ids,
                decision=decision,
            )
        else:
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "SKILL.md").write_text(
                "# Stub skill\n\n"
                "No YAML frontmatter: this placeholder is not loaded by cli_skill_preloaded.\n",
                encoding="utf-8",
            )
    return route_root


def task_label_for(index: int, decision: RouteDecision) -> str:
    display_index = index + 1
    instance_id = str(decision.instance.get("id", display_index))
    return f"task_{display_index:04d}_{slugify(instance_id)[:48]}"


def routing_trace_payload(decision: RouteDecision) -> dict[str, Any]:
    return {
        "instance_id": str(decision.instance["id"]),
        "route_id": decision.route_id,
        "task_skill_root": "",
        "task_label": "",
        "primary_nodes": list(decision.primary_node_ids),
        "selected_nodes": list(decision.selected_node_ids),
        "dependency_nodes": list(decision.dependency_node_ids),
        "foundational_nodes": list(decision.foundational_node_ids),
        "scores": decision.scores,
        "evidence": decision.evidence,
        "semantic_guard": decision.semantic_guard,
        "route_reason": decision.route_reason,
        "router_mode": decision.router_mode,
        "router_model": decision.router_model,
        "router_response": decision.router_response,
        "loaded_skill_tokens_est": decision.loaded_tokens_est,
        "instruction_type": decision.instance.get("instruction_type", ""),
        "answer_position": decision.instance.get("answer_position", ""),
    }


def run_command(cmd: list[str], cwd: Path, log_file: Path, *, tee_to_console: bool = False) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(cmd) + "\n")
        handle.flush()
        if tee_to_console:
            process = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                print(line, end="", flush=True)
            returncode = process.wait()
        else:
            result = subprocess.run(cmd, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, text=True)
            returncode = result.returncode
    if returncode != 0:
        raise RuntimeError(f"command failed ({returncode}): {' '.join(cmd)}; see {log_file}")


def cleanup_scoped_libreoffice(label: str, paths: list[Path]) -> None:
    """Clean LibreOffice processes tied to the current run paths."""
    targets = [path for path in paths if path]
    if not targets:
        return
    grace_seconds = float(os.getenv("SKILLCAT_LIBREOFFICE_CLEANUP_GRACE_SECONDS", "5"))
    deadline = time.monotonic() + max(0.0, grace_seconds)
    pids = scoped_libreoffice_pids(targets)
    while pids and time.monotonic() < deadline:
        time.sleep(0.25)
        pids = scoped_libreoffice_pids(targets)
    if pids:
        print(
            f"[skillcat cleanup] {label}: terminating scoped LibreOffice residual pids: "
            + ",".join(str(pid) for pid in pids),
            flush=True,
        )
        _terminated, remaining, profiles = terminate_scoped_libreoffice(targets, wait_seconds=grace_seconds)
        removed_profiles = remove_profile_dirs(profiles)
        if removed_profiles:
            print(f"[skillcat cleanup] {label}: removed {removed_profiles} scoped LibreOffice profile dir(s)", flush=True)
        if remaining:
            print(
                f"[skillcat cleanup] {label}: residual scoped LibreOffice pids remain: "
                + ",".join(str(pid) for pid in remaining),
                file=sys.stderr,
                flush=True,
            )
            return
    removed = remove_stale_lock_files(targets)
    if removed:
        print(f"[skillcat cleanup] {label}: removed {removed} stale LibreOffice lock file(s)", flush=True)


def find_spreadsheet_root(data_path: Path) -> Path | None:
    """Find the spreadsheet root reused by temporary dataset subsets."""
    data_dir = data_path if data_path.is_dir() else data_path.parent
    for candidate in (data_dir / "spreadsheet", data_dir):
        if candidate.is_dir():
            return candidate.resolve()
    return None


def materialize_subset_dataset(source_data_path: Path, subset_dir: Path, instances: list[dict[str, Any]]) -> Path:
    """Write selected records and symlink the original spreadsheet directory."""
    subset_dir.mkdir(parents=True, exist_ok=True)
    (subset_dir / "dataset.json").write_text(
        json.dumps(instances, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    spreadsheet_root = find_spreadsheet_root(source_data_path)
    if spreadsheet_root is not None:
        link_path = subset_dir / "spreadsheet"
        if link_path.is_symlink() or link_path.exists():
            if link_path.is_symlink() or link_path.is_file():
                link_path.unlink()
            else:
                shutil.rmtree(link_path)
        os.symlink(spreadsheet_root, link_path, target_is_directory=True)
    return subset_dir


def remove_outputs_for_instances(output_dir: Path, decisions: list[RouteDecision]) -> int:
    """Remove stale outputs for the current non-resume run."""
    removed = 0
    for decision in decisions:
        names = {
            str(decision.instance.get("spreadsheet_path") or ""),
            str(decision.instance.get("id") or ""),
        }
        for name in names:
            if not name:
                continue
            target = output_dir / name
            if not target.exists():
                continue
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            removed += 1
    return removed


def decision_has_outputs(decision: RouteDecision, output_dir: Path, data_path: Path) -> bool:
    """Apply SpreadsheetBench missing_only logic to dictionary instances."""
    class InstanceView:
        pass

    instance = InstanceView()
    instance.id = str(decision.instance.get("id", ""))
    instance.spreadsheet_path = str(decision.instance.get("spreadsheet_path") or instance.id)
    return instance_has_outputs(instance, str(output_dir), str(data_path))


def to_benchmark_instance(instance: dict[str, Any]) -> BenchmarkInstance:
    return BenchmarkInstance(
        id=str(instance.get("id", "")),
        instruction=str(instance.get("instruction", "")),
        spreadsheet_path=str(instance.get("spreadsheet_path") or instance.get("id", "")),
        instruction_type=str(instance.get("instruction_type", "")),
        answer_position=str(instance.get("answer_position", "")),
        metadata=dict(instance.get("metadata") or {}),
    )


def reused_instance_result(decision: RouteDecision) -> InstanceResult:
    """Mark missing_only skips as reused without inventing correctness."""
    instance = to_benchmark_instance(decision.instance)
    return InstanceResult(
        id=instance.id,
        instruction=instance.instruction,
        success=True,
        test_cases=[
            TestCaseResult(
                input_file="",
                output_file="",
                success=True,
                agent_answer="",
                turns=0,
                error="reused existing output; official evaluator determines correctness",
            )
        ],
    )


class RoutedTaskWorker:
    """Reuse a runner per worker and rebuild the agent when its route changes."""

    def __init__(self, args: argparse.Namespace, output_dir: Path, work_dir: Path, log_dir: Path):
        self.args = args
        self.output_dir = output_dir
        self.work_dir = work_dir
        self.log_dir = log_dir
        self._skill_root: Path | None = None
        self._runner: SpreadsheetBenchRunner | None = None

    def _runner_for_skill(self, skill_root: Path) -> SpreadsheetBenchRunner:
        skill_root = skill_root.resolve()
        if self._runner is not None and self._skill_root == skill_root:
            return self._runner
        agent_args = argparse.Namespace(
            model=self.args.model,
            agent="cli_skill_preloaded",
            skills_dir=str(skill_root),
            llm_client="openai",
            api_chat_config="config/llm_api.json",
            generation_config=self.args.generation_config,
            run_seed=self.args.seed,
            max_turns=self.args.max_turns,
            temperature=0.0,
            verbose=False,
            log_dir=str(self.log_dir),
            log_format="markdown",
        )
        agent = create_agent(agent_args)
        self._runner = SpreadsheetBenchRunner(
            agent=agent,
            data_path=str(self.args.data_path),
            output_dir=str(self.output_dir),
            working_dir=str(self.work_dir),
        )
        self._skill_root = skill_root
        return self._runner

    def run(self, job: RoutedTaskJob) -> tuple[int, InstanceResult]:
        runner = self._runner_for_skill(job.task_skill_root)
        try:
            result = runner.run_instance(to_benchmark_instance(job.decision.instance))
            return job.index, result
        except Exception as exc:
            return job.index, InstanceResult(
                id=str(job.decision.instance.get("id", "")),
                instruction=str(job.decision.instance.get("instruction", "")),
                success=False,
                error=str(exc),
            )


def execute_routed_tasks(
    args: argparse.Namespace,
    jobs: list[RoutedTaskJob],
    *,
    output_dir: Path,
    work_dir: Path,
    log_dir: Path,
) -> dict[int, InstanceResult]:
    """Execute TTE tasks concurrently without route-batched subprocesses."""
    workers = max(1, min(args.workers, len(jobs) or 1))
    queues: list[list[RoutedTaskJob]] = [[] for _ in range(workers)]
    for index, job in enumerate(jobs):
        queues[index % workers].append(job)

    results_by_index: dict[int, InstanceResult] = {}
    progress_lock = threading.Lock()
    success_count = [0]

    def record_result(job: RoutedTaskJob, result: InstanceResult) -> None:
        results_by_index[job.index] = result
        if result.success:
            success_count[0] += 1
        progress.update(1)
        progress.set_postfix(
            success=success_count[0],
            task=job.task_label,
            refresh=False,
        )

    def run_worker(worker_id: int, worker_jobs: list[RoutedTaskJob]) -> None:
        worker = RoutedTaskWorker(
            args,
            output_dir=output_dir,
            work_dir=work_dir / f"worker_{worker_id:03d}",
            log_dir=log_dir,
        )
        for job in worker_jobs:
            index, result = worker.run(job)
            if index != job.index:
                raise RuntimeError(f"TTE worker returned mismatched job index: {index} != {job.index}")
            with progress_lock:
                record_result(job, result)

    progress = tqdm(total=len(jobs), desc="TTE task execution", unit="task")
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(run_worker, worker_id, worker_jobs): worker_id
                for worker_id, worker_jobs in enumerate(queues)
                if worker_jobs
            }
            try:
                for future in as_completed(futures):
                    future.result()
            finally:
                progress.close()
    finally:
        cleanup_scoped_libreoffice("TTE task execution", [work_dir, output_dir])
    missing_indices = [job.index for job in jobs if job.index not in results_by_index]
    if missing_indices:
        raise RuntimeError(f"TTE task execution missed result(s) for job index: {missing_indices[:20]}")
    return results_by_index


def postprocess_outputs(args: argparse.Namespace, eval_data_dir: Path) -> None:
    workers = str(max(1, min(args.workers, 8)))
    recalc_policy = os.getenv("SKILLCAT_POSTPROCESS_RECALC_POLICY", "full")
    recalc_timeout = os.getenv("SKILLCAT_POSTPROCESS_RECALC_TIMEOUT_SECONDS", "45")
    max_recalc_instances = os.getenv("SKILLCAT_MAX_RECALC_INSTANCES", "64")
    max_recalc_seconds = os.getenv("SKILLCAT_RECALC_TIME_BUDGET_SECONDS", "0")
    # Each LibreOffice task uses an isolated temporary profile. Eight workers
    # balance throughput and stability.
    os.environ.setdefault("SKILLCAT_LIBREOFFICE_WORKERS", "8")
    cmd = [
        sys.executable,
        "scripts/eval/postprocess_outputs_refine.py",
        "--data-path",
        str(eval_data_dir),
        "--output-dir",
        str(args.run_dir / "outputs"),
        "--start-idx",
        "0",
        "--end-idx",
        str(len(load_dataset(str(eval_data_dir)))),
        "--workers",
        workers,
        "--mode",
        "full",
        "--recalc-policy",
        recalc_policy,
        "--recalc-timeout-seconds",
        recalc_timeout,
        "--max-recalc-instances",
        max_recalc_instances,
        "--max-recalc-seconds",
        max_recalc_seconds,
        "--report-file",
        str(args.run_dir / "outputs" / "skillcat_output_postprocess_report.json"),
    ]
    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f">>>> [{started_at}] START: TTE output postprocess", flush=True)
    print(
        "[skillcat postprocess] "
        f"policy={recalc_policy}, timeout={recalc_timeout}s, max_recalc={max_recalc_instances}, "
        f"budget={max_recalc_seconds}s, lo_workers={os.getenv('SKILLCAT_LIBREOFFICE_WORKERS', '8')}",
        flush=True,
    )
    run_command(cmd, ROOT_DIR, args.run_dir / "postprocess.log", tee_to_console=True)
    cleanup_scoped_libreoffice("TTE postprocess", [args.run_dir / "outputs"])
    ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"<<<< [{ended_at}] END: TTE output postprocess", flush=True)


def annotate_routing_trace(trace_file: Path, official_file: Path) -> None:
    if not trace_file.is_file() or not official_file.is_file():
        return
    official = load_json(official_file)
    success_by_id = {
        str(result.get("id")): bool(result.get("success"))
        for result in official.get("results") or []
    }
    updated = []
    for line in trace_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["official_success"] = success_by_id.get(str(item.get("instance_id")))
        updated.append(item)
    trace_file.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in updated) + ("\n" if updated else ""),
        encoding="utf-8",
    )


def summarize(
    *,
    args: argparse.Namespace,
    topology: dict[str, Any],
    decisions: list[RouteDecision],
    official_file: Path,
    run_results_file: Path,
    summary_file: Path,
    task_skill_roots: list[Path] | None = None,
) -> None:
    official = load_json(official_file) if official_file.is_file() else {}
    run_results = load_json(run_results_file) if run_results_file.is_file() else {}
    source_tokens = int((topology.get("metrics") or {}).get("source_skill_tokens_est") or 0)
    always_on_tokens = estimate_tokens(extract_always_on_body(args.topology_skill_dir))
    loaded_nodes = [decision.loaded_tokens_est for decision in decisions]
    avg_loaded_nodes = sum(loaded_nodes) / len(loaded_nodes) if loaded_nodes else 0.0
    avg_loaded_total = always_on_tokens + avg_loaded_nodes
    task_skill_tokens: list[int] = []
    for root in task_skill_roots or []:
        skill_md = root / args.skill_name / "SKILL.md"
        if skill_md.is_file():
            task_skill_tokens.append(estimate_tokens(skill_md.read_text(encoding="utf-8", errors="replace")))
    avg_task_skill_tokens = (
        sum(task_skill_tokens) / len(task_skill_tokens)
        if task_skill_tokens
        else avg_loaded_total
    )
    router_mode_counts = Counter(decision.router_mode for decision in decisions)
    summary = {
        "status": "completed",
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "tte_task_level_graph_routed_execution",
        "execution_mode": run_results.get("mode") or "skip_inference",
        "executed_instances": run_results.get("executed_instances"),
        "reused_instances": run_results.get("reused_instances"),
        "data_path": str(args.data_path),
        "eval_range": [args.start_idx, args.end_idx],
        "model": args.model,
        "router_mode": args.router_mode,
        "router_model": args.router_model,
        "embedding_provider": args.embedding_provider if args.router_mode == "embedding" else None,
        "embedding_model_path": str(args.embedding_model_path) if args.router_mode == "embedding" else None,
        "embedding_model": embedding_service_model_name(args) if args.router_mode == "embedding" else None,
        "embedding_base_url": openai_embedding_base_url(args)
        if args.router_mode == "embedding" and args.embedding_provider == "openai"
        else None,
        "router_mode_counts": dict(router_mode_counts),
        "router_node_max_chars": ROUTER_NODE_MAX_CHARS,
        "routing_design": (
            "auto foundational execution base + adaptive embedding topology retrieval + runtime-safe AAE node pruning"
            if args.router_mode == "embedding"
            else "auto foundational execution base + adaptive LLM graph retrieval + runtime-safe AAE node pruning"
        ),
        "router_cache_path": str(args.router_cache_path) if args.router_cache_path else None,
        "seed": args.seed,
        "workers": args.workers,
        "top_k": args.top_k,
        "foundational_node_ids": sorted({
            node_id
            for decision in decisions
            for node_id in decision.foundational_node_ids
        }),
        "source_skill_tokens_est": source_tokens,
        "always_on_tokens_est": always_on_tokens,
        "avg_loaded_node_tokens_est": avg_loaded_nodes,
        "avg_loaded_skill_tokens_est": avg_loaded_total,
        "avg_task_skill_tokens_est": avg_task_skill_tokens,
        "estimated_context_reduction_vs_full": (1.0 - avg_task_skill_tokens / source_tokens) if source_tokens else None,
        "context_budget_policy": "adaptive_route_nodes_with_full_skill_guard",
        "route_count": len({decision.route_id for decision in decisions}),
        "instance_count": len(decisions),
        "task_skill_count": len(task_skill_roots or []),
        "routing_trace": str(args.routing_trace_file),
        "run_results_file": str(run_results_file),
        "official_results_file": str(official_file),
        "topology_skill_dir": str(args.topology_skill_dir),
        "official_summary": official.get("summary") or {},
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    official_summary = summary.get("official_summary") or {}
    print(
        "[Result summary] "
        f"TTE: tasks={official_summary.get('fully_correct_instances')}/{official_summary.get('total_instances')}, "
        f"routes={summary.get('route_count')}, "
        f"router={dict(router_mode_counts)}, "
        f"test_cases={official_summary.get('passed_test_cases')}/{official_summary.get('total_test_cases')}, "
        f"soft={float(official_summary.get('avg_soft_score') or 0.0) * 100:.1f}%, "
        f"hard={float(official_summary.get('avg_hard_score') or 0.0) * 100:.1f}%",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SkillCAT TTE with LLM graph-routed skill injection.")
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--topology-skill-dir", required=True, type=Path)
    parser.add_argument("--skill-name", default="xlsx", choices=SPREADSHEET_SKILL_NAMES)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--generation-config", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--router-mode", choices=["llm_graph", "embedding"], default="llm_graph")
    parser.add_argument("--router-model")
    parser.add_argument("--router-generation-config")
    parser.add_argument("--router-cache-path", type=Path)
    parser.add_argument("--embedding-provider", choices=["local", "openai"], default="local")
    parser.add_argument("--embedding-model-path", type=Path, default=Path(DEFAULT_EMBEDDING_MODEL_PATH))
    parser.add_argument("--embedding-device", default="cuda:0")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--embedding-base-url", default=DEFAULT_EMBEDDING_BASE_URL)
    parser.add_argument("--embedding-api-key", default="EMPTY")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL_NAME)
    parser.add_argument("--semantic-guard", action="store_true", default=None)
    parser.add_argument("--missing-only", action="store_true")
    parser.add_argument("--skip-inference", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_path = args.data_path.resolve()
    args.topology_skill_dir = args.topology_skill_dir.resolve()
    args.run_dir = args.run_dir.resolve()
    if args.end_idx is not None and args.end_idx <= args.start_idx:
        raise ValueError("--end-idx must be greater than --start-idx")
    args.router_model = args.router_model or args.model
    args.router_generation_config = args.router_generation_config or args.generation_config
    if args.embedding_batch_size <= 0:
        raise ValueError("--embedding-batch-size must be positive")
    args.embedding_model_path = args.embedding_model_path.resolve()
    args.embedding_base_url = openai_embedding_base_url(args)
    args.embedding_model = embedding_service_model_name(args)
    if args.router_cache_path is None:
        args.router_cache_path = args.run_dir / "router_cache" / "openai_client_cache.diskcache"
    else:
        args.router_cache_path = args.router_cache_path.resolve()
    args.routing_trace_file = args.run_dir / "routing_trace.jsonl"
    topology_file = args.topology_skill_dir / "skill_topology.json"
    if not topology_file.is_file():
        raise FileNotFoundError(f"missing topology file: {topology_file}")

    topology = load_json(topology_file)
    # Retrieve only from the deployable topology of the final AAE skill. Filter
    # nodes known to fail at runtime, but do not pre-delete others by task terms.
    nodes = filter_deployable_nodes(args.topology_skill_dir, topology)
    if not nodes:
        raise RuntimeError(f"topology contains no routable nodes: {topology_file}")
    topology["nodes"] = nodes
    nodes_by_id = {str(node["id"]): node for node in nodes}
    source_tokens = int((topology.get("metrics") or {}).get("source_skill_tokens_est") or 0)
    always_on_tokens = estimate_tokens(extract_always_on_body(args.topology_skill_dir))
    foundational_node_ids = topology_foundational_node_ids(
        topology,
        nodes_by_id,
        source_tokens=source_tokens,
        always_on_tokens=always_on_tokens,
    )
    if args.router_mode == "embedding" and args.embedding_provider == "local":
        load_embedding_backend(args.embedding_model_path, args.embedding_device)
    elif args.router_mode == "embedding" and args.embedding_provider == "openai":
        encode_openai_embeddings(args, ["SkillCAT embedding router healthcheck"])
    raw_foundational_count = len(topology_foundational_node_ids(topology, nodes_by_id))
    if raw_foundational_count != len(foundational_node_ids):
        print(
            "[Result summary] "
            f"TTE foundational budget: kept {len(foundational_node_ids)}/{raw_foundational_count} "
            f"auto foundational nodes to reduce prompt noise",
            flush=True,
        )
    dataset = load_dataset(str(args.data_path))
    effective_end_idx = args.end_idx if args.end_idx is not None else len(dataset)
    instances = dataset[args.start_idx : effective_end_idx]
    if not instances:
        raise RuntimeError(f"no instances selected for TTE range [{args.start_idx}, {effective_end_idx})")
    # Use a fixed dataset slice for execution and evaluation so duplicate IDs
    # cannot make --instance_ids expand to extra records.
    eval_data_dir = materialize_subset_dataset(
        args.data_path,
        args.run_dir / "selected_dataset",
        instances,
    )

    # Route each task with one LLM retrieval. Concurrency changes throughput,
    # not retrieval semantics.
    indexed_decisions: list[tuple[int, RouteDecision]] = []
    router_workers = max(1, min(args.workers, ROUTER_MAX_WORKERS, len(instances) or 1))
    with ThreadPoolExecutor(max_workers=router_workers) as executor:
        futures = {
            executor.submit(
                decide_route,
                instance,
                data_path=args.data_path,
                nodes=nodes,
                nodes_by_id=nodes_by_id,
                top_k=args.top_k,
                foundational_node_ids=foundational_node_ids,
                source_tokens=source_tokens,
                always_on_tokens=always_on_tokens,
                args=args,
            ): index
            for index, instance in enumerate(instances)
        }
        progress = tqdm(
            as_completed(futures),
            total=len(futures),
            desc="TTE graph retrieval",
            unit="task",
        )
        routed = 0
        for future in progress:
            indexed_decisions.append((futures[future], future.result()))
            routed += 1
            progress.set_postfix(routed=routed)
    decisions = [decision for _index, decision in sorted(indexed_decisions, key=lambda item: item[0])]

    args.run_dir.mkdir(parents=True, exist_ok=True)
    task_skills_dir = args.run_dir / "task_skills"
    task_skills_dir.mkdir(parents=True, exist_ok=True)

    routing_payloads = [routing_trace_payload(decision) for decision in decisions]

    final_output_dir = args.run_dir / "outputs"
    if not args.missing_only:
        removed_outputs = remove_outputs_for_instances(final_output_dir, decisions)
        if removed_outputs:
            print(f"[skillcat tte] removed {removed_outputs} stale final output item(s) before task execution", flush=True)

    task_skill_root_by_index: dict[int, Path] = {}
    task_prepare_progress = tqdm(
        enumerate(decisions, start=1),
        total=len(decisions),
        desc="TTE task-context preparation",
        unit="task",
    )
    for display_index, decision in task_prepare_progress:
        index = display_index - 1
        task_label = task_label_for(index, decision)
        task_prepare_progress.set_postfix(task=task_label)
        task_skill_root = task_skills_dir / task_label
        prepare_route_root(
            compiled_skill_dir=args.topology_skill_dir,
            route_root=task_skill_root,
            skill_name=args.skill_name,
            topology=topology,
            selected_node_ids=list(decision.selected_node_ids),
            decision=decision,
        )
        task_skill_root_by_index[index] = task_skill_root
        routing_payloads[index]["task_skill_root"] = str(task_skill_root)
        routing_payloads[index]["task_label"] = task_label

    args.routing_trace_file.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in routing_payloads) + ("\n" if routing_payloads else ""),
        encoding="utf-8",
    )

    all_task_jobs = [
        RoutedTaskJob(
            index=index,
            decision=decision,
            task_label=task_label_for(index, decision),
            task_skill_root=task_skill_root_by_index[index],
        )
        for index, decision in enumerate(decisions)
    ]
    task_jobs = list(all_task_jobs)
    if args.missing_only:
        before = len(task_jobs)
        task_jobs = [
            job for job in task_jobs
            if not decision_has_outputs(job.decision, final_output_dir, eval_data_dir)
        ]
        print(
            f"[skillcat tte] missing_only skipped {before - len(task_jobs)} existing task(s), "
            f"{len(task_jobs)} remaining",
            flush=True,
        )

    merged_results_file = args.run_dir / "outputs" / "results.json"
    executed_results_by_index: dict[int, InstanceResult] = {}
    task_elapsed = 0.0
    if not args.skip_inference and task_jobs:
        task_started = time.monotonic()
        executed_results_by_index = execute_routed_tasks(
            args,
            task_jobs,
            output_dir=final_output_dir,
            work_dir=args.run_dir / "work",
            log_dir=args.run_dir / "logs",
        )
        task_elapsed = time.monotonic() - task_started
    if not args.skip_inference:
        full_results = [
            executed_results_by_index.get(job.index) or reused_instance_result(job.decision)
            for job in all_task_jobs
        ]
        result_args = argparse.Namespace(model=args.model, run_seed=args.seed)
        payload = _serialize_results(
            result_args,
            "cli_skill_preloaded_agent",
            [to_benchmark_instance(job.decision.instance) for job in all_task_jobs],
            full_results,
            extra={
                "parallel_workers": max(1, min(args.workers, len(task_jobs) or 1)),
                "elapsed_seconds": task_elapsed,
                "mode": "tte_task_level_routed_execution",
                "executed_instances": len(task_jobs),
                "reused_instances": len(all_task_jobs) - len(task_jobs),
            },
        )
        merged_results_file.parent.mkdir(parents=True, exist_ok=True)
        merged_results_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            "[Result summary] "
            f"TTE task execution completed: executed={len(task_jobs)}, reused={len(all_task_jobs) - len(task_jobs)}, "
            f"runner_success={sum(1 for item in executed_results_by_index.values() if item.success)}/{len(task_jobs)}, "
            f"workers={payload.get('parallel_workers')}, elapsed={float(payload.get('elapsed_seconds') or 0.0):.1f}s",
            flush=True,
        )

    official_file = args.run_dir / "outputs" / "eval_official_results.json"
    if not args.skip_inference:
        postprocess_outputs(args, eval_data_dir)
        started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f">>>> [{started_at}] START: TTE official evaluator", flush=True)
        run_command(
            [
                sys.executable,
                "evaluate_with_official.py",
                "--data_path",
                str(eval_data_dir),
                "--output_dir",
                str(args.run_dir / "outputs"),
                "--results_file",
                str(official_file),
                "--start_idx",
                "0",
                "--end_idx",
                str(len(instances)),
                "--verbose",
            ],
            ROOT_DIR,
            args.run_dir / "official_eval.log",
            tee_to_console=True,
        )
        ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"<<<< [{ended_at}] END: TTE official evaluator", flush=True)
        annotate_routing_trace(args.routing_trace_file, official_file)

    summarize(
        args=args,
        topology=topology,
        decisions=decisions,
        official_file=official_file,
        run_results_file=merged_results_file,
        summary_file=args.run_dir.parent / "tte_run_summary.json",
        task_skill_roots=[job.task_skill_root for job in all_task_jobs],
    )


if __name__ == "__main__":
    main()
