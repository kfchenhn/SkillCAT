#!/usr/bin/env python3
"""Build a topology-aware task execution deployment artifact for a skill corpus.

This script is intentionally self-contained under scripts/skillcat_tte_scripts. It does
not modify runner or agent code. The output skill can be consumed by the
existing cli_skill_preloaded agent because routing is performed by companion
TTE scripts that materialize temporary skill roots per route.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SPREADSHEET_SKILL_NAMES = ("xlsx", "xlsx-122B", "xlsx-35B")


@dataclass(frozen=True)
class NodeTemplate:
    id: str
    summary: str
    capsule: list[str]
    validation: list[str]
    conflicts: list[str]
    risk_tags: list[str]
    assets: dict[str, list[str]]
    triggers: dict[str, list[str]]
    requires: list[str]
    source_refs: list[str]
    priority_base: float
    content_patterns: list[str]


NODE_TEMPLATES: list[NodeTemplate] = [
    NodeTemplate(
        id="formula_recalculation",
        summary="Write formulas with relative references, run LibreOffice recalculation, and verify calculated values.",
        capsule=[
            "Use formulas when the answer should remain dynamic; build formulas with row/column variables, never one hardcoded reference copied across a range.",
            "After saving any workbook containing formulas, run the generated skill's absolute `recalc.py` path on the output file.",
            "Reload with `data_only=True` and scan target cells for `#REF!`, `#DIV/0!`, `#VALUE!`, `#N/A`, and `#NAME?` before TASK_COMPLETE.",
            "Prefer simple LibreOffice-compatible formulas; if a complex formula fails, simplify or compute static values only after documenting why formulas are unsafe.",
        ],
        validation=[
            "Verify first, middle, and last formulas use the intended relative row/column references.",
            "Run recalc.py and confirm zero formula errors before TASK_COMPLETE.",
            "Reload with data_only=True and verify target cells have calculated values.",
        ],
        conflicts=["static_value_fallback_without_documentation", "pandas_write_preserve_format"],
        risk_tags=["formula_error", "stale_formula_cache", "off_by_one"],
        assets={"scripts": ["recalc.py"], "references": ["formula-recalculation-guide.md", "formula-recalculation-workflow.md", "formula-error-fixes.md"]},
        triggers={
            "instruction_keywords": [
                "formula",
                "calculate",
                "calculation",
                "sum",
                "total",
                "average",
                "ratio",
                "percentage",
                "growth",
                "count",
                "lookup",
                "vlookup",
                "iferror",
                "cell",
                "cells",
            ],
            "sheet_signals": ["numeric columns", "formula cells", "header row"],
            "instruction_type": ["Sheet-Level Manipulation", "Workbook-Level Manipulation"],
            "answer_position": ["cell", "range"],
            "negative_keywords": ["format only", "color only", "highlight only"],
        },
        requires=["script_execution", "preserve_workbook_structure"],
        source_refs=[
            "formula-recalculation-guide.md",
            "formula-recalculation-workflow.md",
            "formula-error-fixes.md",
        ],
        priority_base=0.90,
        content_patterns=[
            "recalculat",
            "formula",
            "#REF",
            "#DIV/0",
            "relative references",
            "LibreOffice",
        ],
    ),
    NodeTemplate(
        id="script_execution",
        summary="Use robust file-based Python scripts and recover from malformed action or shell execution patterns.",
        capsule=[
            "For existing workbooks, load the input workbook and save to the exact `output_path` early, then modify that output workbook in place so a valid file exists even if later verification needs another pass.",
            "For non-trivial logic, write a task-local `.py` file with `cat > solution.py <<'PY'`, then execute it; avoid long `python -c` commands.",
            "Use absolute `input.xlsx` and `output.xlsx` paths from the task prompt; create temporary files only inside `working_directory`.",
            "After each script run, inspect errors and switch patterns immediately if JSON/action parsing or shell quoting fails.",
            "Keep scripts idempotent: load input, modify, save exact output path, then verify file existence and workbook readability.",
        ],
        validation=[
            "Check the output file exists and is non-empty after script execution.",
            "If a command/action parse error occurs, change execution pattern instead of repeating the failed command.",
        ],
        conflicts=["long_inline_python_command", "incremental_echo_script_append"],
        risk_tags=["action_parse_error", "shell_quoting_error", "stale_temp_file"],
        assets={"scripts": [], "references": ["code-execution-patterns.md", "script-execution-patterns.md", "action-execution-patterns.md"]},
        triggers={
            "instruction_keywords": [
                "code",
                "script",
                "macro",
                "vba",
                "execute",
                "run",
                "automatically",
                "loop",
                "program",
            ],
            "sheet_signals": ["large table", "many rows", "multiple sheets"],
            "instruction_type": ["Sheet-Level Manipulation", "Workbook-Level Manipulation"],
            "answer_position": ["cell", "range", "sheet"],
            "negative_keywords": [],
        },
        requires=[],
        source_refs=[
            "code-execution-patterns.md",
            "script-execution-patterns.md",
            "action-execution-patterns.md",
        ],
        priority_base=0.88,
        content_patterns=[
            "file-based",
            "heredoc",
            "script execution",
            "ACTION",
            "JSON parsing",
            "temp_script",
        ],
    ),
    NodeTemplate(
        id="index_alignment",
        summary="Map pandas rows and Excel coordinates carefully to avoid off-by-one and answer_position errors.",
        capsule=[
            "Parse `answer_position` first and identify the exact target sheet, start row, start column, and allowed range.",
            "If the workbook already has headers in row 1 and `answer_position` starts at row 2, treat row 2 as the first data output row, not a replacement header row.",
            "Remember pandas is 0-based while Excel/openpyxl is 1-based; if row 1 is headers, pandas row 0 maps to Excel row 2.",
            "Before writing bulk output, print or inspect source headers and 2-3 sample rows with both pandas indices and Excel coordinates.",
            "After writing, validate first, middle, and last target cells to catch off-by-one and range truncation errors.",
        ],
        validation=[
            "Print or inspect the parsed answer_position and target coordinate bounds before writing.",
            "Validate at least three source-to-target coordinate mappings after writing.",
        ],
        conflicts=["implicit_dataframe_to_excel_offset"],
        risk_tags=["off_by_one", "wrong_answer_range", "header_overwrite"],
        assets={"scripts": [], "references": ["index-conversion-guide.md"]},
        triggers={
            "instruction_keywords": [
                "row",
                "column",
                "position",
                "corresponding",
                "range",
                "output",
                "headers",
                "header",
                "starting",
                "start from",
                "cell",
            ],
            "sheet_signals": ["header row", "explicit range", "answer range"],
            "instruction_type": ["Sheet-Level Manipulation"],
            "answer_position": ["range", "cell"],
            "negative_keywords": [],
        },
        requires=["preserve_workbook_structure"],
        source_refs=["index-conversion-guide.md"],
        priority_base=0.84,
        content_patterns=[
            "0-based",
            "1-based",
            "answer_position",
            "Header Row",
            "Post-Modification Cell Position",
        ],
    ),
    NodeTemplate(
        id="preserve_workbook_structure",
        summary="Preserve templates, formatting, sheet names, output paths, and existing workbook structure while editing.",
        capsule=[
            "Use openpyxl for edits that must preserve existing workbook structure, formulas, styles, merged cells, or sheet names.",
            "Prefer editing a copy of the input workbook saved at `output_path`; avoid rebuilding the workbook unless the task explicitly asks for a new table or workbook.",
            "Never overwrite row 1 headers or existing template regions unless explicitly requested; stay inside `answer_position` when provided.",
            "Copy or preserve styles from nearby/example cells when adding rows or ranges to a formatted template.",
            "Always save to the exact `output_path`; do not derive a separate output location from the input file path.",
        ],
        validation=[
            "Reload the output workbook and confirm expected sheet names still exist.",
            "Spot-check styles or formulas in unchanged template areas to detect accidental corruption.",
            "Verify writes stayed inside answer_position unless the task explicitly required broader edits.",
        ],
        conflicts=["pandas_write_preserve_format"],
        risk_tags=["template_corruption", "wrong_output_path", "sheet_name_mismatch"],
        assets={"scripts": [], "references": []},
        triggers={
            "instruction_keywords": [
                "preserve",
                "format",
                "formatting",
                "template",
                "maintain",
                "existing",
                "style",
                "worksheet",
                "sheet",
                "named",
                "tab",
                "output path",
            ],
            "sheet_signals": ["formatted cells", "multiple sheets", "named sheets"],
            "instruction_type": [
                "Sheet-Level Manipulation",
                "Workbook-Level Manipulation",
                "Formatting",
            ],
            "answer_position": ["cell", "range", "sheet"],
            "negative_keywords": [],
        },
        requires=["script_execution"],
        source_refs=[],
        priority_base=0.86,
        content_patterns=[
            "Preserve Existing",
            "Output Path Handling",
            "Worksheet Naming",
            "openpyxl",
            "pandas limitation",
            "existing template",
        ],
    ),
    NodeTemplate(
        id="data_filter_sort_transform",
        summary="Filter, sort, delete, deduplicate, aggregate, and transform table rows while preserving headers and ranges.",
        capsule=[
            "Build transformations from inspected headers and actual used ranges; do not assume column positions from the prompt alone.",
            "Preserve headers unless the task explicitly asks to rebuild the whole table; clear only the exact old output area before repopulating.",
            "When writing filtered or grouped results into `answer_position`, leave surplus destination cells blank rather than carrying stale values or filling zeros.",
            "For deletes and filters, iterate from bottom to top or build a new row list to avoid shifting mistakes.",
            "For sorting/deduplication, encode all keys exactly as requested and verify sample rows before and after transformation.",
        ],
        validation=[
            "Count source rows, filtered/deleted rows, and output rows when possible.",
            "Verify sort/dedup keys on representative rows after transformation.",
            "Confirm headers and old output regions are handled as intended.",
        ],
        conflicts=["header_deletion", "in_place_forward_row_delete"],
        risk_tags=["row_shift_error", "incorrect_sort_key", "duplicate_handling_error"],
        assets={"scripts": [], "references": ["conditional-cell-handling.md"]},
        triggers={
            "instruction_keywords": [
                "filter",
                "sort",
                "delete",
                "remove",
                "duplicate",
                "deduplicate",
                "unique",
                "aggregate",
                "summarize",
                "combine",
                "merge",
                "split",
                "group",
                "match",
                "criteria",
                "lowest",
                "highest",
                "alphabetical",
            ],
            "sheet_signals": ["header row", "large table", "multiple sections"],
            "instruction_type": ["Sheet-Level Manipulation"],
            "answer_position": ["range", "sheet"],
            "negative_keywords": ["format only", "color only"],
        },
        requires=["script_execution", "index_alignment", "preserve_workbook_structure"],
        source_refs=["conditional-cell-handling.md"],
        priority_base=0.87,
        content_patterns=[
            "Data Transformation",
            "Header Preservation",
            "Conditional Cell",
            "Defensive Value",
            "sort",
            "filter",
        ],
    ),
    NodeTemplate(
        id="cross_sheet_lookup_merge",
        summary="Join, compare, or move data across multiple sheets using stable keys and exact sheet references.",
        capsule=[
            "List workbook sheet names and confirm exact spelling before building cross-sheet logic.",
            "Normalize join keys deliberately, but preserve output text values and casing when the benchmark expects exact cell content.",
            "For mapping sheets, prefer cell reference formulas when dynamic linkage is required; otherwise write verified static values.",
            "Validate unmatched keys, duplicate keys, and 2-3 known source-to-target rows before finalizing.",
        ],
        validation=[
            "List workbook sheet names and assert required sheets exist before cross-sheet operations.",
            "Report unmatched and duplicate key counts when doing joins/lookups.",
            "Verify 2-3 source-to-target mappings after writing.",
        ],
        conflicts=["unverified_sheet_name", "lossy_key_normalization"],
        risk_tags=["sheet_name_mismatch", "duplicate_key", "unmatched_key"],
        assets={"scripts": [], "references": []},
        triggers={
            "instruction_keywords": [
                "sheet",
                "sheets",
                "tab",
                "tabs",
                "lookup",
                "match",
                "merge",
                "combine",
                "compare",
                "cross-sheet",
                "another sheet",
                "from sheet",
                "to sheet",
                "workbook",
            ],
            "sheet_signals": ["multiple sheets", "cross-sheet references"],
            "instruction_type": ["Sheet-Level Manipulation", "Workbook-Level Manipulation"],
            "answer_position": ["range", "sheet"],
            "negative_keywords": [],
        },
        requires=["preserve_workbook_structure", "index_alignment"],
        source_refs=[],
        priority_base=0.85,
        content_patterns=[
            "multiple sheets",
            "Cross-sheet",
            "Preserving Text Values",
            "sheet names",
            "lookup",
            "mapping data between sheets",
        ],
    ),
    NodeTemplate(
        id="format_color_handling",
        summary="Read or write colors, formatting, number formats, and conditional formatting without corrupting workbook style.",
        capsule=[
            "Inspect fills, fonts, number formats, and alignment from source/example cells before writing formatted output.",
            "Use openpyxl style copies for existing templates; avoid pandas writes when formatting must be preserved.",
            "When filtering by color, compare normalized RGB/fill values and handle theme/indexed colors defensively.",
            "After saving, reload the output and verify both values and expected style attributes in target cells.",
        ],
        validation=[
            "Inspect representative source/example cell styles before applying formats.",
            "Reload output and verify target fill/font/number-format attributes.",
        ],
        conflicts=["pandas_write_preserve_format"],
        risk_tags=["style_loss", "theme_color_mismatch", "format_overwrite"],
        assets={"scripts": [], "references": []},
        triggers={
            "instruction_keywords": [
                "format",
                "formatting",
                "color",
                "colour",
                "highlight",
                "yellow",
                "fill",
                "font",
                "style",
                "background",
                "conditional formatting",
                "number format",
            ],
            "sheet_signals": ["formatted cells", "cell fills", "font colors"],
            "instruction_type": ["Formatting", "Sheet-Level Manipulation"],
            "answer_position": ["cell", "range"],
            "negative_keywords": [],
        },
        requires=["preserve_workbook_structure"],
        source_refs=[],
        priority_base=0.80,
        content_patterns=[
            "Color Coding",
            "number formatting",
            "font",
            "fill",
            "PatternFill",
            "formatting",
        ],
    ),
    NodeTemplate(
        id="defensive_value_handling",
        summary="Handle blanks, zeros, None/NaN, dates, text casing, and type normalization before modifying cells.",
        capsule=[
            "Distinguish blank/None from meaningful zero; leave cells blank when a condition does not apply.",
            "Normalize date, text, and numeric keys before comparisons, but preserve final displayed text/casing when required.",
            "For time-only outputs, preserve or apply the time number format instead of writing full datetimes when the expected cell displays only a time.",
            "Check for empty rows, hidden whitespace, and mixed types before formulas, lookups, filters, and grouping.",
            "Use guards for division, missing values, and optional fields to avoid formula errors and accidental string coercion.",
        ],
        validation=[
            "Check representative blanks, zeros, dates, and text keys before modification.",
            "Verify blanks remain blank where the task requires no applicable value.",
        ],
        conflicts=["blank_to_zero_coercion", "lossy_type_inference"],
        risk_tags=["blank_zero_confusion", "type_mismatch", "date_parse_error"],
        assets={"scripts": [], "references": ["conditional-cell-handling.md"]},
        triggers={
            "instruction_keywords": [
                "blank",
                "empty",
                "zero",
                "none",
                "nan",
                "date",
                "text",
                "string",
                "case",
                "type",
                "if blank",
                "leave blank",
                "no data",
            ],
            "sheet_signals": ["mixed types", "blank cells", "date columns"],
            "instruction_type": ["Sheet-Level Manipulation"],
            "answer_position": ["cell", "range"],
            "negative_keywords": [],
        },
        requires=["preserve_workbook_structure"],
        source_refs=["conditional-cell-handling.md"],
        priority_base=0.78,
        content_patterns=[
            "Defensive Value",
            "None/NaN",
            "empty vs zero",
            "dates",
            "data types",
            "text values",
        ],
    ),
    NodeTemplate(
        id="financial_modeling_formats",
        summary="Apply financial model conventions for assumptions, hardcodes, signs, colors, and numeric formats.",
        capsule=[
            "Use standard financial coloring only when the existing workbook does not define a conflicting convention.",
            "Put assumptions in separate cells and reference them from formulas rather than hardcoding constants.",
            "Verify sign conventions from labels, sample balances, and debit/credit headers before applying formulas.",
            "Apply appropriate number formats for currency, percentages, multiples, years, zeros, and negatives.",
        ],
        validation=[
            "Verify sign convention against labels or sample balances before applying formulas.",
            "Spot-check number formats on representative output cells.",
        ],
        conflicts=["unverified_sign_convention"],
        risk_tags=["sign_convention_error", "financial_format_error"],
        assets={"scripts": [], "references": []},
        triggers={
            "instruction_keywords": [
                "financial",
                "finance",
                "model",
                "revenue",
                "ebitda",
                "valuation",
                "currency",
                "percentage",
                "growth",
                "assumption",
                "debit",
                "credit",
                "balance",
            ],
            "sheet_signals": ["financial terms", "numeric columns", "formula cells"],
            "instruction_type": ["Sheet-Level Manipulation", "Workbook-Level Manipulation"],
            "answer_position": ["cell", "range"],
            "negative_keywords": [],
        },
        requires=["formula_recalculation", "format_color_handling"],
        source_refs=[],
        priority_base=0.76,
        content_patterns=[
            "Financial models",
            "Color Coding",
            "Number Formatting",
            "Sign Convention",
            "Documentation Requirements",
        ],
    ),
]


CORE_PATTERNS = [
    "Requirements for Outputs",
    "All Excel files",
    "Zero Formula Errors",
    "Preserve Existing Templates",
    "Output Path Handling",
    "Safe Script Generation",
    "LibreOffice Required",
    "Recalculation Script Path",
    "MANDATORY: Formula Recalculation Required",
    "Common Workflow",
    "Output Verification Protocol",
    "Final Output Verification",
    "Library Selection",
    "Tool Invocation Best Practices",
]


STABILITY_CORE_RULES = [
    "For existing workbook edits, prefer `openpyxl.load_workbook(input_path)` and save to the provided `output_path`; use pandas only for analysis or bulk transforms where type inference cannot change expected cell values.",
    "Before modifying cells, list sheet names and inspect headers plus 2-3 representative rows/cells. Do not assume sheet names, header rows, or column positions from the prompt alone.",
    "Treat `answer_position` as the exact writable target unless the task explicitly asks for broader edits. If row 1 already contains headers and the target starts at row 2, row 2 is the first data row.",
    "Preserve displayed text, casing, blanks, dates, times, and number formats unless the task asks to change them. Do not convert blanks to zeros or time-only cells to full datetimes.",
    "After saving, verify the output file path, reload the workbook, and inspect the target cells before `TASK_COMPLETE`; if verification fails, fix the script instead of reporting success.",
]


MANDATORY_CORE_BLOCKS = [
    (
        "Output Path Handling",
        """### Output Path Handling
**CRITICAL**: Always write the final workbook to the `output_path` variable provided by the task context.
- Never derive the final output path from `input_path`, the current directory, `/tmp`, or an internal work directory.
- Never hardcode custom final paths like `./output.xlsx` unless that exact string is the provided `output_path`.
- For existing workbook edits, load from `input_path` and save with `wb.save(output_path)`.
- A task is not complete until `output_path` exists and is non-empty.""",
    ),
    (
        "Safe Script Generation",
        """### Safe Script Generation
Use robust, parse-safe command patterns for spreadsheet work.
- For non-trivial logic, write one task-local script file, run it, then inspect the output. Avoid long inline `python -c` commands with nested quotes.
- Do not build scripts with repeated `echo >>` appends to shared temp files; stale lines can leak between attempts.
- Prefer task-local filenames such as `solution.py` in the current working directory, or a unique file under the task work directory.
- If the tool reports `Failed to parse your action`, do not repeat the same action. Shorten the command, close both JSON braces, and switch to a simpler file-writing pattern.""",
    ),
    (
        "Mandatory Formula Recalculation Required",
        """### MANDATORY: Formula Recalculation Required
After writing or modifying any formulas with openpyxl, recalculate before completing the task.

Required workflow:
1. Write formulas.
2. Save the workbook to `output_path`.
3. Run the generated skill's absolute `recalc.py` path on `output_path`.
4. Reload with `data_only=True` and verify the target cells contain calculated values.

Skipping recalculation leaves formula caches empty, which often appears in evaluation as `None` values.""",
    ),
    (
        "Common Workflow",
        """## Common Workflow
1. Inspect workbook structure: sheet names, headers, target ranges, and 2-3 representative rows.
2. Choose the editing tool: use openpyxl for formulas, formats, workbook structure, and exact cell edits; use pandas only for analysis or bulk transforms where type coercion is safe.
3. Modify only the requested cells or `answer_position` range unless the task explicitly requires broader edits.
4. Save exactly to `output_path`.
5. Verify `output_path` exists and can be opened.
6. Recalculate formulas when formulas are present.
7. Reload the saved workbook and spot-check first, middle, and last target cells before `TASK_COMPLETE`.""",
    ),
    (
        "Output Verification Protocol",
        """### Output Verification Protocol
Before marking any spreadsheet task complete:
- Check `os.path.exists(output_path)` and `os.path.getsize(output_path) > 0`.
- Reload the saved workbook with openpyxl and verify expected sheet names still exist.
- Inspect target cells for values, formulas, number formats, and preserved casing/spacing as required by the task.
- Scan target cells for `#REF!`, `#DIV/0!`, `#VALUE!`, `#N/A`, and `#NAME?`.
- If verification fails, fix the script and save again instead of reporting success.""",
    ),
    (
        "Tool Invocation Best Practices",
        """### Tool Invocation Best Practices
Keep tool actions short, valid, and recoverable.
- Emit exactly one valid action object at a time.
- Always close the JSON object for `arguments` and the outer action object.
- Keep command strings simple when recovering from parser errors.
- If a parser error happens, change the next command shape; repeating the same malformed command wastes turns and can prevent output creation.""",
    ),
]


def strip_frontmatter(text: str) -> tuple[str, str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?", text, re.DOTALL)
    if not match:
        return "", text
    return match.group(1), text[match.end() :]


def parse_frontmatter(frontmatter: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in frontmatter.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        parsed[key.strip()] = value.strip().strip("\"'")
    return parsed


def render_frontmatter(metadata: dict[str, str]) -> str:
    lines = ["---"]
    for key in ("name", "description", "license"):
        if key in metadata and metadata[key]:
            value = metadata[key].replace('"', '\\"')
            if key == "description":
                lines.append(f'{key}: "{value}"')
            else:
                lines.append(f"{key}: {value}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"


def split_markdown_blocks(body: str) -> list[str]:
    """Split markdown into heading-led blocks while keeping preamble."""
    lines = body.splitlines()
    blocks: list[list[str]] = []
    current: list[str] = []
    in_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
        is_heading = bool(re.match(r"^#{1,4}\s+", line)) and not in_fence
        if is_heading and current:
            blocks.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return ["\n".join(block).strip() for block in blocks if "\n".join(block).strip()]


def block_heading(block: str) -> str:
    for line in block.splitlines():
        match = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if match:
            return re.sub(r"\s+", " ", match.group(2)).strip()
    return "Preamble"


def slugify(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "node"


def load_json(path: Path | None) -> Any:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def extract_assessment_stats(payload: Any) -> dict[str, Any]:
    stats = {
        "average_score": None,
        "selected_patch_count": 0,
        "status_counts": {},
        "label_counts": {},
        "source_tasks": [],
    }
    if not isinstance(payload, dict):
        return stats
    assessments = payload.get("assessments")
    if not isinstance(assessments, list):
        assessments = []
    scores: list[float] = []
    source_tasks: list[str] = []
    label_counts: dict[str, int] = {}
    for item in assessments:
        if not isinstance(item, dict):
            continue
        if item.get("selected_for_merge"):
            stats["selected_patch_count"] += 1
        label = str(item.get("label") or "")
        if label:
            label_counts[label] = label_counts.get(label, 0) + 1
        try:
            scores.append(float(item.get("score")))
        except (TypeError, ValueError):
            pass
        for source_id in item.get("source_instance_ids") or []:
            source_tasks.append(str(source_id))
    stats["average_score"] = sum(scores) / len(scores) if scores else None
    stats["label_counts"] = label_counts
    stats["status_counts"] = payload.get("status_counts") or {}
    stats["source_tasks"] = sorted(set(source_tasks))
    return stats


def collect_reference_text(skill_dir: Path, ref_names: list[str]) -> str:
    parts: list[str] = []
    for ref_name in ref_names:
        ref_path = skill_dir / "references" / ref_name
        if ref_path.is_file():
            parts.append(ref_path.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def blocks_for_template(blocks: list[str], template: NodeTemplate, reference_text: str) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    patterns = [p.lower() for p in template.content_patterns]
    for block in blocks:
        lower = block.lower()
        if any(pattern.lower() in lower for pattern in patterns):
            key = hashlib.sha1(block.encode("utf-8")).hexdigest()
            if key not in seen:
                selected.append(block)
                seen.add(key)
    if reference_text:
        selected.append("## Source Reference Material\n\n" + reference_text.strip())
    return selected


def select_core_blocks(blocks: list[str], max_blocks: int) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    patterns = [pattern.lower() for pattern in CORE_PATTERNS]
    for block in blocks:
        heading = block_heading(block).lower()
        lower = block.lower()
        if any(pattern.lower() in heading or pattern.lower() in lower[:800] for pattern in patterns):
            key = hashlib.sha1(block.encode("utf-8")).hexdigest()
            if key not in seen:
                selected.append(block)
                seen.add(key)
    if not selected and blocks:
        selected.append(blocks[0])
    return selected[:max_blocks]


def ensure_mandatory_core_blocks(core_blocks: list[str]) -> list[str]:
    """Keep deployment-critical behavior in the always-on TTE core.

    AAE may merge or rename headings, so the pattern-based selector can miss
    rules that are essential for reliable routed execution. These compact
    fallback blocks make output creation, action recovery, formula
    recalculation, and final verification unconditional.
    """
    selected = list(core_blocks)
    corpus = "\n\n".join(selected).lower()
    for title, block in MANDATORY_CORE_BLOCKS:
        if title.lower() in corpus:
            continue
        selected.append(block)
        corpus += "\n\n" + block.lower()
    return selected


def score_template_presence(template: NodeTemplate, blocks: list[str], reference_text: str) -> int:
    corpus = "\n\n".join(blocks) + "\n\n" + reference_text
    lower = corpus.lower()
    return sum(1 for pattern in template.content_patterns if pattern.lower() in lower)


def render_node_reference(template: NodeTemplate, node_blocks: list[str], original_ref_names: list[str]) -> str:
    lines = [
        f"# {template.summary}",
        "",
        "## When to use",
        "",
        "Use this node when the routed task matches the triggers in `skill_topology.json`.",
        "",
        "## Capsule",
        "",
    ]
    for item in template.capsule:
        lines.append(f"- {item}")
    lines.extend([
        "",
        "## Required Validation",
        "",
    ])
    for item in template.validation:
        lines.append(f"- {item}")
    if template.conflicts:
        lines.extend([
            "",
            "## Conflicts To Avoid",
            "",
        ])
        for item in template.conflicts:
            lines.append(f"- {item}")
    if template.risk_tags:
        lines.extend([
            "",
            "## Risk Tags",
            "",
            ", ".join(template.risk_tags),
        ])
    lines.extend([
        "",
        "## Guidance",
        "",
    ])
    if node_blocks:
        lines.append("\n\n".join(node_blocks).strip())
    else:
        lines.extend([
            "- Inspect the workbook before editing.",
            "- Apply this pattern only when its trigger evidence is present.",
            "- Verify the exact output file before completing the task.",
        ])
    if original_ref_names:
        lines.extend([
            "",
            "## Original references",
            "",
        ])
        for ref_name in original_ref_names:
            lines.append(f"- Derived from original reference `{ref_name}`.")
    lines.append("")
    return "\n".join(lines)


def normalize_priority(value: float) -> float:
    return max(0.0, min(1.0, round(value, 4)))


def build_nodes(
    skill_dir: Path,
    blocks: list[str],
    assessment_stats: dict[str, Any],
    min_presence: int,
) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    average_score = assessment_stats.get("average_score")
    score_boost = 0.0
    if isinstance(average_score, (int, float)):
        score_boost = min(0.08, max(0.0, float(average_score) / 50.0))

    all_source_tasks = assessment_stats.get("source_tasks") or []
    for template in NODE_TEMPLATES:
        reference_text = collect_reference_text(skill_dir, template.source_refs)
        presence = score_template_presence(template, blocks, reference_text)
        if presence < min_presence and template.source_refs:
            presence = max(presence, 1)
        if presence < min_presence:
            continue
        priority = normalize_priority(template.priority_base + score_boost + min(0.06, presence * 0.01))
        node = {
            "id": template.id,
            "summary": template.summary,
            "capsule": list(template.capsule),
            "validation": list(template.validation),
            "conflicts": list(template.conflicts),
            "risk_tags": list(template.risk_tags),
            "triggers": copy.deepcopy(template.triggers),
            "requires": list(template.requires),
            "evidence": {
                "aae_score": average_score,
                "selected_patch_count": assessment_stats.get("selected_patch_count", 0),
                "source_tasks": all_source_tasks[:40],
                "label_counts": assessment_stats.get("label_counts", {}),
            },
            "reference": f"references/{template.id}.md",
            "assets": {
                "reference": f"references/{template.id}.md",
                "scripts": list(template.assets.get("scripts", [])),
                "source_references": list(template.assets.get("references", [])),
            },
            "priority": priority,
            "content_presence_score": presence,
        }
        nodes.append(node)

    node_ids = {node["id"] for node in nodes}
    for node in nodes:
        node["requires"] = [dep for dep in node["requires"] if dep in node_ids and dep != node["id"]]
    return nodes


def assert_dag(nodes: list[dict[str, Any]]) -> None:
    graph = {node["id"]: list(node.get("requires") or []) for node in nodes}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_id: str, stack: list[str]) -> None:
        if node_id in visited:
            return
        if node_id in visiting:
            raise ValueError("Cycle in topology: " + " -> ".join(stack + [node_id]))
        visiting.add(node_id)
        for dep in graph.get(node_id, []):
            visit(dep, stack + [node_id])
        visiting.remove(node_id)
        visited.add(node_id)

    for node_id in graph:
        visit(node_id, [])


def copy_auxiliary_files(source: Path, target: Path) -> None:
    for child in source.iterdir():
        if child.name in {"SKILL.md", "references", "skill_topology.json"}:
            continue
        destination = target / child.name
        if child.is_dir():
            if child.name == "__pycache__":
                continue
            shutil.copytree(child, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(child, destination)



def build_core_skill(
    metadata: dict[str, str],
    core_blocks: list[str],
    nodes: list[dict[str, Any]],
    token_note: str,
) -> str:
    metadata = dict(metadata)
    metadata.setdefault("name", "xlsx")
    metadata["description"] = (
        "Topology-routed spreadsheet skill core with always-on constraints. "
        "Conditional node summaries are materialized by TTE routing."
    )
    lines = [render_frontmatter(metadata).rstrip(), "", "# Topology-Aware Task Execution XLSX Core", ""]
    lines.extend(
        [
            "This core is always loaded. Conditional long-tail guidance is stored in node references and selected node summaries are injected by TTE route materialization when task signals match.",
            "",
            "## Always-On Rules",
            "",
            "\n\n".join(core_blocks).strip(),
            "",
            "## TTE Stability Guardrails",
            "",
            "\n".join(f"- {item}" for item in STABILITY_CORE_RULES),
            "",
            "## Conditional Topology",
            "",
            f"`skill_topology.json` contains {len(nodes)} conditional nodes. The TTE router materializes selected node summaries into this skill for routed evaluation. When a routed node lists a reference path, read that file only if the task needs the detailed pattern.",
            "",
        ]
    )
    lines.extend(["", "## Context Budget", "", token_note, ""])
    return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text)))


def rewrite_recalc_paths(text: str, recalc_path: Path) -> str:
    """Point recalc.py guidance at the generated skill directory."""
    resolved = str(recalc_path.resolve())
    text = re.sub(r"/[^\s`'\"\)]+/recalc\.py", resolved, text)
    text = re.sub(r"(?<![\w/.-])python\s+recalc\.py\b", f"python {resolved}", text)
    text = text.replace("`recalc.py`", f"`{resolved}`")
    return text


def build_skill_ir(
    *,
    skill_dir: Path,
    metadata: dict[str, str],
    core_blocks: list[str],
    nodes: list[dict[str, Any]],
    assessment_path: Path | None,
    training_metadata_path: Path | None,
    source_tokens: int,
    core_tokens: int,
) -> dict[str, Any]:
    atomic_rules = [
        {
            "id": f"core_rule_{idx:03d}",
            "scope": "always_on",
            "heading": block_heading(block),
            "text": block,
        }
        for idx, block in enumerate(core_blocks, start=1)
    ]
    dependency_edges = [
        {"source": dep, "target": node["id"], "type": "requires"}
        for node in nodes
        for dep in node.get("requires", [])
    ]
    conflict_edges = [
        {"source": node["id"], "target": conflict, "type": "conflicts"}
        for node in nodes
        for conflict in node.get("conflicts", [])
    ]
    runtime_assets: list[dict[str, Any]] = []
    for path in sorted(skill_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(skill_dir).as_posix()
        if rel == "SKILL.md" or "__pycache__" in rel:
            continue
        asset_type = "reference" if rel.startswith("references/") else "script" if path.suffix == ".py" else "file"
        runtime_assets.append({"path": rel, "type": asset_type})
    evidence_records = []
    if assessment_path is not None:
        evidence_records.append({"provider": "aae", "path": str(assessment_path.resolve())})
    if training_metadata_path is not None:
        evidence_records.append({"provider": "training_metadata", "path": str(training_metadata_path.resolve())})

    return {
        "schema_version": "skillcat_skill_ir_v1",
        "source_skill_dir": str(skill_dir.resolve()),
        "metadata": metadata,
        "atomic_rules": atomic_rules,
        "capability_nodes": nodes,
        "dependency_edges": dependency_edges,
        "conflict_edges": conflict_edges,
        "runtime_assets": runtime_assets,
        "evidence_records": evidence_records,
        "metrics": {
            "source_skill_tokens_est": source_tokens,
            "core_rules": len(atomic_rules),
            "core_tokens_est": core_tokens,
            "capability_node_count": len(nodes),
            "dependency_edge_count": len(dependency_edges),
            "conflict_edge_count": len(conflict_edges),
            "runtime_asset_count": len(runtime_assets),
        },
    }


def write_topology(
    *,
    skill_dir: Path,
    output_dir: Path,
    assessment_path: Path | None,
    training_metadata_path: Path | None,
    skill_name: str,
    max_core_blocks: int,
    min_presence: int,
) -> dict[str, Any]:
    skill_md_path = skill_dir / "SKILL.md"
    if not skill_md_path.is_file():
        raise FileNotFoundError(f"SKILL.md missing: {skill_md_path}")

    raw_skill = skill_md_path.read_text(encoding="utf-8")
    frontmatter, body = strip_frontmatter(raw_skill)
    metadata = parse_frontmatter(frontmatter)
    blocks = split_markdown_blocks(body)
    core_blocks = select_core_blocks(blocks, max_blocks=max_core_blocks)
    core_blocks = ensure_mandatory_core_blocks(core_blocks)
    assessment_stats = extract_assessment_stats(load_json(assessment_path))
    nodes = build_nodes(skill_dir, blocks, assessment_stats, min_presence=min_presence)
    assert_dag(nodes)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    references_dir = output_dir / "references"
    references_dir.mkdir(parents=True, exist_ok=True)

    for node in nodes:
        template = next(item for item in NODE_TEMPLATES if item.id == node["id"])
        reference_text = collect_reference_text(skill_dir, template.source_refs)
        node_blocks = blocks_for_template(blocks, template, reference_text)
        (references_dir / f"{node['id']}.md").write_text(
            render_node_reference(template, node_blocks, template.source_refs),
            encoding="utf-8",
        )

    full_tokens = estimate_tokens(body)
    core_without_note = "\n\n".join(core_blocks)
    core_tokens = estimate_tokens(core_without_note)
    skill_ir = build_skill_ir(
        skill_dir=skill_dir,
        metadata=metadata,
        core_blocks=core_blocks,
        nodes=nodes,
        assessment_path=assessment_path,
        training_metadata_path=training_metadata_path,
        source_tokens=full_tokens,
        core_tokens=core_tokens,
    )
    (output_dir / "skill_ir.json").write_text(
        json.dumps(skill_ir, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    token_note = (
        f"Approximate source skill tokens: {full_tokens}. "
        f"Approximate always-on core tokens before node summaries: {core_tokens}. "
        "Route materialization appends only selected node summaries and references."
    )
    core_skill = build_core_skill(metadata, core_blocks, nodes, token_note)
    if (skill_dir / "recalc.py").is_file():
        core_skill = rewrite_recalc_paths(core_skill, output_dir / "recalc.py")
    (output_dir / "SKILL.md").write_text(core_skill, encoding="utf-8")
    copy_auxiliary_files(skill_dir, output_dir)

    topology = {
        "schema_version": "skillcat_tte_topology_v1",
        "skill_ir": "skill_ir.json",
        "source_skill_dir": str(skill_dir.resolve()),
        "assessment_summary": str(assessment_path.resolve()) if assessment_path else None,
        "training_metadata": str(training_metadata_path.resolve()) if training_metadata_path else None,
        "skill_name": skill_name,
        "core_skill": "SKILL.md",
        "nodes": nodes,
        "routing_defaults": {
            "top_k": 4,
            "threshold": 0.18,
            "dependency_bonus": 0.0,
            "negative_keyword_penalty": 0.35,
        },
        "metrics": {
            "source_skill_tokens_est": full_tokens,
            "core_skill_tokens_est": estimate_tokens(core_skill),
            "core_blocks": len(core_blocks),
            "node_count": len(nodes),
        },
    }
    (output_dir / "skill_topology.json").write_text(
        json.dumps(topology, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return topology


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SkillCAT TTE topology artifacts.")
    parser.add_argument("--skill-dir", required=True, type=Path, help="Source skill directory containing SKILL.md")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output topology skill directory")
    parser.add_argument("--assessment-summary", type=Path, default=None, help="AAE assessment summary JSON")
    parser.add_argument("--training-metadata", type=Path, default=None, help="Training metadata JSON/JSONL, optional")
    parser.add_argument("--skill-name", default="xlsx", choices=SPREADSHEET_SKILL_NAMES)
    parser.add_argument("--max-core-blocks", type=int, default=16)
    parser.add_argument("--min-presence", type=int, default=1)
    args = parser.parse_args()

    topology = write_topology(
        skill_dir=args.skill_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        assessment_path=args.assessment_summary.resolve() if args.assessment_summary else None,
        training_metadata_path=args.training_metadata.resolve() if args.training_metadata else None,
        skill_name=args.skill_name,
        max_core_blocks=args.max_core_blocks,
        min_presence=args.min_presence,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(args.output_dir),
                "node_count": topology["metrics"]["node_count"],
                "core_tokens_est": topology["metrics"]["core_skill_tokens_est"],
                "source_tokens_est": topology["metrics"]["source_skill_tokens_est"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


# ---------------------------------------------------------------------------
# SkillCAT refined skill-DAG API
#
# scripts/tte/build_topology.py compiles the evolved skill into a routable DAG
# and expects the six helpers below. They live in skill_dag.py so that the
# SkillCAT-specific compilation layer stays separate from the shared markdown
# utilities above. Re-exporting them here keeps `from ... import build_topology
# as base` working for the refined builder.
# ---------------------------------------------------------------------------
from scripts.skillcat_tte_scripts.skill_dag import (  # noqa: E402,F401
    build_skill_dag_ir,
    build_skill_dag_nodes,
    render_skill_dag_summary,
    select_foundational_node_ids,
    split_major_markdown_sections,
    split_skill_dag_blocks,
)


if __name__ == "__main__":
    main()
