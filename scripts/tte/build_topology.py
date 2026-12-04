#!/usr/bin/env python3
"""Build refined TTE topology artifacts from the final AAE skill.

This file keeps the stable splitting utilities from the original TTE builder,
but fixes the refined SkillCAT contract explicitly:
final AAE skill -> skill graph -> per-task LLM graph retrieval.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.skillcat_tte_scripts import build_topology as base  # noqa: E402


# Foundational nodes provide only a small execution-stability base. Creation
# skills retain a few extra JSON and command-protocol nodes so pruning still
# produces a valid output file.
FOUNDATIONAL_MAX_NODES = 10
PROTOCOL_FOUNDATIONAL_TITLE_PRIORITY = (
    "shell command generation guidelines",
    "script payload integrity",
    "json syntax validation",
    "critical json syntax for multi line commands",
    "error recovery rule",
    "final verification protocol",
    "working with openpyxl",
)
WORKFLOW_FOUNDATIONAL_TITLE_PRIORITY = (
    "xlsx task solving",
    "critical preserve original workbook structure",
    "pre execution checklist",
    "production execution protocol",
    "pre task complete verification checklist",
    "output verification",
    "output verification protocol",
    "final verification protocol",
    "pre final verification",
    "working with openpyxl",
)
CREATION_PROTOCOL_TITLE_PRIORITY = (
    "pre execution json validation",
    "pre submission command checklist",
    "json action structure",
    "valid bash command formats use these",
    "code execution best practices",
    "debugging protocol",
)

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
RUNTIME_UNSAFE_NODE_MARKERS = (
    # openpyxl Cell objects do not expose a .formula attribute. Nodes that
    # recommend it cause a predictable AttributeError and are unsafe at runtime.
    "never assign formula strings to .value",
)
RUNTIME_UNSAFE_NODE_REGEXES = (
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.formula\s*="),
    re.compile(r"`?\.formula\s*=`?"),
)


def normalize_markdown_boundaries(text: str) -> str:
    """Repair joined headings before TTE partitions an AAE-merged skill."""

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
    """Repair displayed headings without affecting graph partitioning."""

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


def normalize_title(value: object) -> str:
    text = str(value or "").lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def is_runtime_unsafe_node_block(block: str) -> bool:
    """Reject source-skill nodes incompatible with the execution library.

    TTE prunes an AAE skill for deployment. A merged node that recommends an
    API known to fail at runtime must not be deployed, because pruning would
    otherwise amplify the faulty guidance.
    """

    text = block.lower()
    return (
        any(marker in text for marker in RUNTIME_UNSAFE_NODE_MARKERS)
        or any(pattern.search(block) for pattern in RUNTIME_UNSAFE_NODE_REGEXES)
    )


def select_node_ids_by_title(nodes: list[dict[str, Any]], title_priority: tuple[str, ...]) -> list[str]:
    by_title = {normalize_title(node.get("title")): str(node["id"]) for node in nodes}
    selected: list[str] = []
    for title in title_priority:
        node_id = by_title.get(title)
        if node_id and node_id not in selected:
            selected.append(node_id)
        if len(selected) >= FOUNDATIONAL_MAX_NODES:
            break
    return selected


def select_refined_foundational_node_ids(nodes: list[dict[str, Any]]) -> list[str]:
    """Select the smallest general execution base for TTE.

    These nodes still come directly from the final AAE skill. Task-specific
    formula, text, and grid guidance is retrieved per task instead of being
    injected into every context.
    """

    # Deepening skills usually contain shell, JSON, script, recovery, and
    # openpyxl protocols. Prefer them to retain execution stability.
    protocol_nodes = select_node_ids_by_title(nodes, PROTOCOL_FOUNDATIONAL_TITLE_PRIORITY)
    if protocol_nodes:
        return protocol_nodes

    # Creation skills may lack explicit protocol nodes. Retain the original
    # XLSX workflow, save, validation, and tool-call guidance in that case.
    workflow_nodes = select_node_ids_by_title(nodes, WORKFLOW_FOUNDATIONAL_TITLE_PRIORITY)
    if workflow_nodes:
        protocol_fallback = select_node_ids_by_title(nodes, CREATION_PROTOCOL_TITLE_PRIORITY)
        return (workflow_nodes + [
            node_id for node_id in protocol_fallback if node_id not in workflow_nodes
        ])[:FOUNDATIONAL_MAX_NODES]

    # If headings were rewritten, fall back to the original scoring logic.
    return base.select_foundational_node_ids(nodes, limit=FOUNDATIONAL_MAX_NODES)


def build_faithful_core_skill(
    *,
    metadata: dict[str, str],
    core_blocks: list[str],
    nodes: list[dict[str, Any]],
    token_note: str,
) -> str:
    """Render a TTE core that remains faithful to the final AAE skill.

    TTE selectively loads the final skill rather than inventing a new execution
    protocol. The core contains only always-on source blocks, while routed
    nodes retain the original source text.
    """

    direct_core_blocks = [repair_runtime_context_markdown(block) for block in core_blocks if block.strip()]
    if not direct_core_blocks:
        direct_core_blocks = ["Use the routed guidance selected from the final AAE skill."]

    lines = [
        base.render_frontmatter(metadata).rstrip(),
        "",
        "\n\n".join(direct_core_blocks).strip(),
        "",
        "## Context Budget",
        "",
        token_note,
        "",
        "## Routable Source Skill Blocks",
        "",
        "The original source blocks are stored under `references/subskills/`; runtime task skills stitch selected blocks verbatim.",
        "",
    ]
    return "\n".join(lines)


def fallback_node_blocks(body: str, selected_core: list[str], node_blocks: list[str]) -> list[str]:
    if node_blocks:
        return node_blocks
    source = body.strip() or "\n\n".join(selected_core).strip()
    if not source:
        source = "Use the always-on spreadsheet execution rules."
    return ["## Whole Skill Routed Fallback\n\n" + source]


def write_refined_topology(
    *,
    skill_dir: Path,
    output_dir: Path,
    skill_name: str,
    max_core_blocks: int,
) -> dict[str, Any]:
    skill_md_path = skill_dir / "SKILL.md"
    if not skill_md_path.is_file():
        raise FileNotFoundError(f"SKILL.md missing: {skill_md_path}")

    raw_skill = skill_md_path.read_text(encoding="utf-8")
    frontmatter, body = base.strip_frontmatter(raw_skill)
    body = normalize_markdown_boundaries(body)
    metadata = base.parse_frontmatter(frontmatter)
    blocks = base.split_major_markdown_sections(body, max_heading_level=3)
    if len(blocks) <= 2:
        blocks = base.split_markdown_blocks(body)

    selected_core, node_blocks = base.split_skill_dag_blocks(blocks, max_core_blocks=max_core_blocks)
    node_blocks = fallback_node_blocks(body, selected_core, node_blocks)
    has_recalc = (skill_dir / "recalc.py").is_file()
    # Keep compilation faithful to the final AAE skill. Injecting synthetic
    # rules would change validated behavior instead of selectively loading it.
    core_blocks = [repair_runtime_context_markdown(block) for block in selected_core]
    runtime_unsafe_blocks: list[str] = []
    safe_node_blocks: list[str] = []
    for block in node_blocks:
        if is_runtime_unsafe_node_block(block):
            runtime_unsafe_blocks.append(base.block_heading(block))
            continue
        safe_node_blocks.append(block)
    if safe_node_blocks:
        node_blocks = safe_node_blocks
    elif runtime_unsafe_blocks:
        raise RuntimeError(
            "all routable TTE skill nodes were filtered as runtime-unsafe: "
            + ", ".join(runtime_unsafe_blocks)
        )
    nodes = base.build_skill_dag_nodes(node_blocks)
    if not nodes:
        raise RuntimeError("failed to build any routable TTE skill node")
    foundational_node_ids = select_refined_foundational_node_ids(nodes)
    base.assert_dag(nodes)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "references" / "subskills").mkdir(parents=True, exist_ok=True)

    for node in nodes:
        node_path = output_dir / node["content_file"]
        node_path.parent.mkdir(parents=True, exist_ok=True)
        # TTE prunes the AAE skill, so node files must retain the original
        # source block without generated headings, summaries, or rewrites.
        node_path.write_text(repair_runtime_context_markdown(node.pop("_content")) + "\n", encoding="utf-8")

    source_tokens = base.estimate_tokens(body)
    always_on_text = "\n\n".join(core_blocks)
    core_tokens = base.estimate_tokens(always_on_text)
    token_note = (
        f"Approximate source skill tokens: {source_tokens}. "
        f"Approximate always-on core tokens before routed subskills: {core_tokens}. "
        "The refined TTE runner loads only LLM-selected graph nodes per task."
    )
    core_skill = build_faithful_core_skill(
        metadata=metadata,
        core_blocks=core_blocks,
        nodes=nodes,
        token_note=token_note,
    )
    if has_recalc:
        core_skill = base.rewrite_recalc_paths(core_skill, output_dir / "recalc.py")
    (output_dir / "SKILL.md").write_text(core_skill, encoding="utf-8")
    dag_summary = base.render_skill_dag_summary(nodes)
    (output_dir / "skill_dag_summary.md").write_text(dag_summary, encoding="utf-8")
    base.copy_auxiliary_files(skill_dir, output_dir)

    skill_ir = base.build_skill_dag_ir(
        skill_dir=skill_dir,
        metadata=metadata,
        core_blocks=core_blocks,
        nodes=nodes,
        source_tokens=source_tokens,
        core_tokens=core_tokens,
    )
    (output_dir / "skill_ir.json").write_text(
        json.dumps(skill_ir, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    topology = {
        "schema_version": "skillcat_tte_topology_refine_v1",
        "topology_mode": "skill_dag",
        "execution_mode": "llm_graph_routed_compact_skill",
        "skill_ir": "skill_ir.json",
        "source_skill_dir": str(skill_dir.resolve()),
        "skill_name": skill_name,
        "pruning_contract": "task-specific subset of final AAE skill source blocks; no generated runtime guidance",
        "core_skill": "SKILL.md",
        "nodes": nodes,
        "dag_summary_file": "skill_dag_summary.md",
        "dag_summary": dag_summary,
        "direct_load_defaults": {
            # Foundational nodes still come from the final AAE skill. A small
            # execution and validation base prevents task-level over-pruning
            # from disrupting behavior already validated by AAE.
            "always_include_foundational": True,
            "foundational_node_ids": foundational_node_ids,
        },
        "metrics": {
            "source_skill_tokens_est": source_tokens,
            "compact_skill_tokens_est": base.estimate_tokens(core_skill),
            "core_blocks": len(core_blocks),
            "node_count": len(nodes),
            "runtime_unsafe_blocks_filtered": runtime_unsafe_blocks,
        },
    }
    (output_dir / "skill_topology.json").write_text(
        json.dumps(topology, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return topology


def main() -> None:
    parser = argparse.ArgumentParser(description="Build refined SkillCAT TTE topology artifacts.")
    parser.add_argument("--skill-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--skill-name", default="xlsx", choices=base.SPREADSHEET_SKILL_NAMES)
    parser.add_argument("--topology-mode", default="skill_dag", choices=["skill_dag"])
    parser.add_argument("--max-core-blocks", type=int, default=16)
    args = parser.parse_args()

    topology = write_refined_topology(
        skill_dir=args.skill_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        skill_name=args.skill_name,
        max_core_blocks=args.max_core_blocks,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(args.output_dir),
                "topology_mode": topology["topology_mode"],
                "execution_mode": topology["execution_mode"],
                "node_count": topology["metrics"]["node_count"],
                "source_tokens_est": topology["metrics"]["source_skill_tokens_est"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
