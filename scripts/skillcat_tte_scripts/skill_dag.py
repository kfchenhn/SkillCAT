#!/usr/bin/env python3
"""SkillCAT TTE skill-DAG compilation layer.

The refined TTE builder (``scripts/tte/build_topology.py``) compiles the final
AAE skill into a *routable topology*: a small always-on core plus a set of
capability nodes whose original markdown bodies are kept verbatim on disk.
This module implements the DAG-oriented API that builder expects, using only
the standard library so that it can be imported without side effects.

Design contract (see ``scripts/tte/routed_eval.py`` for the consumer):

* Every node carries ``id``, ``title``, ``summary``, ``keywords``, ``tags``,
  ``requires``, ``distilled_rules``, ``specificity_score``,
  ``generality_score`` and ``content_file``.
* ``requires`` holds node ids of prerequisite nodes. The runtime expands these
  automatically (``expand_dependencies``), so an empty list is valid.
* ``_content`` is a transient field holding the original source block. The
  builder pops it and writes it to ``content_file`` before serialising the
  topology, ensuring routed context is faithful to the AAE-merged skill.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+#.\-]{2,}")
_STOPWORDS = frozenset(
    """the and for with from this that are was were not you your use using when
    each other into then than have has had can may should must will would could
    before after always only also more most some any all if in on at to of is it
    as by be do does did done or a an we they them their our its file files cell
    cells sheet sheets workbook workbooks value values step steps task tasks
    make sure check please note example examples following below above here
    """.split()
)
_TAG_KEYWORDS = (
    ("formula", ("formula", "function", "lookup", "vlookup", "sumif", "index", "match")),
    ("openpyxl", ("openpyxl", "python", "script", "pandas")),
    ("formatting", ("format", "style", "color", "font", "border", "number format")),
    ("validation", ("verify", "validation", "check", "validate", "inspect", "recalc")),
    ("structure", ("sheet", "row", "column", "merge", "range", "workbook")),
    ("io", ("save", "output", "write", "json", "command", "bash", "shell")),
)


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "node"


def _heading(block: str) -> str:
    for line in block.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            return re.sub(r"\s+", " ", match.group(2)).strip()
    return "Skill Guidance"


def _keywords(block: str, limit: int = 14) -> list[str]:
    counts: dict[str, int] = {}
    for raw in _WORD_RE.findall(block.lower()):
        word = raw.strip(".-")
        if len(word) < 3 or word in _STOPWORDS:
            continue
        counts[word] = counts.get(word, 0) + 1
    ranked = sorted(counts, key=lambda w: (-counts[w], w))
    return ranked[:limit]


def _tags(block: str) -> list[str]:
    text = block.lower()
    return [tag for tag, needles in _TAG_KEYWORDS if any(n in text for n in needles)]


def _summary(block: str, limit: int = 240) -> str:
    lines = []
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("```"):
            continue
        stripped = re.sub(r"^[-*>\d.)\s]+", "", stripped).strip()
        if stripped:
            lines.append(stripped)
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text)
    return text[:limit].rstrip()


def _rules(block: str, limit: int = 6) -> list[str]:
    rules: list[str] = []
    for line in block.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("- ") or stripped.startswith("* ") or re.match(r"^\d+[.)]\s", stripped)):
            continue
        content = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", stripped).strip()
        if 12 <= len(content) <= 220:
            rules.append(content)
        if len(rules) >= limit:
            break
    return rules


def split_major_markdown_sections(body: str, max_heading_level: int = 3) -> list[str]:
    """Split markdown at headings up to ``max_heading_level``.

    Fenced code blocks are respected so that a ``#`` inside a shell snippet is
    never mistaken for a section boundary.
    """

    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in body.replace("\r\n", "\n").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        match = _HEADING_RE.match(line)
        is_boundary = bool(match) and not in_fence and len(match.group(1)) <= max_heading_level
        if is_boundary and current:
            blocks.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return [block for block in blocks if block]


def split_skill_dag_blocks(
    blocks: list[str], max_core_blocks: int = 16
) -> tuple[list[str], list[str]]:
    """Split sections into an always-on core and routable capability nodes.

    At least one node is kept whenever possible: TTE needs a routable set even
    for compact skills, and the runtime falls back to the whole skill when no
    node survives.
    """

    if not blocks:
        return [], []
    limit = max(0, int(max_core_blocks))
    if limit >= len(blocks):
        limit = max(0, len(blocks) - 1)
    return blocks[:limit], blocks[limit:]


def build_skill_dag_nodes(node_blocks: list[str]) -> list[dict[str, Any]]:
    """Build routing metadata for one capability node per source block."""

    nodes: list[dict[str, Any]] = []
    for index, block in enumerate(node_blocks, start=1):
        title = _heading(block)
        node_id = f"node_{index:03d}_{_slug(title)[:48]}"
        keywords = _keywords(block)
        tags = _tags(block)
        words = len(block.split())
        nodes.append(
            {
                "id": node_id,
                "title": title,
                "summary": _summary(block),
                "keywords": keywords,
                "tags": tags,
                "requires": [],
                "distilled_rules": _rules(block),
                # Generic titles describe reusable execution protocol; specific
                # titles describe narrow task behavior. Used by deterministic
                # retrieval as a tie-breaker.
                "generality_score": round(min(1.0, 0.25 + 0.05 * len(tags)), 3),
                "specificity_score": round(min(1.0, 0.20 + 0.02 * len(keywords) + words / 2000.0), 3),
                "content_file": f"references/subskills/{node_id}.md",
                "_content": block,
            }
        )
    return nodes


def select_foundational_node_ids(nodes: list[dict[str, Any]], limit: int = 10) -> list[str]:
    """Fallback selection of always-on nodes when title priorities do not match."""

    ranked = sorted(
        nodes,
        key=lambda node: (
            -float(node.get("generality_score") or 0.0),
            float(node.get("specificity_score") or 0.0),
            str(node["id"]),
        ),
    )
    return [str(node["id"]) for node in ranked[: max(0, int(limit))]]


def render_skill_dag_summary(nodes: list[dict[str, Any]]) -> str:
    """Render a compact, human- and LLM-readable topology summary."""

    lines = [
        "# SkillCAT Routable Skill Topology",
        "",
        "The runtime reads node metadata for routing and loads the original",
        "source block from `content_file` only for selected nodes.",
        "",
        f"Total capability nodes: {len(nodes)}",
        "",
    ]
    for node in nodes:
        lines.extend(
            [
                f"## {node['id']} — {node.get('title', '')}",
                "",
                f"- Summary: {node.get('summary', '')}",
                f"- Keywords: {', '.join(str(k) for k in node.get('keywords') or [])}",
                f"- Tags: {', '.join(str(t) for t in node.get('tags') or [])}",
                f"- Requires: {', '.join(str(r) for r in node.get('requires') or []) or '(none)'}",
                f"- Source: `{node.get('content_file', '')}`",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def build_skill_dag_ir(
    *,
    skill_dir: Path,
    metadata: dict[str, str],
    core_blocks: list[str],
    nodes: list[dict[str, Any]],
    source_tokens: int,
    core_tokens: int,
) -> dict[str, Any]:
    """Build the intermediate representation persisted as ``skill_ir.json``."""

    public_nodes = [
        {key: value for key, value in node.items() if key != "_content"}
        for node in nodes
    ]
    dependency_edges = [
        {"source": dep, "target": node["id"], "type": "requires"}
        for node in public_nodes
        for dep in node.get("requires") or []
    ]
    return {
        "schema_version": "skillcat_skill_ir_v1",
        "topology_mode": "skill_dag",
        "source_skill_dir": str(Path(skill_dir).resolve()),
        "metadata": dict(metadata),
        "always_on_rules": [
            {"id": f"core_rule_{index:03d}", "heading": _heading(block), "text": block}
            for index, block in enumerate(core_blocks, start=1)
        ],
        "capability_nodes": public_nodes,
        "dependency_edges": dependency_edges,
        "metrics": {
            "source_tokens_est": int(source_tokens),
            "core_tokens_est": int(core_tokens),
            "core_blocks": len(core_blocks),
            "node_count": len(public_nodes),
        },
    }
