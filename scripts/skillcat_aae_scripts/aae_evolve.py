#!/usr/bin/env python3
"""SkillCAT AAE: assess CCE candidate patches on source-task clones.

This script is intentionally implemented as a sidecar. It imports public helpers
from the existing repository but does not modify trace2skill, CCE, or evolver
source files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from skill_evolver.parallel_evolving_agent import (  # noqa: E402
    ParallelSkillEvolver,
    Patch,
    PatchEdit,
    _apply_patch_edit_to_content,
    chunk_list,
)
from skill_evolver.parallel_success_evolving_agent import (  # noqa: E402
    CombinedParallelSkillEvolver,
)
from skill_evolver.run_parallel_skill_evolution import _compute_dir_diff  # noqa: E402
from skill_evolver.skill_evolving_agent import QUICK_VALIDATE_SCRIPT  # noqa: E402
from spreadsheetbench_support import find_spreadsheet_dir, load_dataset  # noqa: E402
from src.react_agent.models import ApiChatClient, OpenAIClient  # noqa: E402

log = logging.getLogger("skillcat_aae")

SPREADSHEET_SKILL_NAMES = ("xlsx", "xlsx-122B", "xlsx-35B")
DEFAULT_MIN_MERGE_SCORE = 2.0
DEFAULT_TIER_MERGE_BATCH_SIZE = 8
AAE_SCORING_VERSION = "cce_before__contrastive_success_side_original_default_v2"
AAE_MERGE_POLICY_VERSION = "aae_score_tiered_chunked_cce_merge_v5"
AAE_REDUCER_NAME = "score_tiered_chunked_cce_merge"
AAE_SELECTION_POLICY = "min_score_threshold"
PATCH_GUIDANCE_HEADER = "## AAE Candidate Patch Under Test"
PROTECTED_SKILL_FILES = {"LICENSE.txt", "recalc.py"}
AAE_SOURCE_CLONE_SUFFIX = "__aae_original"
AAE_DETAIL_KEYS = {
    "source_id",
    "record_source",
    "aae_record_source",
    "before_patch_success",
    "before_patch_status",
    "before_patch_scoring_basis",
    "cce_mode",
    "success_seed",
    "failure_seed",
    "after_patch_success",
    "baseline_original_success",
    "baseline_original_source",
    "candidate_original_success",
    "candidate_aae_success",
    "candidate_aae_success_rate",
    "score",
    "label",
    "scoring_version",
}
INFRA_ERROR_PATTERNS = (
    "connection error",
    "request failed",
    "api connection",
    "rate limit",
    "authentication",
    "unauthorized",
    "service unavailable",
    "server error",
    "bad gateway",
    "gateway timeout",
    "read timed out",
    "request timed out",
    "connection timed out",
    "api timeout",
    "max retries",
    "connection refused",
    "connection reset",
    "remote protocol",
)
KNOWN_HARMFUL_ACTION_GUIDANCE_PATTERNS = (
    ("use double braces", "not single braces"),
    ("double braces", "platform templating"),
    ("requires {{}}", "not {}"),
    ("required {{}}", "instead of"),
    ("brace syntax ({{}})",),
)


@dataclass
class EvalRunResult:
    eval_results_file: Path
    run_results_file: Path
    status: str
    error: str = ""


@dataclass
class PatchAssessment:
    patch_index: int
    batch_index: int
    source_instance_ids: list[str]
    score: float
    label: str
    original_success_rate: float
    evaluated_instances: int
    details: list[dict]
    eval_results_file: str | None = None
    baseline_eval_results_file: str | None = None
    candidate_eval_results_file: str | None = None
    baseline_original_success_rate: float = 0.0
    candidate_aae_success_rate: float = 0.0
    assessment_status: str = "ok"
    error: str = ""
    scoring_version: str = AAE_SCORING_VERSION
    patch_application: dict = field(default_factory=dict)
    assessment_config: dict = field(default_factory=dict)


def parse_generation_config(value: str | None) -> dict:
    if not value:
        return {}
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def require_allowed_skill_name(skill_dir: Path) -> str:
    name = skill_dir.name
    if name not in SPREADSHEET_SKILL_NAMES:
        raise ValueError(
            f"SpreadsheetBench runner only accepts skill names "
            f"{sorted(SPREADSHEET_SKILL_NAMES)}, got: {name}"
        )
    if not (skill_dir / "SKILL.md").is_file():
        raise FileNotFoundError(f"SKILL.md not found in start skill dir: {skill_dir}")
    return name


def copy_skill_dir(source: Path, dest: Path, overwrite: bool = True) -> None:
    if overwrite and dest.exists():
        shutil.rmtree(dest)
    if not dest.exists():
        shutil.copytree(source, dest)


def patch_recalc_references(skill_dir: Path) -> None:
    """Make recalc.py usage robust when the agent's cwd is the task workdir."""
    skill_md = skill_dir / "SKILL.md"
    recalc_path = (skill_dir / "recalc.py").resolve()
    if not skill_md.is_file() or not recalc_path.is_file():
        return

    recalc_cmd = f"python {recalc_path}"
    text = skill_md.read_text(encoding="utf-8")
    original = text

    replacements = {
        "python recalc.py <excel_file> [timeout_seconds]": (
            f"{recalc_cmd} <excel_file> [timeout_seconds]"
        ),
        "python recalc.py output.xlsx 30": f"{recalc_cmd} output.xlsx 30",
        "python recalc.py output.xlsx": f"{recalc_cmd} output.xlsx",
        "`python recalc.py <filename>`": f"`{recalc_cmd} <filename>`",
        "`recalc.py`": f"`{recalc_path}`",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    guidance = (
        "\n### Recalculation Script Path\n"
        f"The recalculation helper is stored in this skill directory at `{recalc_path}`. "
        "The bash tool runs from each task's working directory, so do not assume "
        "`recalc.py` exists in the current directory. When recalculating formulas, "
        "run the helper by absolute path:\n\n"
        "```bash\n"
        f"{recalc_cmd} <excel_file> [timeout_seconds]\n"
        f"{recalc_cmd} output.xlsx 30\n"
        "```\n"
    )
    if "### Recalculation Script Path" not in text:
        marker = "## Reading and analyzing data"
        if marker in text:
            text = text.replace(marker, guidance + "\n" + marker, 1)
        else:
            text += guidance

    if text != original:
        skill_md.write_text(text, encoding="utf-8")


def prepare_isolated_skills_root(
    source_skill_dir: Path,
    target_root: Path,
    selected_name: str,
    overwrite: bool = True,
) -> Path:
    """Create a runner-compatible skills root that loads only one real skill."""
    if overwrite and target_root.exists():
        shutil.rmtree(target_root)
    target_root.mkdir(parents=True, exist_ok=True)
    for skill_name in SPREADSHEET_SKILL_NAMES:
        skill_dest = target_root / skill_name
        skill_dest.mkdir(parents=True, exist_ok=True)
        if skill_name == selected_name:
            if skill_dest.exists():
                shutil.rmtree(skill_dest)
            shutil.copytree(source_skill_dir, skill_dest)
            patch_recalc_references(skill_dest)
        else:
            (skill_dest / "SKILL.md").write_text(
                "# Stub skill\n\n"
                "This placeholder satisfies run_spreadsheetbench.py skill "
                "directory validation. It intentionally has no YAML frontmatter, "
                "so cli_skill_preloaded will not load it.\n",
                encoding="utf-8",
            )
    return target_root


def load_cce_records(error_json: Path, success_json: Path) -> list[dict]:
    with error_json.open(encoding="utf-8") as fh:
        error_records = json.load(fh)
    with success_json.open(encoding="utf-8") as fh:
        success_records = json.load(fh)
    if not isinstance(error_records, list):
        raise ValueError(f"Expected list in {error_json}")
    if not isinstance(success_records, list):
        raise ValueError(f"Expected list in {success_json}")

    mixed: list[dict] = []
    for record in error_records:
        mixed.append(
            {
                **record,
                "record_source": "error",
                "instance_id": str(record["instance_id"]),
                "source_file": record.get("source_file", ""),
                "items": record.get("items", []),
            }
        )
    for record in success_records:
        mixed.append(
            {
                **record,
                "record_source": "success",
                "instance_id": str(record["instance_id"]),
                "source_file": record.get("source_file", ""),
                "items": record.get("items", []),
            }
        )
    return mixed


def build_client(args: argparse.Namespace):
    generation_config = parse_generation_config(args.generation_config)
    if args.seed is not None:
        generation_config["seed"] = args.seed
    client_kwargs: dict = {"model": args.model}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    if args.api_key:
        client_kwargs["api_key"] = args.api_key
    if args.cache_path:
        client_kwargs["cache_path"] = str(args.cache_path)
    if generation_config:
        client_kwargs["generation_config"] = generation_config
    if args.llm_client == "api_chat":
        client_kwargs.pop("base_url", None)
        client_kwargs.pop("api_key", None)
        client_kwargs["config_path"] = args.api_chat_config
        return ApiChatClient(**client_kwargs)
    return OpenAIClient(**client_kwargs)


def load_candidate_patches(patches_dir: Path) -> list[Patch]:
    if not patches_dir.is_dir():
        raise FileNotFoundError(f"candidate patches dir not found: {patches_dir}")
    patches: list[Patch] = []
    for idx, path in enumerate(sorted(patches_dir.glob("*.json")), start=1):
        data = json.loads(path.read_text(encoding="utf-8"))
        patch = ParallelSkillEvolver._patch_from_data(data)
        batch_index = int(data.get("batch_index") or 0)
        if batch_index <= 0:
            match = re.search(r"(\d+)", path.stem)
            batch_index = int(match.group(1)) if match else idx
        patch.batch_index = batch_index
        patches.append(patch)
    return patches


def write_candidate_patch_guidance(skill_dir: Path, patch: Patch, patch_index: int) -> None:
    """Append one MAP patch as temporary guidance for local AAE assessment."""
    skill_md = skill_dir / "SKILL.md"
    original = skill_md.read_text(encoding="utf-8")
    lines = [
        "",
        "",
        PATCH_GUIDANCE_HEADER,
        "",
        "This temporary section is injected only for SkillCAT AAE assessment.",
        "Follow it as candidate skill guidance when it applies to the task.",
        "",
        f"### Candidate Patch {patch_index}",
        "",
        f"AAE source batch: {patch.batch_index}",
        "",
        "Reasoning:",
        patch.reasoning.strip() or "(no reasoning provided)",
        "",
        "Candidate edit guidance:",
    ]
    for edit_idx, edit in enumerate(patch.edits, start=1):
        lines.extend(
            [
                "",
                f"#### Edit {edit_idx}: {edit.op} {edit.file}",
            ]
        )
        if edit.target_section:
            lines.append(f"Target section: {edit.target_section}")
        if edit.target_text:
            lines.append(f"Target text: {edit.target_text}")
        content = edit.content.strip()
        if content:
            lines.extend(["", content])
        elif edit.old_text:
            lines.extend(["", f"Replace or remove: {edit.old_text}"])
    if patch.changelog_entries:
        lines.extend(["", "Changelog intent:"])
        lines.extend(f"- {entry}" for entry in patch.changelog_entries)
    skill_md.write_text(original.rstrip() + "\n".join(lines) + "\n", encoding="utf-8")


def read_skill_state(skill_dir: Path) -> dict[str, str]:
    """Read the editable skill files used by the JSON patch pipeline."""
    state: dict[str, str] = {}
    skill_md = skill_dir / "SKILL.md"
    if skill_md.is_file():
        state["SKILL.md"] = skill_md.read_text(encoding="utf-8")
    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        for ref_file in sorted(refs_dir.iterdir()):
            if ref_file.is_file():
                state[f"references/{ref_file.name}"] = ref_file.read_text(encoding="utf-8")
    return state


def normalize_section_header(content: str, section: str | None) -> str:
    if not section:
        return ""
    target = section.strip()
    if not target:
        return section
    lines = content.splitlines()
    if any(line.strip() == target for line in lines):
        return section
    target_without_hash = target.lstrip("#").strip()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#") and stripped.lstrip("#").strip() == target_without_hash:
            return stripped
    return section


def normalize_patch_edit(edit: PatchEdit, content: str) -> PatchEdit:
    return PatchEdit(
        file=edit.file or "",
        op=edit.op or "",
        target_section=normalize_section_header(content, edit.target_section),
        target_text=edit.target_text or "",
        content=edit.content or "",
        old_text=edit.old_text or "",
        after_section=normalize_section_header(content, edit.after_section),
    )


def apply_patch_to_state(
    state: dict[str, str],
    patch: Patch,
) -> tuple[dict[str, str], dict]:
    """Apply a candidate JSON patch directly to an in-memory skill state."""
    updated = dict(state)
    applied = 0
    skipped = 0
    skipped_edits: list[dict] = []
    protected_skips: list[str] = []

    for edit in patch.edits:
        if edit.file in PROTECTED_SKILL_FILES or edit.file.endswith("/recalc.py"):
            skipped += 1
            protected_skips.append(edit.file)
            continue
        if edit.op == "delete_file":
            if edit.file in updated:
                del updated[edit.file]
                applied += 1
            else:
                skipped += 1
                skipped_edits.append(
                    {"file": edit.file, "op": edit.op, "reason": "file_not_found"}
                )
            continue
        if edit.op == "create":
            if edit.file in PROTECTED_SKILL_FILES:
                skipped += 1
                protected_skips.append(edit.file)
                continue
            updated[edit.file] = edit.content
            applied += 1
            continue

        before = updated.get(edit.file, "")
        normalized_edit = normalize_patch_edit(edit, before)
        after = _apply_patch_edit_to_content(before, normalized_edit)
        if after == before:
            skipped += 1
            skipped_edits.append(
                {
                    "file": edit.file,
                    "op": edit.op,
                    "target_section": edit.target_section,
                    "target_text": (edit.target_text or "")[:120],
                    "old_text": (edit.old_text or "")[:120],
                    "reason": "no_effect",
                }
            )
        else:
            updated[edit.file] = after
            applied += 1

    return updated, {
        "mode": "programmatic_apply",
        "applied_edits": applied,
        "skipped_edits": skipped,
        "protected_skips": protected_skips,
        "skipped_details": skipped_edits,
    }


def write_skill_state(skill_dir: Path, state: dict[str, str]) -> None:
    existing = set(read_skill_state(skill_dir))
    desired = set(state)
    for rel_path in existing - desired:
        target = skill_dir / rel_path
        if target.is_file() and target.name not in PROTECTED_SKILL_FILES:
            target.unlink()
    for rel_path, content in state.items():
        target = skill_dir / rel_path
        if target.name in PROTECTED_SKILL_FILES:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def prepare_candidate_skills_root(
    start_skill_dir: Path,
    assessment_dir: Path,
    skill_name: str,
    patch: Patch,
    patch_index: int,
) -> Path:
    candidate_skill_dir = assessment_dir / "candidate_skill" / skill_name
    copy_skill_dir(start_skill_dir, candidate_skill_dir, overwrite=True)
    base_state = read_skill_state(candidate_skill_dir)
    patched_state, patch_application = apply_patch_to_state(base_state, patch)
    if patch_application["applied_edits"] > 0:
        write_skill_state(candidate_skill_dir, patched_state)
    else:
        patch_application["mode"] = "guidance_fallback"
        write_candidate_patch_guidance(candidate_skill_dir, patch, patch_index)
    (assessment_dir / "candidate_patch_application.json").write_text(
        json.dumps(patch_application, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    candidate_root = assessment_dir / "skills_root"
    return prepare_isolated_skills_root(candidate_skill_dir, candidate_root, skill_name)


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def write_prompt_file(spreadsheet_dir: Path, instruction: str) -> None:
    prompt = spreadsheet_dir / "prompt.txt"
    if prompt.exists():
        prompt.write_text(instruction + "\n", encoding="utf-8")


def build_source_task_dataset(
    data_path: Path,
    records: list[dict],
    output_dir: Path,
    records_per_patch: int,
) -> tuple[Path, list[dict]]:
    """Create a small SpreadsheetBench-compatible source-task clone dataset."""
    dataset = load_dataset(str(data_path))
    rows_by_id = {str(row["id"]): row for row in dataset}
    output_dir.mkdir(parents=True, exist_ok=True)
    spreadsheet_root = output_dir / "spreadsheet"
    spreadsheet_root.mkdir(parents=True, exist_ok=True)

    clone_rows: list[dict] = []
    manifest: list[dict] = []
    selected = records[:records_per_patch] if records_per_patch > 0 else records

    for record in selected:
        source_id = str(record["instance_id"])
        row = rows_by_id.get(source_id)
        if row is None:
            log.warning("Source instance %s not found in dataset; skipping", source_id)
            continue
        source_dir_raw = find_spreadsheet_dir(str(data_path), row)
        if source_dir_raw is None:
            log.warning("Spreadsheet directory for %s not found; skipping", source_id)
            continue
        source_dir = Path(source_dir_raw)
        clone_id = f"{safe_id(source_id)}{AAE_SOURCE_CLONE_SUFFIX}"
        clone_dir = spreadsheet_root / clone_id
        if clone_dir.exists():
            shutil.rmtree(clone_dir)
        shutil.copytree(source_dir, clone_dir)

        clone_row = copy.deepcopy(row)
        clone_row["id"] = clone_id
        clone_row["spreadsheet_path"] = f"spreadsheet/{clone_id}"
        clone_row["instruction"] = str(row["instruction"])
        clone_row["aae_source_id"] = source_id
        write_prompt_file(clone_dir, clone_row["instruction"])

        clone_rows.append(clone_row)
        manifest.append(
            {
                "clone_id": clone_id,
                "source_id": source_id,
                "record_source": record.get("record_source", ""),
            }
        )

    (output_dir / "dataset.json").write_text(
        json.dumps(clone_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "aae_source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_dir, manifest


def run_command(cmd: list[str], cwd: Path, env: dict[str, str], log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log.info("Running: %s", " ".join(cmd))
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        fh.write(f"\n[exit_code={proc.returncode}]\n")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def result_contains_infra_error(result: dict) -> bool:
    text_parts = [
        str(result.get("error", "")),
        str(result.get("agent_answer", "")),
    ]
    for test_case in result.get("test_cases", []) or []:
        if isinstance(test_case, dict):
            text_parts.extend(
                [
                    str(test_case.get("error", "")),
                    str(test_case.get("agent_answer", "")),
                ]
            )
    text = "\n".join(text_parts).lower()
    return any(pattern in text for pattern in INFRA_ERROR_PATTERNS)


def detect_run_status(run_results_file: Path, expected_instances: int) -> tuple[str, str]:
    if not run_results_file.is_file():
        return "failed", f"run results file missing: {run_results_file}"
    payload = json.loads(run_results_file.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if len(results) < expected_instances:
        return (
            "failed",
            f"run results missing instances: expected {expected_instances}, got {len(results)}",
        )
    infra_count = sum(1 for result in results if result_contains_infra_error(result))
    if infra_count:
        return "infra_error", f"{infra_count}/{len(results)} instance(s) contain API/runtime errors"
    return "ok", ""


def failed_eval_run(output_dir: Path, status: str, error: str) -> EvalRunResult:
    return EvalRunResult(
        eval_results_file=output_dir / "outputs" / "eval_official_results.json",
        run_results_file=output_dir / "outputs" / "results.json",
        status=status,
        error=error,
    )


def run_spreadsheet_eval(
    data_path: Path,
    skills_root: Path,
    output_dir: Path,
    model: str,
    seed: int,
    workers: int,
    max_turns: int,
    generation_config: str | None,
    env: dict[str, str],
    log_file: Path,
) -> EvalRunResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_rows = load_dataset(str(data_path))
    expected_instances = len(dataset_rows)
    cmd = [
        sys.executable,
        "run_spreadsheetbench.py",
        "--data_path",
        str(data_path),
        "--model",
        model,
        "--agent",
        "cli_skill_preloaded",
        "--skills_dir",
        str(skills_root),
        "--log_dir",
        str(output_dir / "logs"),
        "--log_format",
        "markdown",
        "--working_dir",
        str(output_dir / "work"),
        "--output_dir",
        str(output_dir / "outputs"),
        "--max_turns",
        str(max_turns),
        "--workers",
        str(workers),
        "--seeds",
        str(seed),
        "--start_idx",
        "0",
    ]
    if generation_config:
        cmd.extend(["--generation_config", generation_config])
    try:
        run_command(cmd, ROOT_DIR, env, log_file)
    except RuntimeError as exc:
        text = str(exc)
        status = "infra_error" if any(
            pattern in text.lower() for pattern in INFRA_ERROR_PATTERNS
        ) else "failed"
        return failed_eval_run(output_dir, status, text)
    run_results_file = output_dir / "outputs" / "results.json"
    status, error = detect_run_status(run_results_file, expected_instances)

    eval_cmd = [
        sys.executable,
        "evaluate_with_official.py",
        "--data_path",
        str(data_path),
        "--output_dir",
        str(output_dir / "outputs"),
    ]
    try:
        run_command(eval_cmd, ROOT_DIR, env, log_file)
    except RuntimeError as exc:
        return failed_eval_run(output_dir, "failed", str(exc))
    return EvalRunResult(
        eval_results_file=output_dir / "outputs" / "eval_official_results.json",
        run_results_file=run_results_file,
        status=status,
        error=error,
    )


def load_eval_successes(eval_results_file: Path) -> dict[str, bool]:
    payload = json.loads(eval_results_file.read_text(encoding="utf-8"))
    return {
        str(result["id"]): bool(result.get("success") is True)
        for result in payload.get("results", [])
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def patch_aae_metadata(patch: Patch) -> dict:
    metadata = patch.raw_json.get("aae_assessment")
    if isinstance(metadata, dict):
        return metadata
    metadata = patch.raw_json.get("aae_merge")
    if isinstance(metadata, dict):
        return metadata
    return {}


def patch_aae_score(patch: Patch) -> float:
    metadata = patch_aae_metadata(patch)
    value = metadata.get("score")
    if value is None:
        value = metadata.get("score_max")
    if value is None:
        value = metadata.get("score_mean")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def patch_policy_text(patch: Patch | None) -> str:
    if patch is None:
        return ""
    parts = [patch.reasoning, *patch.changelog_entries]
    for edit in patch.edits:
        parts.extend(
            [
                edit.file,
                edit.op,
                edit.target_section or "",
                edit.target_text or "",
                edit.old_text or "",
                edit.content or "",
                edit.after_section or "",
            ]
        )
    return "\n".join(str(part) for part in parts if part).lower()


def patch_has_known_harmful_action_guidance(patch: Patch | None) -> bool:
    """Catch action-format guidance proven harmful in the AAE hold-out run."""
    text = patch_policy_text(patch)
    if not text:
        return False
    return any(
        all(token in text for token in pattern)
        for pattern in KNOWN_HARMFUL_ACTION_GUIDANCE_PATTERNS
    )


def patch_aae_sort_key(patch: Patch) -> tuple[float, int, int]:
    metadata = patch_aae_metadata(patch)
    patch_index = metadata.get("patch_index")
    if patch_index is None:
        patch_index = min(metadata.get("source_patch_indexes", []) or [0])
    try:
        patch_index_int = int(patch_index)
    except (TypeError, ValueError):
        patch_index_int = 0
    return (patch_aae_score(patch), patch.batch_index, patch_index_int)


def sort_patches_by_aae_score(patches: list[Patch]) -> list[Patch]:
    return sorted(patches, key=patch_aae_sort_key)


def group_patches_by_exact_score(patches: list[Patch]) -> list[tuple[float, list[Patch]]]:
    groups: list[tuple[float, list[Patch]]] = []
    for patch in sort_patches_by_aae_score(patches):
        score = patch_aae_score(patch)
        if not groups or groups[-1][0] != score:
            groups.append((score, [patch]))
        else:
            groups[-1][1].append(patch)
    return groups


def patch_fingerprint(patch: Patch) -> str:
    payload = {
        "reasoning": patch.reasoning,
        "edits": [
            {
                "file": edit.file,
                "op": edit.op,
                "target_section": edit.target_section,
                "target_text": edit.target_text,
                "content": edit.content,
                "old_text": edit.old_text,
                "after_section": edit.after_section,
            }
            for edit in patch.edits
        ],
        "changelog_entries": patch.changelog_entries,
        "batch_index": patch.batch_index,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class AAEOrderedCombinedEvolver(CombinedParallelSkillEvolver):
    """CCE combined evolver with AAE used only for tiered patch reduce order."""

    def __init__(self, *args, **kwargs):
        self.tier_merge_batch_size = kwargs.pop(
            "tier_merge_batch_size",
            DEFAULT_TIER_MERGE_BATCH_SIZE,
        )
        if self.tier_merge_batch_size < 2:
            raise ValueError("tier_merge_batch_size must be at least 2")
        super().__init__(*args, **kwargs)
        self._aae_ordered_patches: list[Patch] | None = None

    def run_from_scored_patches(self, patches: list[Patch]) -> dict:
        self._aae_ordered_patches = sort_patches_by_aae_score(patches)
        try:
            return super().run([], input_mode="records")
        finally:
            self._aae_ordered_patches = None

    def run_map_phase(
        self,
        skill_state: dict[str, str],
        records: list[dict],
    ) -> list[Patch]:
        if self._aae_ordered_patches is None:
            return super().run_map_phase(skill_state, records)

        patches = list(self._aae_ordered_patches)
        log.info(
            "AAE MAP phase: reusing %d scored CCE candidate patch(es), ordered low-to-high by AAE score.",
            len(patches),
        )
        return patches

    def run_reduce_phase(
        self,
        skill_state: dict[str, str],
        patches: list[Patch],
    ) -> Patch | None:
        """Merge score tiers from low to high using bounded CCE merge calls."""
        ordered = sort_patches_by_aae_score(patches)
        if not ordered:
            log.warning("REDUCE phase: no patches to merge")
            return None
        if len(ordered) == 1:
            log.info("REDUCE phase: only 1 patch, skipping merge")
            return ordered[0]

        score_tiers = group_patches_by_exact_score(ordered)
        level = 0
        accumulator: Patch | None = None
        log.info(
            "AAE REDUCE phase: score-tier chunked accumulator with unchanged CCE merge prompt; "
            "tier_merge_batch_size=%d; tiers=%s",
            self.tier_merge_batch_size,
            ", ".join(f"{score:.2f}({len(items)})" for score, items in score_tiers),
        )

        for tier_idx, (score, tier_patches) in enumerate(score_tiers, start=1):
            tier_patches = sort_patches_by_aae_score(tier_patches)
            if accumulator is None:
                stage_patches = tier_patches
                log.info(
                    "AAE REDUCE tier %d/%d score %.2f: reducing initial tier from %d patch(es)",
                    tier_idx,
                    len(score_tiers),
                    score,
                    len(tier_patches),
                )
            else:
                stage_patches = [accumulator, *tier_patches]
                log.info(
                    "AAE REDUCE tier %d/%d score %.2f: reducing accumulator plus %d tier patch(es) (%d total)",
                    tier_idx,
                    len(score_tiers),
                    score,
                    len(tier_patches),
                    len(stage_patches),
                )

            phase_name = f"tier_{tier_idx}_score_{score:.2f}_chunked"
            if len(stage_patches) == 1:
                accumulator = stage_patches[0]
                log.info(
                    "AAE REDUCE tier %d/%d score %.2f: only 1 input patch, carrying it as accumulator",
                    tier_idx,
                    len(score_tiers),
                    score,
                )
            else:
                log.info(
                    "AAE REDUCE tier %d/%d score %.2f: chunked CCE merge %d -> 1 "
                    "(batch_size=%d)",
                    tier_idx,
                    len(score_tiers),
                    score,
                    len(stage_patches),
                    self.tier_merge_batch_size,
                )
                accumulator, level = self._run_chunked_tier_merge(
                    skill_state,
                    stage_patches,
                    level,
                    phase_name,
                )
            if accumulator is None:
                log.warning("AAE REDUCE tier %d failed to produce an accumulator", tier_idx)
                return None
            log.info(
                "AAE REDUCE tier %d/%d score %.2f: reduced %d input patch(es) -> 1 accumulator",
                tier_idx,
                len(score_tiers),
                score,
                len(stage_patches),
            )

        return accumulator

    def _run_chunked_tier_merge(
        self,
        skill_state: dict[str, str],
        patches: list[Patch],
        level: int,
        phase_name: str,
    ) -> tuple[Patch | None, int]:
        """Reduce one AAE score tier with bounded merge input size."""
        current = list(patches)
        round_idx = 0
        safe_phase = re.sub(r"[^A-Za-z0-9_.-]+", "_", phase_name).strip("_")

        while len(current) > 1:
            round_idx += 1
            chunks = chunk_list(current, self.tier_merge_batch_size)
            next_round: list[Patch] = []
            log.info(
                "AAE REDUCE %s round %d: %d input patch(es) across %d chunk(s)",
                phase_name,
                round_idx,
                len(current),
                len(chunks),
            )
            for chunk_idx, chunk in enumerate(chunks, start=1):
                if len(chunk) == 1:
                    next_round.append(chunk[0])
                    log.info(
                        "AAE REDUCE %s round %d chunk %d/%d: carrying single patch",
                        phase_name,
                        round_idx,
                        chunk_idx,
                        len(chunks),
                    )
                    continue

                level += 1
                log.info(
                    "AAE REDUCE %s round %d chunk %d/%d: CCE merge call %d -> 1 "
                    "(global level %d)",
                    phase_name,
                    round_idx,
                    chunk_idx,
                    len(chunks),
                    len(chunk),
                    level,
                )
                merged = self._coalesce_patches(
                    self._run_single_merge(skill_state, chunk, level, chunk_idx)
                )
                if merged is None:
                    log.warning(
                        "AAE REDUCE %s round %d chunk %d failed to produce a patch",
                        phase_name,
                        round_idx,
                        chunk_idx,
                    )
                    return None, level
                next_round.append(merged)

                if self.output_dir:
                    level_dir = (
                        self.output_dir
                        / f"aae_{safe_phase}_round_{round_idx}_merge_level_{level}"
                    )
                    level_dir.mkdir(parents=True, exist_ok=True)
                    self._save_patch(merged, level_dir / f"merged_{chunk_idx:04d}.json")

            current = next_round

        return current[0] if current else None, level


def normalize_cached_assessment_payload(payload: dict) -> dict:
    """Backfill current fields and drop retired assessment fields from caches."""
    payload.setdefault("baseline_eval_results_file", None)
    payload.setdefault("candidate_eval_results_file", payload.get("eval_results_file"))
    payload.setdefault("baseline_original_success_rate", 0.0)
    payload.setdefault("candidate_aae_success_rate", 0.0)
    payload.setdefault("assessment_status", "ok")
    payload.setdefault("error", "")
    payload.setdefault("scoring_version", AAE_SCORING_VERSION)
    payload.setdefault("patch_application", {})
    payload.setdefault("assessment_config", {})
    allowed_assessment_keys = {item.name for item in fields(PatchAssessment)}
    for key in list(payload):
        if key not in allowed_assessment_keys:
            payload.pop(key, None)

    details = payload.get("details") or []
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue
            if "aae_record_source" not in detail:
                detail["aae_record_source"] = (
                    "success" if detail.get("baseline_original_success") else "failure"
                )
            detail["candidate_aae_success_rate"] = (
                1.0 if detail.get("candidate_original_success") else 0.0
            )
            for key in list(detail):
                if key not in AAE_DETAIL_KEYS:
                    detail.pop(key, None)
    return payload


def build_assessment_config(
    args: argparse.Namespace,
    patch: Patch,
) -> dict:
    return {
        "assessment_mode": "source_task_clone",
        "records_per_patch": args.records_per_patch,
        "assessment_seed": args.assessment_seed,
        "user_model": args.user_model or args.model,
        "eval_generation_config": args.eval_generation_config,
        "patch_fingerprint": patch_fingerprint(patch),
    }


def cached_assessment_matches_run(
    payload: dict,
    patch_index: int,
    patch: Patch,
    source_records: list[dict],
    args: argparse.Namespace,
) -> bool:
    if int(payload.get("patch_index", -1)) != patch_index:
        return False
    if int(payload.get("batch_index", -1)) != patch.batch_index:
        return False
    expected_sources = [str(record["instance_id"]) for record in source_records]
    if list(payload.get("source_instance_ids", [])) != expected_sources:
        return False

    expected_evaluated = (
        min(args.records_per_patch, len(source_records))
        if args.records_per_patch > 0
        else len(source_records)
    )
    expected_config = build_assessment_config(args, patch)
    cached_config = payload.get("assessment_config") or {}
    if cached_config:
        if cached_config == expected_config:
            return True
        legacy_expected = {
            "records_per_patch": args.records_per_patch,
            "assessment_seed": args.assessment_seed,
            "user_model": args.user_model or args.model,
            "eval_generation_config": args.eval_generation_config,
            "patch_fingerprint": patch_fingerprint(patch),
        }
        return (
            all(cached_config.get(key) == value for key, value in legacy_expected.items())
            and int(payload.get("evaluated_instances", -1)) == expected_evaluated
        )

    return int(payload.get("evaluated_instances", -1)) == expected_evaluated


def before_patch_state(record: dict) -> dict:
    """Return the CCE-known before-patch state used for AAE transition scoring."""
    record_source = str(record.get("record_source", "error") or "error")
    cce_mode = str(record.get("cce_mode", "") or "")
    source_file = str(record.get("source_file", "") or "")
    is_contrastive = (
        cce_mode == "contrastive"
        or source_file.startswith("contrastive_")
        or (bool(record.get("success_seed")) and bool(record.get("failure_seed")))
    )
    if is_contrastive:
        return {
            "success_for_transition": True,
            "source": "cce_contrastive_success_side",
            "status": "mixed_success_failure_pair",
            "scoring_basis": "success_side_of_success_failure_pair",
        }
    if record_source == "success":
        return {
            "success_for_transition": True,
            "source": "cce_success_record",
            "status": "success",
            "scoring_basis": "success_record",
        }
    if record_source == "error":
        return {
            "success_for_transition": False,
            "source": "cce_error_record",
            "status": "failure",
            "scoring_basis": "failure_record",
        }
    return {
        "success_for_transition": False,
        "source": "unknown_record_source",
        "status": "unknown_treated_as_failure",
        "scoring_basis": "unknown_treated_as_failure",
    }


def score_record(
    record: dict,
    candidate_successes: dict[str, bool],
) -> dict:
    """Score one source task using CCE before-patch state and AAE after-patch state."""
    source_id = safe_id(str(record["instance_id"]))
    source_clone_id = f"{source_id}{AAE_SOURCE_CLONE_SUFFIX}"
    record_source = record.get("record_source", "error")
    before_state = before_patch_state(record)
    baseline_original_success = bool(before_state["success_for_transition"])
    baseline_original_source = str(before_state["source"])
    candidate_original_success = candidate_successes.get(source_clone_id, False)
    candidate_aae_success = candidate_original_success
    candidate_aae_rate = 1.0 if candidate_original_success else 0.0

    # Four-tier assessment score, matching Eq. (2) of the paper:
    # F->S = 3, S->S = 2, F->F = 1, S->F = 0. Only a_i >= theta (2.0)
    # is merged, so the exact F->F value does not change selection but must
    # stay consistent with the reported scoring matrix.
    if not baseline_original_success and candidate_aae_success:
        score, label = 3.0, "failure_to_success"
    elif baseline_original_success and candidate_aae_success:
        score, label = 2.0, "success_to_success"
    elif not baseline_original_success and not candidate_aae_success:
        score, label = 1.0, "failure_to_failure"
    else:
        score, label = 0.0, "success_to_failure"

    return {
        "source_id": str(record["instance_id"]),
        "record_source": record_source,
        "aae_record_source": "success" if baseline_original_success else "failure",
        "before_patch_success": baseline_original_success,
        "before_patch_status": before_state["status"],
        "before_patch_scoring_basis": before_state["scoring_basis"],
        "cce_mode": record.get("cce_mode", ""),
        "success_seed": record.get("success_seed"),
        "failure_seed": record.get("failure_seed"),
        "after_patch_success": candidate_aae_success,
        "baseline_original_success": baseline_original_success,
        "baseline_original_source": baseline_original_source,
        "candidate_original_success": candidate_original_success,
        "candidate_aae_success": candidate_aae_success,
        "candidate_aae_success_rate": candidate_aae_rate,
        "score": score,
        "label": label,
        "scoring_version": AAE_SCORING_VERSION,
    }


def combine_record_scores(details: list[dict]) -> tuple[float, str]:
    if not details:
        return 0.0, "not_evaluated"
    score = mean([float(item["score"]) for item in details])
    labels = [str(item["label"]) for item in details]
    if len(set(labels)) == 1:
        return score, labels[0]
    return score, "mixed_transition"


def assess_patch(
    args: argparse.Namespace,
    patch: Patch,
    patch_index: int,
    source_records: list[dict],
    start_skill_dir: Path,
    skill_name: str,
    env: dict[str, str],
) -> PatchAssessment:
    assessment_dir = args.output_dir / "assessments" / f"patch_{patch_index:04d}"
    source_assessment_dir = (
        args.assessment_source_dir / f"patch_{patch_index:04d}"
        if args.assessment_source_dir is not None
        else assessment_dir
    )
    result_file = source_assessment_dir / "aae_assessment.json"
    reuse_error: str | None = None
    if args.reuse_assessment and result_file.is_file():
        payload = json.loads(result_file.read_text(encoding="utf-8"))
        if payload.get("scoring_version") != AAE_SCORING_VERSION:
            reuse_error = (
                "scoring version changed from "
                f"{payload.get('scoring_version', 'unknown')} to {AAE_SCORING_VERSION}"
            )
            log.info(
                "Ignoring cached AAE assessment for patch %d because scoring version "
                "changed from %s to %s",
                patch_index,
                payload.get("scoring_version", "unknown"),
                AAE_SCORING_VERSION,
            )
        elif not cached_assessment_matches_run(
            payload,
            patch_index,
            patch,
            source_records,
            args,
        ):
            reuse_error = "patch/source/config changed"
            log.info(
                "Ignoring cached AAE assessment for patch %d because patch/source/config changed",
                patch_index,
            )
        else:
            payload = normalize_cached_assessment_payload(payload)
            payload["assessment_config"] = build_assessment_config(args, patch)
            if source_assessment_dir != assessment_dir:
                assessment_dir.mkdir(parents=True, exist_ok=True)
                (assessment_dir / "aae_assessment.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            return PatchAssessment(**payload)
    elif args.reuse_assessment:
        reuse_error = f"cached assessment file is missing: {result_file}"

    if args.require_reused_assessment:
        raise RuntimeError(
            f"Required cached AAE assessment for patch {patch_index} could not be reused: "
            f"{reuse_error or 'unknown reason'}"
        )

    if assessment_dir.exists():
        shutil.rmtree(assessment_dir)

    patch_application: dict = {}

    try:
        candidate_root = prepare_candidate_skills_root(
            start_skill_dir,
            assessment_dir,
            skill_name,
            patch,
            patch_index,
        )
        patch_application = json.loads(
            (assessment_dir / "candidate_patch_application.json").read_text(
                encoding="utf-8"
            )
        )
        candidate_data_dir, _ = build_source_task_dataset(
            args.data_path,
            source_records,
            assessment_dir / "candidate_source_data",
            args.records_per_patch,
        )
    except Exception as exc:
        log.exception("AAE patch %d preparation failed", patch_index)
        assessment = PatchAssessment(
            patch_index=patch_index,
            batch_index=patch.batch_index,
            source_instance_ids=[str(record["instance_id"]) for record in source_records],
            score=0.0,
            label="failed",
            original_success_rate=0.0,
            evaluated_instances=0,
            details=[],
            eval_results_file=None,
            assessment_status="failed",
            error=f"patch preparation failed: {type(exc).__name__}: {exc}",
            patch_application=patch_application,
            assessment_config=build_assessment_config(args, patch),
        )
        assessment_dir.mkdir(parents=True, exist_ok=True)
        result_file.write_text(
            json.dumps(assessment.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return assessment

    candidate_dataset_rows = json.loads(
        (candidate_data_dir / "dataset.json").read_text(encoding="utf-8")
    )
    if not candidate_dataset_rows:
        assessment = PatchAssessment(
            patch_index=patch_index,
            batch_index=patch.batch_index,
            source_instance_ids=[str(record["instance_id"]) for record in source_records],
            score=0.0,
            label="not_evaluated",
            original_success_rate=0.0,
            evaluated_instances=0,
            details=[],
            eval_results_file=None,
            assessment_status="not_evaluated",
            assessment_config=build_assessment_config(args, patch),
        )
        result_file.write_text(
            json.dumps(assessment.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return assessment

    candidate_run = run_spreadsheet_eval(
        data_path=candidate_data_dir,
        skills_root=candidate_root,
        output_dir=assessment_dir / "candidate_run",
        model=args.user_model or args.model,
        seed=args.assessment_seed,
        workers=args.assessment_workers or args.max_workers,
        max_turns=args.max_turns,
        generation_config=args.eval_generation_config,
        env=env,
        log_file=assessment_dir / "aae_candidate_eval.log",
    )
    if candidate_run.status != "ok":
        assessment = PatchAssessment(
            patch_index=patch_index,
            batch_index=patch.batch_index,
            source_instance_ids=[str(record["instance_id"]) for record in source_records],
            score=0.0,
            label=candidate_run.status,
            original_success_rate=0.0,
            evaluated_instances=len(candidate_dataset_rows),
            details=[],
            eval_results_file=str(candidate_run.eval_results_file),
            candidate_eval_results_file=str(candidate_run.eval_results_file),
            assessment_status=candidate_run.status,
            error=candidate_run.error,
            patch_application=patch_application,
            assessment_config=build_assessment_config(args, patch),
        )
        result_file.write_text(
            json.dumps(assessment.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return assessment

    candidate_successes = load_eval_successes(candidate_run.eval_results_file)
    details = [
        score_record(
            record,
            candidate_successes,
        )
        for record in source_records
    ]
    score, label = combine_record_scores(details)
    baseline_original_rate = mean(
        [1.0 if item["baseline_original_success"] else 0.0 for item in details]
    )
    candidate_original_rate = mean(
        [1.0 if item["candidate_original_success"] else 0.0 for item in details]
    )
    candidate_aae_rate = mean(
        [1.0 if item["candidate_aae_success"] else 0.0 for item in details]
    )

    assessment = PatchAssessment(
        patch_index=patch_index,
        batch_index=patch.batch_index,
        source_instance_ids=[str(record["instance_id"]) for record in source_records],
        score=score,
        label=label,
        original_success_rate=candidate_original_rate,
        evaluated_instances=len(candidate_dataset_rows),
        details=details,
        eval_results_file=str(candidate_run.eval_results_file),
        candidate_eval_results_file=str(candidate_run.eval_results_file),
        baseline_original_success_rate=baseline_original_rate,
        candidate_aae_success_rate=candidate_aae_rate,
        assessment_status="ok",
        patch_application=patch_application,
        assessment_config=build_assessment_config(args, patch),
    )
    result_file.write_text(
        json.dumps(assessment.__dict__, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return assessment


def failed_patch_assessment(
    patch: Patch,
    patch_index: int,
    source_records: list[dict],
    exc: BaseException,
) -> PatchAssessment:
    return PatchAssessment(
        patch_index=patch_index,
        batch_index=patch.batch_index,
        source_instance_ids=[str(record["instance_id"]) for record in source_records],
        score=0.0,
        label="failed",
        original_success_rate=0.0,
        evaluated_instances=0,
        details=[],
        eval_results_file=None,
        assessment_status="failed",
        error=f"unexpected assessment error: {type(exc).__name__}: {exc}",
        assessment_config={"unexpected_error": True},
    )


def source_records_for_patch(
    patch: Patch,
    batches: list[list[dict]],
    records: list[dict],
    records_per_patch: int,
) -> list[dict]:
    if 0 < patch.batch_index <= len(batches):
        return batches[patch.batch_index - 1]
    return records[:records_per_patch]


def assess_patches(
    args: argparse.Namespace,
    patches: list[Patch],
    batches: list[list[dict]],
    records: list[dict],
    skill_name: str,
    env: dict[str, str],
) -> list[PatchAssessment]:
    patch_workers = max(1, args.patch_workers)
    if patch_workers == 1:
        assessments = []
        for patch_index, patch in enumerate(patches, start=1):
            source_records = source_records_for_patch(
                patch,
                batches,
                records,
                args.records_per_patch,
            )
            log.info(
                "AAE assessing patch %d/%d from batch %s on source task(s): %s",
                patch_index,
                len(patches),
                patch.batch_index,
                ", ".join(str(record["instance_id"]) for record in source_records),
            )
            try:
                assessment = assess_patch(
                    args,
                    patch,
                    patch_index,
                    source_records,
                    args.start_skill_dir,
                    skill_name,
                    env,
                )
            except Exception as exc:
                if args.require_reused_assessment:
                    raise
                log.exception("AAE patch %d assessment failed", patch_index)
                assessment = failed_patch_assessment(
                    patch,
                    patch_index,
                    source_records,
                    exc,
                )
            assessments.append(assessment)
            log.info(
                "AAE patch %d score %.2f (%s), after=%.2f source=%.2f",
                patch_index,
                assessment.score,
                assessment.label,
                assessment.candidate_aae_success_rate,
                assessment.original_success_rate,
            )
        return assessments

    log.info(
        "AAE patch-level parallel assessment enabled: patch_workers=%d, "
        "assessment_workers_per_patch=%d",
        patch_workers,
        args.assessment_workers or args.max_workers,
    )
    assessments: list[PatchAssessment | None] = [None] * len(patches)

    def run_one(patch_index: int, patch: Patch) -> PatchAssessment:
        source_records = source_records_for_patch(
            patch,
            batches,
            records,
            args.records_per_patch,
        )
        log.info(
            "AAE assessing patch %d/%d from batch %s on source task(s): %s",
            patch_index,
            len(patches),
            patch.batch_index,
            ", ".join(str(record["instance_id"]) for record in source_records),
        )
        return assess_patch(
            args,
            patch,
            patch_index,
            source_records,
            args.start_skill_dir,
            skill_name,
            env,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=patch_workers) as executor:
        future_to_index = {
            executor.submit(run_one, patch_index, patch): patch_index
            for patch_index, patch in enumerate(patches, start=1)
        }
        for future in concurrent.futures.as_completed(future_to_index):
            patch_index = future_to_index[future]
            try:
                assessment = future.result()
            except Exception as exc:
                if args.require_reused_assessment:
                    raise RuntimeError(
                        f"AAE cached assessment reuse failed for patch {patch_index}"
                    ) from exc
                log.exception("AAE patch %d assessment failed", patch_index)
                patch = patches[patch_index - 1]
                source_records = source_records_for_patch(
                    patch,
                    batches,
                    records,
                    args.records_per_patch,
                )
                assessment = failed_patch_assessment(
                    patch,
                    patch_index,
                    source_records,
                    exc,
                )
            assessments[patch_index - 1] = assessment
            log.info(
                "AAE patch %d score %.2f (%s), after=%.2f source=%.2f",
                patch_index,
                assessment.score,
                assessment.label,
                assessment.candidate_aae_success_rate,
                assessment.original_success_rate,
            )

    return [assessment for assessment in assessments if assessment is not None]


def annotate_patch(patch: Patch, assessment: PatchAssessment) -> Patch:
    """Attach AAE metadata without changing the patch text seen by CCE REDUCE."""
    return Patch(
        reasoning=patch.reasoning,
        edits=patch.edits,
        changelog_entries=patch.changelog_entries,
        batch_index=patch.batch_index,
        raw_json={**patch.raw_json, "aae_assessment": assessment.__dict__},
    )


def neutral_assessments(patches: list[Patch], batches: list[list[dict]]) -> list[PatchAssessment]:
    assessments: list[PatchAssessment] = []
    for idx, patch in enumerate(patches, start=1):
        source_records = batches[patch.batch_index - 1] if 0 < patch.batch_index <= len(batches) else []
        assessments.append(
            PatchAssessment(
                patch_index=idx,
                batch_index=patch.batch_index,
                source_instance_ids=[str(record["instance_id"]) for record in source_records],
                score=1.0,
                label="assessment_skipped",
                original_success_rate=0.0,
                evaluated_instances=0,
                details=[],
                eval_results_file=None,
                assessment_config={
                    "assessment_mode": "source_task_clone",
                    "records_per_patch": len(source_records),
                    "assessment_skipped": True,
                    "patch_fingerprint": patch_fingerprint(patch),
                },
            )
        )
    return assessments


def select_patches(
    patches: list[Patch],
    assessments: list[PatchAssessment],
    min_merge_score: float,
) -> list[Patch]:
    assessment_by_index = {item.patch_index: item for item in assessments}
    selected: list[Patch] = []
    skipped_low_score = 0
    for idx, patch in enumerate(patches, start=1):
        assessment = assessment_by_index.get(idx)
        if assessment is None:
            continue
        if assessment.assessment_status != "ok":
            log.warning(
                "Skipping patch %d because AAE assessment status is %s: %s",
                idx,
                assessment.assessment_status,
                assessment.error,
            )
            continue
        if assessment.score < min_merge_score:
            skipped_low_score += 1
            log.info(
                "Skipping patch %d because AAE score %.2f is below min_merge_score %.2f (%s)",
                idx,
                assessment.score,
                min_merge_score,
                assessment.label,
            )
            continue
        if patch_has_known_harmful_action_guidance(patch):
            log.warning(
                "Skipping patch %d because it contains known harmful action-format guidance.",
                idx,
            )
            continue
        annotated = annotate_patch(patch, assessment)
        selected.append(annotated)
    if not selected and assessments:
        log.warning(
            "No patches selected for AAE merge. Successful assessments=%d, min_merge_score=%.2f.",
            sum(1 for item in assessments if item.assessment_status == "ok"),
            min_merge_score,
        )
    if skipped_low_score:
        log.info(
            "AAE selection filtered out %d low-score patch(es) below %.2f.",
            skipped_low_score,
            min_merge_score,
        )
    selected = sort_patches_by_aae_score(selected)
    if selected:
        log.info(
            "AAE patch order before CCE REDUCE: low score to high score; range %.2f..%.2f",
            patch_aae_score(selected[0]),
            patch_aae_score(selected[-1]),
        )
    return selected


def save_assessment_summary(
    output_dir: Path,
    patches: list[Patch],
    assessments: list[PatchAssessment],
    selected_patches: list[Patch],
    min_merge_score: float,
    tier_merge_batch_size: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_rank_by_patch_index = {
        int(patch.raw_json.get("aae_assessment", {}).get("patch_index", 0)): rank
        for rank, patch in enumerate(selected_patches, start=1)
    }
    patch_by_index = {idx: patch for idx, patch in enumerate(patches, start=1)}
    selection_reason_by_patch_index = {}
    for item in assessments:
        if item.assessment_status != "ok":
            reason = f"assessment_status:{item.assessment_status}"
        elif item.score < min_merge_score:
            reason = "score_below_min_merge_score"
        elif patch_has_known_harmful_action_guidance(patch_by_index.get(item.patch_index)):
            reason = "known_harmful_action_guidance"
        else:
            reason = ""
        selection_reason_by_patch_index[item.patch_index] = reason

    score_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    selected_score_counts: dict[str, int] = {}
    selected_label_counts: dict[str, int] = {}
    for item in assessments:
        score_key = f"{item.score:.4f}"
        score_counts[score_key] = score_counts.get(score_key, 0) + 1
        label_counts[item.label] = label_counts.get(item.label, 0) + 1
        if item.patch_index in selection_rank_by_patch_index:
            selected_score_counts[score_key] = selected_score_counts.get(score_key, 0) + 1
            selected_label_counts[item.label] = selected_label_counts.get(item.label, 0) + 1

    payload = {
        "scoring_version": AAE_SCORING_VERSION,
        "merge_order": "ascending_score_low_first",
        "merge_policy_version": AAE_MERGE_POLICY_VERSION,
        "reducer": AAE_REDUCER_NAME,
        "tier_merge_batch_size": tier_merge_batch_size,
        "selection_policy": AAE_SELECTION_POLICY,
        "selection_guards": ["known_harmful_action_guidance"],
        "min_merge_score": min_merge_score,
        "merge_policy": (
            "Only successfully assessed patches with score >= min_merge_score are "
            "eligible for final merge. Eligible patches are grouped by exact AAE "
            "score from low to high. The lowest eligible score tier is reduced into "
            "an accumulator; for each higher eligible score tier, that accumulator "
            "is prepended to raw patches in the tier. Each stage is reduced through "
            "bounded CCE merge chunks, preserving low-to-high tier order while "
            "avoiding oversized single prompts. Each merge call uses CCE's unchanged "
            "combined merge prompt and parser; AAE only controls eligibility, tier "
            "ordering, and chunk size."
        ),
        "assessments": [
            {
                **item.__dict__,
                "selected_for_merge": item.patch_index in selection_rank_by_patch_index,
                "selection_rank": selection_rank_by_patch_index.get(item.patch_index),
                "selection_rejection_reason": selection_reason_by_patch_index.get(
                    item.patch_index,
                    "",
                ),
            }
            for item in assessments
        ],
        "selected_patch_count": len(selected_patches),
        "selected_patch_indexes": [
            int(patch.raw_json.get("aae_assessment", {}).get("patch_index", 0))
            for patch in selected_patches
        ],
        "selected_scores": [
            float(patch.raw_json.get("aae_assessment", {}).get("score", 0.0))
            for patch in selected_patches
        ],
        "selected_batches": [patch.batch_index for patch in selected_patches],
        "status_counts": {},
        "score_counts": score_counts,
        "label_counts": label_counts,
        "selected_score_counts": selected_score_counts,
        "selected_label_counts": selected_label_counts,
        "rejected_low_score_count": sum(
            1
            for item in assessments
            if item.assessment_status == "ok" and item.score < min_merge_score
        ),
        "rejected_known_harmful_action_guidance_count": sum(
            1
            for item in assessments
            if item.assessment_status == "ok"
            and item.score >= min_merge_score
            and patch_has_known_harmful_action_guidance(patch_by_index.get(item.patch_index))
        ),
    }
    for item in assessments:
        payload["status_counts"][item.assessment_status] = (
            payload["status_counts"].get(item.assessment_status, 0) + 1
        )
    (output_dir / "aae_assessment_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "aae_assessment_summary.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "patch_index",
                "batch_index",
                "status",
                "score",
                "label",
                "baseline_original_success_rate",
                "candidate_aae_success_rate",
                "candidate_original_success_rate",
                "evaluated_instances",
                "source_instance_ids",
                "source_modes",
                "before_patch_scoring_basis",
                "patch_application_mode",
                "applied_edits",
                "skipped_edits",
                "selected_for_merge",
                "selection_rank",
                "selection_rejection_reason",
                "scoring_version",
                "error",
            ]
        )
        for item in assessments:
            writer.writerow(
                [
                    item.patch_index,
                    item.batch_index,
                    item.assessment_status,
                    f"{item.score:.4f}",
                    item.label,
                    f"{item.baseline_original_success_rate:.4f}",
                    f"{item.candidate_aae_success_rate:.4f}",
                    f"{item.original_success_rate:.4f}",
                    item.evaluated_instances,
                    "|".join(item.source_instance_ids),
                    "|".join(
                        sorted(
                            {
                                str(detail.get("cce_mode") or detail.get("record_source") or "")
                                for detail in item.details
                            }
                        )
                    ),
                    "|".join(
                        sorted(
                            {
                                str(detail.get("before_patch_scoring_basis") or "")
                                for detail in item.details
                            }
                        )
                    ),
                    item.patch_application.get("mode", ""),
                    item.patch_application.get("applied_edits", ""),
                    item.patch_application.get("skipped_edits", ""),
                    "yes" if item.patch_index in selection_rank_by_patch_index else "no",
                    selection_rank_by_patch_index.get(item.patch_index, ""),
                    selection_reason_by_patch_index.get(item.patch_index, ""),
                    item.scoring_version,
                    item.error,
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SkillCAT AAE sidecar over CCE candidate patches",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--error-json", required=True, type=Path)
    parser.add_argument("--success-json", required=True, type=Path)
    parser.add_argument("--start-skill-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--candidate-patches-dir", type=Path, default=None)
    parser.add_argument("--model", required=True)
    parser.add_argument("--user-model", default=None)
    parser.add_argument("--llm-client", choices=["openai", "api_chat"], default="openai")
    parser.add_argument("--api-chat-config", default="config/llm_api.json")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--generation-config", default=None)
    parser.add_argument("--eval-generation-config", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--assessment-seed", type=int, default=41)
    parser.add_argument("--map-batch-size", type=int, default=1)
    parser.add_argument("--merge-batch-size", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--tier-merge-batch-size",
        type=int,
        default=DEFAULT_TIER_MERGE_BATCH_SIZE,
        help=(
            "Maximum number of patches sent to one CCE merge call inside an AAE "
            "score tier. Smaller values reduce prompt size at the cost of more "
            "merge calls."
        ),
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--assessment-workers", type=int, default=None)
    parser.add_argument(
        "--patch-workers",
        type=int,
        default=1,
        help=(
            "Number of candidate patches to assess concurrently. Each patch "
            "still runs run_spreadsheetbench.py with --assessment-workers."
        ),
    )
    parser.add_argument("--max-merge-levels", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--max-skill-lines", type=int, default=500)
    parser.add_argument("--max-verification-rounds", type=int, default=3)
    parser.add_argument("--candidate-limit", type=int, default=None)
    parser.add_argument("--records-per-patch", type=int, default=1)
    parser.add_argument(
        "--min-merge-score",
        type=float,
        default=None,
        help=(
            "Minimum AAE score required for a successfully assessed patch to enter "
            "final merge. Defaults to 2.0 for normal AAE assessment, excluding "
            "success_to_failure and failure_to_failure patches; defaults to 0.0 "
            "when --skip-assessment is used."
        ),
    )
    parser.add_argument("--reuse-assessment", action="store_true")
    parser.add_argument(
        "--assessment-source-dir",
        type=Path,
        default=None,
        help=(
            "Read cached per-patch AAE assessments from this assessments/ directory "
            "instead of the current output directory. Requires --reuse-assessment."
        ),
    )
    parser.add_argument(
        "--require-reused-assessment",
        action="store_true",
        help=(
            "Fail instead of recomputing an AAE assessment when a reused assessment "
            "is missing or no longer matches the current run."
        ),
    )
    parser.add_argument("--skip-assessment", action="store_true")
    parser.add_argument("--skip-evolution", action="store_true")
    parser.add_argument("--skip-translation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.data_path = args.data_path.resolve()
    args.start_skill_dir = args.start_skill_dir.resolve()
    if args.cache_path is None:
        args.cache_path = args.output_dir / "llm_cache" / "openai_client_cache.diskcache"
    else:
        args.cache_path = args.cache_path.resolve()
    if args.assessment_source_dir is not None:
        args.assessment_source_dir = args.assessment_source_dir.resolve()
        if not args.reuse_assessment:
            raise ValueError("--assessment-source-dir requires --reuse-assessment")
        if not args.assessment_source_dir.is_dir():
            raise FileNotFoundError(
                f"Assessment source directory not found: {args.assessment_source_dir}"
            )
    if args.require_reused_assessment and not args.reuse_assessment:
        raise ValueError("--require-reused-assessment requires --reuse-assessment")
    if args.min_merge_score is None:
        args.min_merge_score = 0.0 if args.skip_assessment else DEFAULT_MIN_MERGE_SCORE
    if args.min_merge_score < 0.0:
        raise ValueError("--min-merge-score must be non-negative")
    if args.tier_merge_batch_size < 2:
        raise ValueError("--tier-merge-batch-size must be at least 2")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    skill_name = require_allowed_skill_name(args.start_skill_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    intermediates_dir = args.output_dir / "intermediates"
    evolved_skill_dir = args.output_dir / "evolved" / skill_name
    if not (args.reuse_assessment and args.skip_evolution):
        copy_skill_dir(args.start_skill_dir, evolved_skill_dir, overwrite=True)
        prepare_isolated_skills_root(
            evolved_skill_dir,
            args.output_dir / "eval_skills",
            skill_name,
            overwrite=True,
        )

    env = os.environ.copy()
    if args.api_key:
        env["OPENAI_API_KEY"] = args.api_key
    if args.base_url:
        env["OPENAI_BASE_URL"] = args.base_url

    records = load_cce_records(args.error_json, args.success_json)
    batches = chunk_list(records, args.map_batch_size)
    log.info("Loaded %d CCE records in %d MAP batch(es)", len(records), len(batches))

    client = build_client(args)
    evolver = AAEOrderedCombinedEvolver(
        client=client,
        skill_dir=evolved_skill_dir,
        batch_size=args.map_batch_size,
        max_workers=args.max_workers,
        verbose=args.verbose,
        dry_run=args.dry_run,
        output_dir=intermediates_dir,
        parse_failure_dir=args.output_dir / "parse_failures",
        max_skill_lines=args.max_skill_lines,
        max_verification_rounds=args.max_verification_rounds,
        skip_translation=args.skip_translation,
        patch_pipeline="json",
        tier_merge_batch_size=args.tier_merge_batch_size,
    )

    if not args.dry_run and not QUICK_VALIDATE_SCRIPT.exists():
        raise FileNotFoundError(f"Skill format checker not found: {QUICK_VALIDATE_SCRIPT}")

    original_state = evolver.read_skill_state()
    log.info("AAE phase 1: loading or generating CCE candidate MAP patches")
    if args.candidate_patches_dir is not None:
        patches = load_candidate_patches(args.candidate_patches_dir)
        log.info("Loaded %d candidate MAP patches from %s", len(patches), args.candidate_patches_dir)
    else:
        patches = evolver.run_map_phase(original_state, records)
        map_dir = intermediates_dir / "map_patches"
        map_dir.mkdir(parents=True, exist_ok=True)
        for idx, patch in enumerate(patches, start=1):
            evolver._save_patch(patch, map_dir / f"patch_{idx:04d}.json")
        log.info("Generated %d candidate MAP patches", len(patches))

    if args.candidate_limit is not None:
        patches = patches[: args.candidate_limit]
        log.info("Candidate limit applied: %d patches", len(patches))
    if not patches:
        raise RuntimeError("No candidate patches available for AAE.")

    log.info("AAE phase 2: scoring candidate patches")
    if args.skip_assessment:
        assessments = neutral_assessments(patches, batches)
    else:
        assessments = assess_patches(
            args=args,
            patches=patches,
            batches=batches,
            records=records,
            skill_name=skill_name,
            env=env,
        )

    log.info("AAE phase 3: sorting successfully assessed patches by AAE score")
    selected_patches = select_patches(
        patches,
        assessments,
        args.min_merge_score,
    )
    save_assessment_summary(
        args.output_dir,
        patches,
        assessments,
        selected_patches,
        args.min_merge_score,
        args.tier_merge_batch_size,
    )
    log.info("Selected %d/%d AAE-weighted patches for final merge", len(selected_patches), len(patches))

    if args.skip_evolution:
        log.info("Skipping final AAE evolution (--skip-evolution).")
        return
    if not selected_patches:
        log.warning("Skipping final AAE evolution because no patches passed assessment.")
        summary = {
            "selected_patch_count": 0,
            "edits_applied": 0,
            "reasoning": "No patches passed AAE assessment",
            "evolved_skill_dir": str(evolved_skill_dir),
            "eval_skills_root": str(args.output_dir / "eval_skills"),
        }
        (args.output_dir / "aae_evolution_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    log.info(
        "AAE phase 4: running AAE score-tier chunked reduce, then standard CCE translation/apply/verification"
    )
    backup_dir = args.output_dir / f"{skill_name}_pre_aae_backup"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    shutil.copytree(evolved_skill_dir, backup_dir)

    result = evolver.run_from_scored_patches(selected_patches)
    if not args.dry_run:
        prepare_isolated_skills_root(
            evolved_skill_dir,
            args.output_dir / "eval_skills",
            skill_name,
            overwrite=True,
        )
    final_diffs = _compute_dir_diff(backup_dir, evolved_skill_dir)
    (args.output_dir / "change.log").write_text("\n".join(final_diffs), encoding="utf-8")
    summary = {
        "selected_patch_count": len(selected_patches),
        "edits_applied": len(result.get("edits", [])),
        "reasoning": result.get("reasoning", ""),
        "evolved_skill_dir": str(evolved_skill_dir),
        "eval_skills_root": str(args.output_dir / "eval_skills"),
    }
    (args.output_dir / "aae_evolution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
