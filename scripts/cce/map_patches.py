#!/usr/bin/env python3
"""CCE-aware MAP-only candidate patch generation.

This module reuses the Trace2Skill combined-skill evolver to generate
trajectory-local patches while preserving CCE metadata during normalization:
- contrastive records provide paired causal evidence for high-confidence gaps;
- fallback_error and fallback_success remain single-trajectory evidence.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from skill_evolver.parallel_success_evolving_agent import (  # noqa: E402
    CombinedParallelSkillEvolver,
    normalize_mixed_patterns,
)
from skill_evolver.prompt_loader import load_prompt_template  # noqa: E402
from skill_evolver.run_parallel_combined_skill_evolution import (  # noqa: E402
    _resolve_combined_input_path,
    detect_combined_input_mode,
)
from skill_evolver.run_parallel_skill_evolution import _build_generation_config  # noqa: E402
from skill_evolver.success_evolving_agent import build_combined_user_message  # noqa: E402
from src.react_agent.models import ApiChatClient, OpenAIClient  # noqa: E402

log = logging.getLogger(__name__)

CCE_METADATA_KEYS = (
    "record_source",
    "cce_mode",
    "evidence_type",
    "prompt_version",
    "selection_reason",
    "success_seed",
    "failure_seed",
    "causal_watershed",
    "contrastive_evidence",
    "contrastive_value",
)

SKILLCAT_CCE_SYSTEM_SEMANTICS = """## SkillCAT CCE Evidence Semantics

The MAP phase must still follow Trace2Skill's design: propose compact,
trajectory-local skill patches in parallel, then let later stages consolidate
conflicts. SkillCAT only changes the evidence semantics:

- `contrastive` records are SkillCAT CCE evidence from the same task under
  successful and failed seeds. Treat them as higher-confidence causal evidence;
  proposed edits should encode the decisive success-vs-failure divergence.
- `fallback_error` records are Trace2Skill single failed-trajectory evidence
  for all-failure tasks. Use them exactly like standard Trace2Skill error
  records, conservatively and without claiming causal contrast.
- `fallback_success` records are Trace2Skill single successful-trajectory
  evidence for all-success tasks. Use them exactly like standard Trace2Skill
  success records to reinforce proven behavior.

Do not describe fallback records as contrastive or causal. Prefer minimal edits
that trace directly to the supplied record type."""


def normalize_mixed_records_preserve_metadata(
    error_records: list[dict],
    success_records: list[dict],
) -> list[dict]:
    """Preserve CCE metadata while retaining the combined-record schema."""
    mixed: list[dict] = []
    for source, records in (("error", error_records), ("success", success_records)):
        for record in records:
            normalized = {
                "record_source": record.get("record_source") or source,
                "instance_id": str(record.get("instance_id", "")),
                "source_file": record.get("source_file", ""),
                "items": record.get("items", []) if isinstance(record.get("items", []), list) else [],
            }
            for key in CCE_METADATA_KEYS:
                value = record.get(key)
                if value not in (None, "", []):
                    normalized[key] = value

            if "cce_mode" not in normalized:
                normalized["cce_mode"] = (
                    "trace2skill_success"
                    if normalized["record_source"] == "success"
                    else "trace2skill_error"
                )
            normalized.setdefault("evidence_type", "trace2skill_single_trajectory")
            mixed.append(normalized)
    return mixed


def _format_item(item: dict) -> list[str]:
    item_type = item.get("type", "unknown")
    if item_type == "failure_cause":
        type_label = "Failure Cause"
    elif item_type == "failure_memory":
        type_label = "Failure Memory"
    elif item_type == "success_memory":
        type_label = "Success Memory"
    else:
        type_label = item_type.replace("_", " ").title()

    lines = [f"**{type_label}: {item.get('title', 'Untitled')}**"]
    description = item.get("description", "")
    if description:
        lines.append(f"*{description}*")
    content = item.get("content", "")
    if content:
        lines.append(content)
    relation = item.get("relation_to_skill", "")
    if relation:
        lines.append(f"*Relation To Skill (suggestion)*: {relation}")
    reflection = item.get("skill_reflection", "")
    if reflection:
        lines.append(f"*Skill Reflection (suggestion)*: {reflection}")
    lines.append("")
    return lines


def _append_size_status(
    parts: list[str],
    skill_state: dict[str, str],
    max_skill_lines: int,
    max_references: int,
) -> None:
    skill_md_content = skill_state.get("SKILL.md", "")
    skill_lines = skill_md_content.count("\n") + 1
    ref_count = sum(1 for path in skill_state if path.startswith("references/"))
    parts.append(load_prompt_template("success_evolving_agent/skill_folder_size_status_header"))
    parts.append(
        load_prompt_template("success_evolving_agent/skill_md_status_line").format(
            skill_lines=skill_lines,
            max_skill_lines=max_skill_lines,
        )
    )
    parts.append(
        load_prompt_template("success_evolving_agent/reference_files_status_line").format(
            ref_count=ref_count,
            max_references=max_references,
        )
    )
    if skill_lines > max_skill_lines - 50:
        parts.append(load_prompt_template("success_evolving_agent/size_warning"))


def _record_label(record: dict) -> str:
    mode = record.get("cce_mode", "")
    if mode == "contrastive":
        return "SkillCAT Contrastive Causal Record"
    if mode == "fallback_error":
        return "Trace2Skill Error Fallback Record"
    if mode == "fallback_success":
        return "Trace2Skill Success Fallback Record"
    source = record.get("record_source", "unknown")
    return "Trace2Skill Success Record" if source == "success" else "Trace2Skill Error Record"


def format_skillcat_cce_records_for_prompt(
    records: list[dict],
    batch_idx: int,
    total_batches: int,
) -> str:
    parts = [
        f"## SkillCAT CCE Analysis Records (Batch {batch_idx}/{total_batches})",
        "",
        "Evidence handling for this batch:",
        "- Use contrastive records as high-confidence same-task causal evidence.",
        "- Use fallback records as ordinary Trace2Skill single-trajectory evidence.",
        "- Keep patches trajectory-local, minimal, and directly traceable.",
        "",
    ]

    for record in records:
        parts.append(f"### {_record_label(record)}: instance {record.get('instance_id', '')}")
        source_file = record.get("source_file", "")
        if source_file:
            parts.append(f"Source File: {source_file}")
        parts.append(f"Record Source: {record.get('record_source', 'unknown')}")
        parts.append(f"Evidence Type: {record.get('evidence_type', 'unknown')}")
        parts.append(f"CCE Mode: {record.get('cce_mode', 'unknown')}")

        prompt_version = record.get("prompt_version", "")
        if prompt_version:
            parts.append(f"Prompt Version: {prompt_version}")
        selection_reason = record.get("selection_reason", "")
        if selection_reason:
            parts.append(f"Selection Reason: {selection_reason}")
        if record.get("success_seed"):
            parts.append(f"Success Seed: {record['success_seed']}")
        if record.get("failure_seed"):
            parts.append(f"Failure Seed: {record['failure_seed']}")

        if record.get("cce_mode") == "contrastive":
            causal = record.get("causal_watershed", "")
            evidence = record.get("contrastive_evidence", "")
            value = record.get("contrastive_value", "")
            if causal:
                parts.append(f"CCE Causal Watershed: {causal}")
            if evidence:
                parts.append(f"Success-vs-Failure Evidence: {evidence}")
            if value:
                parts.append(f"Contrastive Value: {value}")
        else:
            parts.append(
                "Fallback Interpretation: this is Trace2Skill single-trajectory evidence; "
                "do not treat it as a causal success-vs-failure contrast."
            )

        for item in record.get("items", []):
            parts.extend(_format_item(item))
    return "\n".join(parts)


def build_skillcat_cce_user_message(
    skill_state: dict[str, str],
    records: list[dict],
    batch_idx: int,
    total_batches: int,
    max_skill_lines: int,
    max_references: int,
) -> str:
    parts: list[str] = []
    parts.append(load_prompt_template("success_evolving_agent/current_skill_folder_header"))
    for path, content in sorted(skill_state.items()):
        n_lines = content.count("\n") + 1
        parts.append(f"### {path} ({n_lines} lines)")
        parts.append(f"```markdown\n{content}\n```\n")

    parts.append(format_skillcat_cce_records_for_prompt(records, batch_idx, total_batches))
    parts.append("")
    _append_size_status(parts, skill_state, max_skill_lines, max_references)
    return "\n".join(parts)


def _insert_cce_semantics(system_prompt: str) -> str:
    marker = "## Output Format"
    idx = system_prompt.find(marker)
    if idx == -1:
        return system_prompt + "\n\n" + SKILLCAT_CCE_SYSTEM_SEMANTICS
    return system_prompt[:idx] + SKILLCAT_CCE_SYSTEM_SEMANTICS + "\n\n" + system_prompt[idx:]


class SkillCATCCEMapEvolver(CombinedParallelSkillEvolver):
    """Combined evolver with CCE-aware evidence presentation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Pure fallback batches use the original Trace2Skill MAP prompt. Add
        # SkillCAT CCE evidence semantics only for contrastive batches.
        self._trace2skill_map_system_prompt = super()._build_map_system_prompt()

    def _build_map_system_prompt(self) -> str:
        return _insert_cce_semantics(super()._build_map_system_prompt())

    def _build_map_system_prompt_from_patterns(self) -> str:
        return _insert_cce_semantics(super()._build_map_system_prompt_from_patterns())

    def _build_map_user_message(
        self,
        skill_state: dict[str, str],
        records: list[dict],
        batch_idx: int,
        total_batches: int,
    ) -> str:
        if not self._records_need_cce_prompt(records):
            return build_combined_user_message(
                skill_state,
                records,
                batch_idx,
                total_batches,
                self.max_skill_lines,
                self.max_references,
            )
        return build_skillcat_cce_user_message(
            skill_state,
            records,
            batch_idx,
            total_batches,
            self.max_skill_lines,
            self.max_references,
        )

    @staticmethod
    def _records_need_cce_prompt(records: list[dict]) -> bool:
        return any(
            record.get("cce_mode") == "contrastive"
            or record.get("evidence_type") == "skillcat_contrastive_causal"
            for record in records
        )

    def _system_prompt_for_records(self, records: list[dict]) -> str:
        if self._records_need_cce_prompt(records):
            return self._map_system_prompt
        return self._trace2skill_map_system_prompt

    def _run_single_map(self, skill_state, batch, batch_idx, total_batches):
        """Use original Trace2Skill MAP prompt for pure fallback batches."""
        user_msg = self._build_map_user_message(skill_state, batch, batch_idx, total_batches)
        system_prompt = self._system_prompt_for_records(batch)
        response, conversation_trace = self._call_llm(system_prompt, user_msg, tag="patch")
        self._save_prompt_response("map", f"batch_{batch_idx:04d}", system_prompt, user_msg, response)
        patches = self._parse_patches(
            response,
            tag="patch",
            phase="map",
            label=f"batch_{batch_idx:04d}",
            conversation_trace=conversation_trace,
        )
        for patch in patches:
            patch.batch_index = batch_idx
        return patches

    def _run_single_map_markdown(self, skill_state, batch, batch_idx, total_batches):
        """Use original Trace2Skill semantic MAP prompt for pure fallback batches."""
        user_msg = self._build_map_user_message(skill_state, batch, batch_idx, total_batches)
        system_prompt = self._system_prompt_for_records(batch)
        response, conversation_trace = self._call_llm(
            system_prompt,
            user_msg,
            tag="patch",
            expect_semantic=True,
        )
        self._save_prompt_response("map", f"batch_{batch_idx:04d}", system_prompt, user_msg, response)
        patches = self._parse_semantic_patches(
            response,
            phase="map",
            label=f"batch_{batch_idx:04d}",
            conversation_trace=conversation_trace,
            tag="patch",
        )
        for patch in patches:
            patch.batch_index = batch_idx
        return patches


def _save_map_patches(
    evolver: CombinedParallelSkillEvolver,
    patches: list,
    intermediates_dir: Path,
    pipeline: str,
) -> Path:
    """Persist MAP patches in the same layout as the full evolver pipeline."""
    if pipeline == "markdown":
        map_dir = intermediates_dir / "map_semantic"
        map_dir.mkdir(parents=True, exist_ok=True)
        for i, patch in enumerate(patches):
            evolver._save_semantic_patch(patch, map_dir / f"patch_{i + 1:04d}.md")
    else:
        map_dir = intermediates_dir / "map_patches"
        map_dir.mkdir(parents=True, exist_ok=True)
        for i, patch in enumerate(patches):
            evolver._save_patch(patch, map_dir / f"patch_{i + 1:04d}.json")
    return map_dir


def _run_map(
    evolver: CombinedParallelSkillEvolver,
    payload,
    input_mode: str,
    pipeline: str,
) -> list:
    """Invoke the appropriate MAP-phase method for the configured pipeline."""
    original_state = evolver.read_skill_state()
    if pipeline == "markdown":
        if input_mode == "patterns":
            return evolver.run_map_phase_patterns_markdown(original_state, payload)
        return evolver.run_map_phase_markdown(original_state, payload)
    if input_mode == "patterns":
        return evolver.run_map_phase_patterns(original_state, payload)
    return evolver.run_map_phase(original_state, payload)


def _mode_counts(records: list[dict]) -> str:
    counts: dict[str, int] = {}
    for record in records:
        mode = str(record.get("cce_mode", "unknown"))
        counts[mode] = counts.get(mode, 0) + 1
    return ", ".join(f"{mode}={counts[mode]}" for mode in sorted(counts))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CCE-aware MAP phase and persist candidate patches.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--error-json", required=True, type=Path)
    parser.add_argument("--success-json", required=True, type=Path)
    parser.add_argument("--skill-dir", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--llm-client", dest="llm_client", default="openai", choices=["openai", "api_chat"]
    )
    parser.add_argument(
        "--api-chat-config", dest="api_chat_config", default="config/llm_api.json"
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--generation-config", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-skill-lines", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--intermediates-dir",
        type=Path,
        required=True,
        help="Directory that will hold map_patches/ (json) or map_semantic/ (markdown).",
    )
    parser.add_argument("--parse-failure-dir", type=Path, default=Path("parse_failures_map_only"))
    parser.add_argument("--input-mode", default="auto", choices=["records", "patterns", "auto"])
    parser.add_argument("--patch-pipeline", default="json", choices=["json", "markdown"])
    parser.add_argument(
        "--semantic-item-marker-format", default="bracket", choices=["bracket", "heading"]
    )
    parser.add_argument("--disable-json-format-self-fix", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Keep stage details in the main log without dumping full prompts or HTTP
    # requests.
    for noisy_logger in ("openai", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    try:
        args.error_json = _resolve_combined_input_path(args.error_json, "parsed_error_records.json")
        args.success_json = _resolve_combined_input_path(
            args.success_json, "parsed_success_records.json"
        )
    except FileNotFoundError as exc:
        log.error("%s", exc)
        sys.exit(1)
    if not args.skill_dir.is_dir() or not (args.skill_dir / "SKILL.md").exists():
        log.error("Skill directory missing or has no SKILL.md: %s", args.skill_dir)
        sys.exit(1)

    raw_error = json.loads(args.error_json.read_text(encoding="utf-8"))
    raw_success = json.loads(args.success_json.read_text(encoding="utf-8"))
    input_mode = detect_combined_input_mode(raw_error, raw_success, args.input_mode)
    if input_mode == "records":
        payload = normalize_mixed_records_preserve_metadata(raw_error, raw_success)
        log.info("Loaded %d SkillCAT CCE records (%s)", len(payload), _mode_counts(payload))
    else:
        payload = normalize_mixed_patterns(raw_error, raw_success)
        total = sum(len(v) for v in payload.values() if isinstance(v, list))
        log.info("Loaded %d mixed patterns", total)

    args.intermediates_dir.mkdir(parents=True, exist_ok=True)

    generation_config = _build_generation_config(args)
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
        client = ApiChatClient(**client_kwargs)
    else:
        client = OpenAIClient(**client_kwargs)

    evolver = SkillCATCCEMapEvolver(
        client=client,
        skill_dir=args.skill_dir,
        batch_size=args.batch_size,
        merge_batch_size=1,
        max_workers=args.max_workers,
        max_merge_levels=1,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        verbose=args.verbose,
        dry_run=True,
        output_dir=args.intermediates_dir,
        parse_failure_dir=args.parse_failure_dir,
        max_skill_lines=args.max_skill_lines,
        skip_translation=True,
        patch_pipeline=args.patch_pipeline,
        semantic_item_marker_format=args.semantic_item_marker_format,
        enable_json_format_self_fix=not args.disable_json_format_self_fix,
    )

    patches = _run_map(evolver, payload, input_mode, args.patch_pipeline)
    if not patches:
        log.warning("MAP phase produced no patches.")
        sys.exit(0)

    if args.patch_pipeline != "markdown":
        original_state = evolver.read_skill_state()
        patches = evolver._enforce_create_pairing(patches, original_state)

    map_dir = _save_map_patches(evolver, patches, args.intermediates_dir, args.patch_pipeline)
    log.info("CCE-aware MAP complete: saved %d patches to %s", len(patches), map_dir)

    print("\n" + "=" * 60)
    print("CCE-AWARE MAP SUMMARY")
    print("=" * 60)
    print(f"Input mode:       {input_mode}")
    if input_mode == "records":
        print(f"Record modes:     {_mode_counts(payload)}")
    print(f"Patches produced: {len(patches)}")
    print(f"Patch directory:  {map_dir}")


if __name__ == "__main__":
    main()
