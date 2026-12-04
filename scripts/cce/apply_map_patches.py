#!/usr/bin/env python3
"""Merge and apply CCE MAP candidates into a CCE-only skill for checkpoint eval."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.skillcat_aae_scripts.aae_evolve import load_candidate_patches  # noqa: E402
from skill_evolver.parallel_success_evolving_agent import CombinedParallelSkillEvolver  # noqa: E402
from skill_evolver.run_parallel_skill_evolution import _build_generation_config, _compute_dir_diff  # noqa: E402
from skill_evolver.skill_evolving_agent import QUICK_VALIDATE_SCRIPT  # noqa: E402
from src.react_agent.models import OpenAIClient  # noqa: E402

log = logging.getLogger("skillcat_cce_apply")

COPY_IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
)


class CCEMapPatchEvolver(CombinedParallelSkillEvolver):
    """Run REDUCE/APPLY over existing CCE MAP patches without a new MAP call."""

    def __init__(self, *args, map_patches: list, **kwargs):
        super().__init__(*args, **kwargs)
        self._map_patches = list(map_patches)

    def run_map_phase(self, skill_state: dict[str, str], records: list[dict]):
        log.info("CCE MAP phase: reusing %d candidate patch(es).", len(self._map_patches))
        return list(self._map_patches)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply CCE MAP patches for CCE-only evaluation.")
    parser.add_argument("--start-skill-dir", required=True, type=Path)
    parser.add_argument("--candidate-patches-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--intermediates-dir", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--generation-config", default=None)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--merge-batch-size", type=int, default=5)
    parser.add_argument("--max-merge-levels", type=int, default=5)
    parser.add_argument("--llm-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--request-retries", type=int, default=1)
    parser.add_argument("--parse-failure-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy_logger in ("openai", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    if not QUICK_VALIDATE_SCRIPT.exists():
        raise SystemExit(f"Skill format checker not found: {QUICK_VALIDATE_SCRIPT}")
    if not (args.start_skill_dir / "SKILL.md").is_file():
        raise SystemExit(f"start skill missing SKILL.md: {args.start_skill_dir}")

    patches = load_candidate_patches(args.candidate_patches_dir)
    if not patches:
        raise SystemExit(f"no CCE MAP patches found: {args.candidate_patches_dir}")

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    shutil.copytree(args.start_skill_dir, args.output_dir, ignore=COPY_IGNORE_PATTERNS)
    args.intermediates_dir.mkdir(parents=True, exist_ok=True)

    generation_config = _build_generation_config(args)
    if args.llm_timeout_seconds > 0:
        generation_config["timeout"] = args.llm_timeout_seconds
    client_kwargs: dict = {"model": args.model}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    if args.api_key:
        client_kwargs["api_key"] = args.api_key
    if args.cache_path:
        client_kwargs["cache_path"] = str(args.cache_path)
    if generation_config:
        client_kwargs["generation_config"] = generation_config
    if args.llm_timeout_seconds > 0:
        client_kwargs["timeout"] = args.llm_timeout_seconds
    if args.request_retries >= 0:
        client_kwargs["retry_times"] = tuple(5 * (idx + 1) for idx in range(args.request_retries))
    client = OpenAIClient(**client_kwargs)

    # Keep snapshots outside the eval_skills root so the runner does not treat
    # them as additional skills.
    before_dir = args.intermediates_dir / "before_cce_apply_skill_snapshot"
    if before_dir.exists():
        shutil.rmtree(before_dir)
    shutil.copytree(args.output_dir, before_dir, ignore=COPY_IGNORE_PATTERNS)

    evolver = CCEMapPatchEvolver(
        client=client,
        skill_dir=args.output_dir,
        map_patches=patches,
        batch_size=1,
        merge_batch_size=args.merge_batch_size,
        max_workers=args.max_workers,
        max_merge_levels=args.max_merge_levels,
        # Post-CCE is a diagnostic skill that has not passed through AAE, so
        # merge conservatively.
        temperature=0.2,
        verbose=args.verbose,
        dry_run=False,
        output_dir=args.intermediates_dir,
        parse_failure_dir=args.parse_failure_dir or (args.intermediates_dir / "parse_failures"),
        max_skill_lines=500,
        skip_translation=False,
        patch_pipeline="json",
    )
    result = evolver.run([], input_mode="records")
    final_diffs = _compute_dir_diff(before_dir, args.output_dir)
    summary = {
        "status": "completed",
        "stage": "post_cce_apply",
        "candidate_patch_count": len(patches),
        "edits_applied": len(result.get("edits") or []),
        "changed_file_count": len(final_diffs),
        "output_dir": str(args.output_dir),
        "intermediates_dir": str(args.intermediates_dir),
    }
    (args.intermediates_dir / "cce_apply_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        "[Result summary] CCE-only skill apply: "
        f"candidate_patches={len(patches)}, edits_applied={summary['edits_applied']}, "
        f"changed_files={summary['changed_file_count']}"
    )


if __name__ == "__main__":
    main()
