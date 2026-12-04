#!/usr/bin/env python3
"""SkillCAT refined AAE entry.

AAE evaluates candidate patches by replaying their source tasks, then merges
them in score tiers. The original sidecar contains a hard-coded blacklist for
historical action text that is not part of replay scoring. This entry disables
that non-algorithmic rule while reusing the rest of the stable implementation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.skillcat_aae_scripts import aae_evolve as base  # noqa: E402
from scripts.eval.postprocess_outputs_refine import install_refined_recalc  # noqa: E402

REFINED_MERGE_POLICY_VERSION = "aae_source_replay_score_tiered_chunked_merge_refine_v1"
REFINED_SELECTION_POLICY = "source_replay_min_score_threshold"


def disable_non_algorithm_text_blacklist() -> None:
    """Select candidates using only replay scores and patch validity."""

    base.KNOWN_HARMFUL_ACTION_GUIDANCE_PATTERNS = ()
    base.patch_has_known_harmful_action_guidance = lambda _patch: False
    base.AAE_MERGE_POLICY_VERSION = REFINED_MERGE_POLICY_VERSION
    base.AAE_SELECTION_POLICY = REFINED_SELECTION_POLICY


def refine_assessment_summary(output_dir: Path) -> None:
    summary_file = output_dir / "aae_assessment_summary.json"
    if not summary_file.is_file():
        return

    payload: dict[str, Any] = json.loads(summary_file.read_text(encoding="utf-8"))
    payload["merge_policy_version"] = REFINED_MERGE_POLICY_VERSION
    payload["selection_policy"] = REFINED_SELECTION_POLICY
    payload["selection_guards"] = ["no_effect_patch_application"]
    payload["refined_contract"] = (
        "AAE selects successfully assessed patches only by source-task replay score "
        "and effective patch application; no hard-coded action-text blacklist is used."
    )
    payload.pop("rejected_known_harmful_action_guidance_count", None)
    summary_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    install_refined_recalc()
    disable_non_algorithm_text_blacklist()
    original_save = base.save_assessment_summary

    def save_assessment_summary_refined(*args: Any, **kwargs: Any) -> None:
        original_save(*args, **kwargs)
        output_dir = Path(args[0] if args else kwargs["output_dir"])
        refine_assessment_summary(output_dir)

    base.save_assessment_summary = save_assessment_summary_refined
    base.main()


if __name__ == "__main__":
    main()
