#!/usr/bin/env python3
"""Print a compact diagnosis for one SpreadsheetBench eval directory."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def first_message(result: dict) -> str:
    cases = result.get("test_cases") or []
    if cases and isinstance(cases[0], dict):
        return str(cases[0].get("message") or cases[0].get("error") or "")
    return str(result.get("error") or "")


def classify_official_message(message: str) -> str:
    if "Output file not found" in message:
        return "missing_output"
    if "got 'None'" in message:
        return "value_none"
    if "Value mismatch" in message:
        return "value_mismatch"
    if not message:
        return "unknown_failure"
    return message[:80]


def count_log_markers(logs_dir: Path) -> Counter:
    counts: Counter[str] = Counter()
    if not logs_dir.is_dir():
        return counts
    for path in logs_dir.glob("*.md"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "Failed to parse your action" in text:
            counts["action_parse_failed_logs"] += 1
        if "Max turns exceeded" in text:
            counts["max_turn_logs"] += 1
        if "Traceback (most recent call last)" in text:
            counts["traceback_logs"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose refined SkillCAT eval outputs.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--eval-dir", required=True, type=Path)
    args = parser.parse_args()

    outputs_dir = args.eval_dir / "outputs"
    run_payload = load_json(outputs_dir / "results.json")
    official_payload = load_json(outputs_dir / "eval_official_results.json")
    post_payload = load_json(outputs_dir / "skillcat_output_postprocess_report.json")

    official_counts: Counter[str] = Counter()
    for result in official_payload.get("results") or []:
        if result.get("success") is True:
            official_counts["official_ok"] += 1
        else:
            official_counts[classify_official_message(first_message(result))] += 1

    post_summary = post_payload.get("summary") or {}
    log_counts = count_log_markers(args.eval_dir / "logs")
    print(
        "[Diagnostic summary] "
        f"{args.label}: "
        f"runner_success={run_payload.get('successful_instances')}/{run_payload.get('total_instances')}, "
        f"official={dict(official_counts)}, "
        f"postprocess_missing={post_summary.get('missing_outputs')}, "
        f"postprocess_recalc={post_summary.get('recalc_attempted')}/"
        f"{post_summary.get('recalc_candidates')} attempted/candidates, "
        f"recalc_failed={post_summary.get('recalc_failed')}, "
        f"logs={dict(log_counts)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
