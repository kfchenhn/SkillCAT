#!/usr/bin/env python3
"""Collect official SpreadsheetBench metrics for refined experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"metric file is not a JSON object: {path}")
    return data


def pick_metric(data: dict[str, Any], *names: str) -> Any:
    summary = data.get("summary")
    if isinstance(summary, dict):
        for name in names:
            if name in summary:
                return summary[name]
    for name in names:
        if name in data:
            return data[name]
    return None


def metric_row(label: str, path: Path, allow_missing: bool) -> dict[str, Any]:
    row: dict[str, Any] = {
        "label": label,
        "metric_file": str(path),
        "status": "missing" if not path.exists() else "ok",
        "instance_accuracy": None,
        "fully_correct_instances": None,
        "total_instances": None,
        "test_case_accuracy": None,
        "avg_soft_score": None,
        "avg_hard_score": None,
    }
    if not path.exists():
        if allow_missing:
            return row
        raise FileNotFoundError(path)

    data = read_json(path)
    row["instance_accuracy"] = pick_metric(data, "instance_accuracy", "accuracy")
    row["fully_correct_instances"] = pick_metric(data, "fully_correct_instances", "num_fully_correct")
    row["total_instances"] = pick_metric(data, "total_instances", "num_instances", "total")
    row["test_case_accuracy"] = pick_metric(data, "test_case_accuracy")
    row["avg_soft_score"] = pick_metric(data, "avg_soft_score", "soft_score")
    row["avg_hard_score"] = pick_metric(data, "avg_hard_score", "hard_score")
    return row


def parse_metric_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("--metric must be LABEL=PATH")
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("metric label cannot be empty")
    return label, Path(path)


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if args.metric:
        for label, path in args.metric:
            rows.append(metric_row(label, path, args.allow_missing))
        return rows

    if not args.root:
        raise SystemExit("either --metric or --root is required")
    root = Path(args.root)
    for path in sorted(root.glob(args.pattern)):
        label = str(path.parent.parent.relative_to(root)) if path.is_relative_to(root) else path.stem
        rows.append(metric_row(label, path, args.allow_missing))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", action="append", type=parse_metric_arg, default=[])
    parser.add_argument("--root")
    parser.add_argument("--pattern", default="**/eval_official_results.json")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    rows = build_rows(args)
    payload = {
        "row_count": len(rows),
        "metrics": rows,
    }

    output_json = Path(args.output_json)
    output_csv = Path(args.output_csv)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = [
        "label",
        "status",
        "instance_accuracy",
        "fully_correct_instances",
        "total_instances",
        "test_case_accuracy",
        "avg_soft_score",
        "avg_hard_score",
        "metric_file",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
