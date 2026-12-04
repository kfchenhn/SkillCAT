#!/usr/bin/env python3
"""SpreadsheetBench output post-processing for the SkillCAT pipeline.

Agent-generated workbooks often contain formulas whose cached values are
missing, because openpyxl writes formulas without evaluating them. The official
SpreadsheetBench evaluator reads *values* (``data_only=True``), so such cells
look empty and the task is scored as incorrect even when the formula is right.

This module refreshes formula caches with headless LibreOffice before the
official evaluator runs. ``scripts/eval/postprocess_outputs_refine.py`` wraps
this implementation and only hardens the recalculation retry behaviour, so all
interfaces below are part of the public contract of that wrapper.

CLI is invoked by ``scripts/lib/common.sh`` and ``scripts/tte/routed_eval.py``::

    python scripts/skillcat_postprocess_outputs.py \
        --data-path DATA --output-dir OUT --start-idx 0 --end-idx 200 \
        --workers 8 --mode full --recalc-policy full \
        --recalc-timeout-seconds 45 --max-recalc-instances 64 \
        --max-recalc-seconds 0 --report-file OUT/skillcat_output_postprocess_report.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from spreadsheetbench_support import find_output_dir, load_dataset  # noqa: E402

DEFAULT_RECALC_TIMEOUT_SECONDS = 45
MAX_SCAN_CELLS = 20000
_UNCACHED_MARKERS = (
    "formula without cached value",
    "no cached value",
    "formula is not evaluated",
    "data_only",
    "none value",
)

# ---------------------------------------------------------------------------
# answer_position parsing
# ---------------------------------------------------------------------------


def split_outside_single_quotes(text: str) -> list[str]:
    """Split a comma-separated answer position, ignoring commas inside quotes.

    Sheet names may contain commas (``'Sheet, 1'!A1:B2``), so a naive
    ``str.split(',')`` corrupts them.
    """

    parts: list[str] = []
    current: list[str] = []
    in_quote = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "'":
            if in_quote and index + 1 < len(text) and text[index + 1] == "'":
                current.append("''")
                index += 2
                continue
            in_quote = not in_quote
            current.append(char)
        elif char == "," and not in_quote:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def split_sheet_cell_range(text: str) -> tuple[str | None, str]:
    """Split ``'Sheet'!A1:B2`` into ``("'Sheet'", "A1:B2")``.

    Sheet names are quoted, so the separator ``!`` is searched outside quotes.
    Forms without a sheet prefix return ``(None, text)``.
    """

    value = str(text or "").strip()
    if not value:
        return None, ""
    in_quote = False
    for index, char in enumerate(value):
        if char == "'":
            in_quote = not in_quote
        elif char == "!" and not in_quote:
            sheet = value[:index].strip()
            cell_range = value[index + 1:].strip()
            return (sheet or None), cell_range
    return None, value


def split_answer_position(answer_position: str) -> list[tuple[str | None, str]]:
    """Parse a SpreadsheetBench ``answer_position`` into (sheet, range) pairs."""

    ranges: list[tuple[str | None, str]] = []
    for part in split_outside_single_quotes(str(answer_position or "").strip()):
        sheet_name, cell_range = split_sheet_cell_range(part)
        if not cell_range:
            continue
        if sheet_name is not None:
            sheet_name = sheet_name.strip().strip("'").strip() or None
        ranges.append((sheet_name, cell_range.strip().strip("'")))
    return ranges


def should_try_recalc(message: str) -> bool:
    """Whether an evaluator message suggests a missing formula cache."""

    lowered = str(message or "").lower()
    return any(marker in lowered for marker in _UNCACHED_MARKERS)


def should_try_light_recalc(message: str) -> bool:
    """Light mode only retries unambiguous formula-cache failures."""

    lowered = str(message or "").lower()
    return "formula without cached value" in lowered or "no cached value" in lowered


# ---------------------------------------------------------------------------
# LibreOffice recalculation
# ---------------------------------------------------------------------------


def _libreoffice_executable() -> str | None:
    for name in ("soffice", "soffice.exe", "libreoffice"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (
        Path("C:/Program Files/LibreOffice/program/soffice.exe"),
        Path("C:/Program Files (x86)/LibreOffice/program/soffice.exe"),
        Path("/usr/lib/libreoffice/program/soffice"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _has_uncached_formulas(path: Path) -> bool:
    """True when the workbook has formula cells with no cached result."""

    try:
        from openpyxl import load_workbook
    except ImportError:
        return False
    try:
        formulas = load_workbook(path, data_only=False, read_only=True)
        values = load_workbook(path, data_only=True, read_only=True)
    except Exception:
        return False

    try:
        scanned = 0
        for formula_sheet, value_sheet in zip(formulas.worksheets, values.worksheets):
            for formula_row, value_row in zip(
                formula_sheet.iter_rows(), value_sheet.iter_rows()
            ):
                for formula_cell, value_cell in zip(formula_row, value_row):
                    scanned += 1
                    if scanned > MAX_SCAN_CELLS:
                        return False
                    cell_value = formula_cell.value
                    if (
                        isinstance(cell_value, str)
                        and cell_value.startswith("=")
                        and value_cell.value is None
                    ):
                        return True
    finally:
        formulas.close()
        values.close()
    return False


def convert_workbook_with_libreoffice(
    output_path: Path, timeout_seconds: int = DEFAULT_RECALC_TIMEOUT_SECONDS
) -> tuple[bool, str]:
    """Force-refresh a workbook by round-tripping it through LibreOffice.

    Each call uses an isolated user profile so concurrent conversions do not
    fight over a single LibreOffice instance.
    """

    path = Path(output_path)
    if not path.is_file():
        return False, f"workbook not found: {path}"
    executable = _libreoffice_executable()
    if executable is None:
        return False, "LibreOffice (soffice) is not available on PATH"

    profile_dir = Path(tempfile.gettempdir()) / f"skillcat_lo_{uuid.uuid4().hex}"
    out_dir = Path(tempfile.gettempdir()) / f"skillcat_lo_out_{uuid.uuid4().hex}"
    profile_uri = profile_dir.as_uri()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        command = [
            executable,
            "--headless",
            "--nologo",
            "--nodefault",
            "--norestore",
            f"-env:UserInstallation={profile_uri}",
            "--convert-to",
            "xlsx",
            "--outdir",
            str(out_dir),
            str(path.resolve()),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout_seconds)),
            check=False,
        )
        converted = out_dir / path.name
        if completed.returncode != 0 or not converted.is_file():
            detail = (completed.stderr or completed.stdout or "").strip()[:400]
            return False, f"libreoffice conversion failed (exit {completed.returncode}): {detail}"
        shutil.copy2(converted, path)
        return True, "refreshed formula caches via LibreOffice conversion"
    except subprocess.TimeoutExpired:
        return False, f"libreoffice conversion timed out after {timeout_seconds}s"
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"libreoffice conversion error: {type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)


def recalc_workbook_if_needed(
    output_path: Path, timeout_seconds: int = DEFAULT_RECALC_TIMEOUT_SECONDS
) -> tuple[bool, str]:
    """Recalculate only workbooks whose formula caches are missing."""

    path = Path(output_path)
    if not path.is_file():
        return False, f"workbook not found: {path}"
    if not _has_uncached_formulas(path):
        return True, "no recalculation needed"
    return convert_workbook_with_libreoffice(path, timeout_seconds=timeout_seconds)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _output_workbooks(instance: dict, output_dir: Path) -> list[Path]:
    instance_dir = Path(find_output_dir(str(output_dir), instance))
    if not instance_dir.is_dir():
        return []
    files = sorted(instance_dir.glob("*_output.xlsx"))
    if not files:
        files = sorted(instance_dir.glob("*.xlsx"))
    return [path for path in files if not path.name.startswith("~$")]


def _process_one(
    path: Path,
    mode: str,
    policy: str,
    timeout_seconds: int,
) -> dict:
    result: dict = {"workbook": str(path), "action": "skipped"}
    try:
        # Import through the package so the refined wrapper's monkeypatches
        # (retry circuit breaker, answer-position normalisation) take effect.
        from scripts import skillcat_postprocess_outputs as base

        if mode == "light" and not _has_uncached_formulas(path):
            return result
        if mode == "full" and policy == "full":
            ok, message = base.convert_workbook_with_libreoffice(
                path, timeout_seconds=timeout_seconds
            )
        else:
            ok, message = base.recalc_workbook_if_needed(
                path, timeout_seconds=timeout_seconds
            )
        result["action"] = "recalculated" if ok else "failed"
        result["message"] = message
    except Exception as exc:  # pragma: no cover - defensive
        result["action"] = "failed"
        result["message"] = f"{type(exc).__name__}: {exc}"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=["full", "light"], default="full")
    parser.add_argument("--recalc-policy", default="full")
    parser.add_argument(
        "--recalc-timeout-seconds", type=int, default=DEFAULT_RECALC_TIMEOUT_SECONDS
    )
    parser.add_argument("--max-recalc-instances", type=int, default=0)
    parser.add_argument("--max-recalc-seconds", type=int, default=0)
    parser.add_argument("--report-file", default=None)
    args = parser.parse_args()

    started = time.monotonic()
    dataset = load_dataset(args.data_path)
    end_idx = args.end_idx if args.end_idx is not None else len(dataset)
    instances = dataset[args.start_idx:end_idx]

    workbooks: list[Path] = []
    for instance in instances:
        workbooks.extend(_output_workbooks(instance, Path(args.output_dir)))

    max_instances = max(0, int(args.max_recalc_instances))
    if max_instances:
        workbooks = workbooks[:max_instances]
    budget = max(0, int(args.max_recalc_seconds))
    workers = max(1, min(int(args.workers), 8))

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _process_one, path, args.mode, args.recalc_policy, args.recalc_timeout_seconds
            ): path
            for path in workbooks
        }
        for future in as_completed(futures):
            results.append(future.result())
            if budget and time.monotonic() - started > budget:
                print(
                    f"[skillcat postprocess] time budget {budget}s reached; "
                    f"processed {len(results)}/{len(futures)} workbooks",
                    flush=True,
                )
                break

    counts = {"recalculated": 0, "skipped": 0, "failed": 0}
    for item in results:
        counts[item["action"]] = counts.get(item["action"], 0) + 1
    report = {
        "status": "completed",
        "mode": args.mode,
        "recalc_policy": args.recalc_policy,
        "data_path": args.data_path,
        "output_dir": args.output_dir,
        "range": [args.start_idx, end_idx],
        "instances": len(instances),
        "workbooks_found": len(workbooks),
        "workbooks_processed": len(results),
        "counts": counts,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "failures": [item for item in results if item["action"] == "failed"],
    }
    report_file = args.report_file or str(Path(args.output_dir) / "skillcat_output_postprocess_report.json")
    report_path = Path(report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2), flush=True)
    print(f"[skillcat postprocess] report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
