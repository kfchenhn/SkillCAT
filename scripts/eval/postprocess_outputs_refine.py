#!/usr/bin/env python3
"""Refined SpreadsheetBench output postprocess entry.

The original postprocessing logic remains unchanged. This module only makes
LibreOffice recalculation more robust:
- Try one headless-conversion fallback after macro recalculation fails.
- Stop recalculation after repeated infrastructure failures so the experiment
  does not stall on ineffective retries.
"""

from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import skillcat_postprocess_outputs as base  # noqa: E402

_LOCK = threading.Lock()
_FAILURES = 0
_DISABLED = False
_MAX_FAILURES = int(os.getenv("SKILLCAT_LIBREOFFICE_FAILURE_CIRCUIT", "3"))
_ORIGINAL_RECALC = base.recalc_workbook_if_needed
_ORIGINAL_CONVERT = base.convert_workbook_with_libreoffice
_ORIGINAL_SPLIT_ANSWER_POSITION = base.split_answer_position

_MISSING_OPEN_QUOTE_RE = re.compile(r"(?:(?<=^)|(?<=,))\s*([^,'!]+)'!")
_BANG_INSIDE_QUOTE_RE = re.compile(r"'([^']+)!'([^,]+)")

_INFRA_MARKERS = (
    "failed to launch javaldx",
    "timed out",
    "exit code 1",
    "soffice",
    "libreoffice",
)


def _looks_like_infra_failure(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _INFRA_MARKERS)


def _strip_loose_quotes(value: str) -> str:
    value = value.strip()
    if value.startswith("'"):
        value = value[1:]
    if value.endswith("'"):
        value = value[:-1]
    return value.replace("''", "'").strip()


def _normalize_answer_position_text(answer_position: str) -> str:
    """Normalize malformed sheet quoting in a few SpreadsheetBench records.

    For example, interpret "Lookup'!B2:B12" as "'Lookup'!B2:B12". Without
    normalization, the original parser treats "Lookup'!B2" as a cell
    reference and skips formula outputs that require recalculation.
    """

    text = str(answer_position or "").strip()
    if not text:
        return text
    text = _MISSING_OPEN_QUOTE_RE.sub(lambda m: f"'{m.group(1).strip()}'!", text)
    text = _BANG_INSIDE_QUOTE_RE.sub(lambda m: f"'{m.group(1)}'!{m.group(2).strip().strip(chr(39))}", text)
    return text


def refined_split_answer_position(answer_position: str) -> list[tuple[str | None, str]]:
    """Handle missing or misplaced quotes during refined postprocessing."""

    text = _normalize_answer_position_text(answer_position)
    ranges: list[tuple[str | None, str]] = []
    for sheet_cell_range in base.split_outside_single_quotes(text):
        sheet_cell_range = sheet_cell_range.strip()
        if not sheet_cell_range:
            continue
        sheet_name, cell_range = base.split_sheet_cell_range(sheet_cell_range)
        if sheet_name is not None and "!" not in cell_range:
            ranges.append((_strip_loose_quotes(sheet_name), cell_range.strip().strip("'")))
            continue
        if "!" in sheet_cell_range:
            sheet_name, cell_range = sheet_cell_range.rsplit("!", 1)
            ranges.append((_strip_loose_quotes(sheet_name), cell_range.strip().strip("'")))
            continue
        ranges.extend(_ORIGINAL_SPLIT_ANSWER_POSITION(sheet_cell_range))
    return ranges


def _is_uncached_formula_issue(message: str) -> bool:
    return "formula without cached value" in str(message or "").lower()


def refined_should_try_recalc(message: str) -> bool:
    """Retry only LibreOffice formula-cache failures, not model mistakes."""

    return _is_uncached_formula_issue(message)


def refined_should_try_light_recalc(message: str) -> bool:
    return _is_uncached_formula_issue(message)


def _record_recalc_result(ok: bool, message: str) -> None:
    global _DISABLED, _FAILURES
    if ok:
        with _LOCK:
            _FAILURES = 0
        return
    if not _looks_like_infra_failure(message):
        return
    with _LOCK:
        _FAILURES += 1
        if _MAX_FAILURES > 0 and _FAILURES >= _MAX_FAILURES:
            _DISABLED = True


def refined_recalc_workbook_if_needed(
    output_path: Path,
    timeout_seconds: int = base.DEFAULT_RECALC_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """Use macro recalculation first, then conversion with a failure circuit."""

    with _LOCK:
        disabled = _DISABLED
        failures = _FAILURES
    if disabled:
        return (
            False,
            "LibreOffice recalc skipped after repeated infrastructure failures "
            f"({failures}); formula caches may remain empty",
        )

    recalc_ok, recalc_msg = _ORIGINAL_RECALC(output_path, timeout_seconds=timeout_seconds)
    if recalc_ok:
        _record_recalc_result(True, "")
        return True, recalc_msg

    convert_ok, convert_msg = _ORIGINAL_CONVERT(output_path, timeout_seconds=timeout_seconds)
    if convert_ok:
        _record_recalc_result(True, "")
        return True, (
            "LibreOffice macro recalc failed; convert fallback refreshed workbook"
            + (f"; macro: {recalc_msg}" if recalc_msg else "")
        )

    message = "; ".join(item for item in (recalc_msg, convert_msg) if item)
    _record_recalc_result(False, message)
    return False, message


def install_refined_recalc() -> None:
    base.recalc_workbook_if_needed = refined_recalc_workbook_if_needed
    base.split_answer_position = refined_split_answer_position
    base.should_try_recalc = refined_should_try_recalc
    base.should_try_light_recalc = refined_should_try_light_recalc


def main() -> None:
    install_refined_recalc()
    base.main()


if __name__ == "__main__":
    main()
