#!/usr/bin/env python3
"""Scoped LibreOffice cleanup helpers for refined SkillCAT runs."""

from __future__ import annotations

import os
import shlex
import signal
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

OFFICE_EXECUTABLE_NAMES = {"soffice", "libreoffice", "oosplash", "soffice.bin", "soffice.real"}
PROFILE_PREFIX = "/tmp/libreoffice_profile_"


def _split_command(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def _looks_like_libreoffice_process(command: str) -> bool:
    """Recognize LibreOffice processes and the soffice shell wrapper."""
    for part in _split_command(command)[:6]:
        token = part.strip("'\"")
        if Path(token).name.lower() in OFFICE_EXECUTABLE_NAMES:
            return True
    return False


def _safe_resolve(path: Path) -> Path:
    try:
        return path.resolve(strict=False)
    except OSError:
        return path.absolute()


def _path_markers(paths: list[Path]) -> set[str]:
    markers: set[str] = set()
    for path in paths:
        for candidate in (path, _safe_resolve(path)):
            text = str(candidate)
            if len(text) > 4:
                markers.add(text)
            try:
                markers.add(candidate.as_uri())
            except ValueError:
                pass
    return markers


def _is_under(path: Path, roots: list[Path]) -> bool:
    resolved = _safe_resolve(path)
    for root in roots:
        root = _safe_resolve(root)
        if resolved == root or root in resolved.parents:
            return True
    return False


def _read_proc_command(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()


def _read_proc_cwd(pid: int) -> Path | None:
    try:
        return Path(f"/proc/{pid}/cwd").resolve(strict=True)
    except OSError:
        return None


def _iter_process_commands() -> list[tuple[int, str]]:
    proc_root = Path("/proc")
    pairs: list[tuple[int, str]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        command = _read_proc_command(pid)
        if command:
            pairs.append((pid, command))
    return pairs


def scoped_libreoffice_pids(paths: list[Path] | list[str]) -> list[int]:
    """Return LibreOffice processes associated with the supplied paths.

    Agents often run "soffice --headless output.xlsx" from their working
    directories. Such command lines contain no absolute path, so inspect each
    process working directory as well as its command line.
    """
    targets = [Path(item) for item in paths if item]
    if not targets:
        return []

    roots = [_safe_resolve(path) for path in targets]
    markers = _path_markers(targets)
    pids: list[int] = []
    for pid, command in _iter_process_commands():
        if not _looks_like_libreoffice_process(command):
            continue
        if any(marker in command for marker in markers):
            pids.append(pid)
            continue
        cwd = _read_proc_cwd(pid)
        if cwd is not None and _is_under(cwd, roots):
            pids.append(pid)
    return sorted(set(pids))


def wait_for_no_scoped_libreoffice(paths: list[Path] | list[str], timeout_seconds: float) -> bool:
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while True:
        if not scoped_libreoffice_pids(paths):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)


def _profile_dirs_from_commands(pids: list[int]) -> list[Path]:
    profiles: list[Path] = []
    for pid in pids:
        for part in _split_command(_read_proc_command(pid)):
            if not part.startswith("-env:UserInstallation="):
                continue
            value = part.split("=", 1)[1].strip("'\"")
            if value.startswith("file://"):
                parsed = urlparse(value)
                profile_path = unquote(parsed.path)
            else:
                profile_path = value
            if profile_path.startswith(PROFILE_PREFIX):
                profiles.append(Path(profile_path))
    return sorted(set(profiles))


def terminate_scoped_libreoffice(
    paths: list[Path] | list[str],
    *,
    wait_seconds: float = 5.0,
    kill_seconds: float = 2.0,
) -> tuple[list[int], list[int], list[Path]]:
    """Terminate scoped LibreOffice processes and return cleanup details."""
    pids = scoped_libreoffice_pids(paths)
    if not pids:
        return [], [], []

    profiles = _profile_dirs_from_commands(pids)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    deadline = time.monotonic() + max(0.0, wait_seconds)
    remaining = scoped_libreoffice_pids(paths)
    while remaining and time.monotonic() < deadline:
        time.sleep(0.25)
        remaining = scoped_libreoffice_pids(paths)

    if remaining:
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        deadline = time.monotonic() + max(0.0, kill_seconds)
        while remaining and time.monotonic() < deadline:
            time.sleep(0.25)
            remaining = scoped_libreoffice_pids(paths)

    return pids, remaining, profiles


def remove_stale_lock_files(paths: list[Path] | list[str]) -> int:
    removed = 0
    seen: set[Path] = set()
    for item in paths:
        path = Path(item)
        if not path.exists():
            continue
        candidates = [path] if path.is_file() else path.rglob(".~lock*.xlsx#")
        for candidate in candidates:
            if not candidate.name.startswith(".~lock") or not candidate.name.endswith(".xlsx#"):
                continue
            resolved = _safe_resolve(candidate)
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                candidate.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def remove_profile_dirs(profile_dirs: list[Path]) -> int:
    removed = 0
    for profile in profile_dirs:
        profile = _safe_resolve(profile)
        if not str(profile).startswith(PROFILE_PREFIX):
            continue
        try:
            for child in sorted(profile.rglob("*"), reverse=True):
                if child.is_dir():
                    child.rmdir()
                else:
                    child.unlink()
            profile.rmdir()
            removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            pass
    return removed
