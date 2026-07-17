#!/usr/bin/env python3
"""
assets_mover.py
===============
A flexible, reusable file and directory management utility with:
  • real-time tqdm progress bar on the terminal (matches runner.progress style)
  • per-run timestamped log directory  (tools/transfer_logs/<run_id>/)
  • tail-able progress.txt inside that directory
  • JSON manifest written after every run  (manifest.json in the same dir)
  • post-transfer sweep verification
  • diff / incremental mode  (--skip-existing, --from-manifest)
  • overwrite mode           (--overwrite)
  • directory comparison     (compare subcommand, configurable depth)
  • copy / cut of differences found by compare (--copy-diff, --cut-diff)
  • parallel transfer        (--workers N)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DIRECTORY LAYOUT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    tools/
      assets_mover.py              ← this script (version-control me)
      transfer_logs/               ← auto-created; add to .gitignore if desired
        20260426-100533-COPY/      ← one directory per run  (<date>-<time>-<OP>)
          progress.txt             ← tail-able live log
          manifest.json            ← structured record of every file transferred
        20260426-120015-COMPARE/   ← compare run
          progress.txt
          compare_report.json      ← structured diff result

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SYNOPSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # Transfer (default mode — no subcommand needed)
    python tools/assets_mover.py [SOURCE] [DESTINATION] [OPTIONS]

    # Explicit copy subcommand
    python tools/assets_mover.py copy [SOURCE] [DESTINATION] [OPTIONS]

    # Compare two directories
    python tools/assets_mover.py compare LEFT RIGHT [OPTIONS]

    All arguments are optional when the SOURCE / DESTINATION globals are set
    directly in this file (see "GLOBAL DEFAULTS" section below).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COPY / CUT OPTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    --cut               Move (cut) instead of copy.  Source files are removed
                        after each successful individual transfer.

    --skip-existing     Skip files whose destination already exists with the
                        same size.  Useful for resuming an interrupted copy.

    --from-manifest F   Diff / incremental mode.  Load a manifest.json written
                        by a previous run; skip every file already recorded with
                        status "ok" (and matching size).  --overwrite ignores
                        this and copies everything.

    --overwrite         Force re-copy / re-move of every file, even if
                        --skip-existing or --from-manifest would skip it.

    --checksum          Use MD5 checksums in addition to size comparison.
                        • COPY mode: compare src MD5 vs dst MD5.
                        • CUT  mode: MD5 recorded at transfer time vs dst MD5.

    --no-verify         Skip the post-transfer sweep comparison.

    --no-manifest       Do not write a manifest.json after the run.

    --workers N         Number of parallel transfer threads (default: 1).
                        Useful for high-latency network shares.  Local NVMe
                        drives are typically bottlenecked on I/O, not threads.

    --log-dir DIR       Override the parent directory where the per-run
                        timestamped sub-directory is created.
                        Default: tools/transfer_logs/

    --run-id ID         Override the auto-generated run identifier
                        (default: <YYYYMMDD-HHMMSS>-<COPY|CUT>).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COMPARE OPTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    LEFT / RIGHT        Two directories to compare.  Paths relative to LEFT
                        are used as the canonical key.

    --depth N           Limit scan to N directory levels deep (0 = unlimited).
                        Level 1 = top-level files only; 2 = one sub-directory
                        deep; etc.  Default: 0 (full recursive scan).

    --checksum          Include MD5 checksums when comparing files that have
                        the same size.  Slower but detects silent corruption.

    --copy-diff         After comparing, copy files that exist only in LEFT
                        (or have a size/checksum mismatch) into RIGHT,
                        preserving the directory hierarchy.  No overwrite
                        by default — pass --overwrite to replace files.

    --cut-diff          Like --copy-diff but moves (deletes source) instead.

    --overwrite         When used with --copy-diff / --cut-diff, overwrite
                        files at RIGHT even when they already exist there
                        (used to push size/checksum mismatches).

    --workers N         Parallel workers for --copy-diff / --cut-diff.

    --no-report         Do not write compare_report.json.

    --log-dir DIR       Parent directory for the per-run log sub-directory.

    --run-id ID         Override the auto-generated run identifier.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GLOBAL DEFAULTS  (edit these for no-argument convenience)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    SOURCE      = "<absolute source path>"
    DESTINATION = "<absolute destination root>"
    CUT_MODE    = False          # True → move/cut
    LOG_DIR     = "tools/transfer_logs"   (resolved relative to this script)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
USAGE EXAMPLES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 ── COPY / CUT ──────────────────────────────────────────────────────────────

1. Run with globals only (no CLI args) — simplest usage
   ─────────────────────────────────────────────────────
       python tools/assets_mover.py

2. Copy a single file
   ───────────────────
       python tools/assets_mover.py /data/run42/metrics.csv /backup/run42/

   Result: /backup/run42/metrics.csv

3. Copy a deep directory tree (full hierarchy preserved)
   ──────────────────────────────────────────────────────
       python tools/assets_mover.py /data/results/ /backup/compass/

   Result: /backup/compass/results/experiments/… (original structure intact)

4. Move (cut) a directory tree
   ────────────────────────────
       python tools/assets_mover.py /data/results/ /backup/ --cut

5. Copy with checksum verification
   ─────────────────────────────────
       python tools/assets_mover.py /data/results/ /backup/ --checksum

6. Resume an interrupted copy (skip already-transferred files)
   ─────────────────────────────────────────────────────────────
       python tools/assets_mover.py /data/results/ /backup/ --skip-existing

7. Incremental copy using a previous run's manifest
   ──────────────────────────────────────────────────
       # Run 1: full copy, manifest is written automatically
       python tools/assets_mover.py /data/results/ /backup/

       # Run 2: new files appeared in /data/results/; only copy them
       python tools/assets_mover.py /data/results/ /backup/ \
           --from-manifest tools/transfer_logs/20260426-100533-COPY/manifest.json

8. Force re-copy everything regardless of what's already there
   ─────────────────────────────────────────────────────────────
       python tools/assets_mover.py /data/results/ /backup/ --overwrite

9. Parallel copy with 8 worker threads
   ─────────────────────────────────────
       python tools/assets_mover.py /data/results/ /backup/ --workers 8

10. Run in a tmux session + tail the log from another terminal
    ─────────────────────────────────────────────────────────────
        cd /path/to/compass
        tmux new-session -d -s assets_copy \
            "python tools/assets_mover.py; \
             echo ''; echo '=== Done — press Enter ==='; read"

        # Follow progress (the run_id dir is printed at startup):
        tail -f tools/transfer_logs/<run_id>/progress.txt

        # Attach to see the tqdm bar as well:
        tmux attach -t assets_copy

11. Cut with checksum, custom log-dir, inside tmux
    ─────────────────────────────────────────────────
        tmux new-session -d -s assets_cut \
            "python tools/assets_mover.py /src /dst --cut --checksum \
             --log-dir /tmp/transfer_logs; read"
        tail -f /tmp/transfer_logs/<run_id>/progress.txt

 ── COMPARE ─────────────────────────────────────────────────────────────────

12. Compare this repo's results/ against the remote backup (size only)
    ────────────────────────────────────────────────────────────────────
        python tools/assets_mover.py compare \
            results/ \
            /data-project/marine/compass/results/

        # Inspect the diff report:
        cat tools/transfer_logs/<run_id>/compare_report.json

13. Same comparison but only one level deep (top-level dirs / files)
    ─────────────────────────────────────────────────────────────────
        python tools/assets_mover.py compare \
            results/ \
            /data-project/marine/compass/results/ \
            --depth 1

14. Full recursive comparison with checksum (detect silent bit-rot)
    ────────────────────────────────────────────────────────────────
        python tools/assets_mover.py compare \
            results/ \
            /data-project/marine/compass/results/ \
            --checksum

15. Compare and copy only the differences (no overwrite — safe sync)
    ─────────────────────────────────────────────────────────────────
        python tools/assets_mover.py compare \
            results/ \
            /data-project/marine/compass/results/ \
            --copy-diff

        # Files present in results/ but missing or different in the backup are
        # copied into /data-project/marine/compass/results/ preserving structure.
        # Files already identical are left untouched (no --overwrite).

16. Compare + copy diff with parallel workers, tailing the log
    ─────────────────────────────────────────────────────────────
        tmux new-session -d -s cmp_copy \
            "python tools/assets_mover.py compare \
                results/ \
                /data-project/marine/compass/results/ \
                --copy-diff --workers 4; read"
        tail -f tools/transfer_logs/<run_id>/progress.txt

17. Compare + overwrite mismatches in destination (force replace)
    ──────────────────────────────────────────────────────────────
        python tools/assets_mover.py compare \
            results/ \
            /data-project/marine/compass/results/ \
            --copy-diff --overwrite

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MANIFEST FORMAT  (manifest.json)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    {
      "run_id":      "20260426-100533-COPY",
      "created_at":  "2026-04-26T10:07:16",
      "operation":   "COPY",
      "source":      "/abs/path/to/src",
      "destination": "/abs/path/to/dst",
      "checksum":    false,
      "stats": {
        "total_files":  81754,
        "transferred":  81750,
        "skipped":          4,
        "errors":           0
      },
      "files": [
        {
          "rel_path":   "results/experiments/E1/seed000/metrics.pkl",
          "size_bytes": 12345,
          "md5":        null,
          "transfer_status": "ok",      // "ok" | "error" | "skipped"
          "verify_status":   "ok"       // "ok" | "missing" | "size_mismatch"
                                        //       | "checksum_fail" | "skipped"
        }
      ]
    }

    Statuses for --from-manifest filtering:
      "ok"       → file was transferred and verified; will be SKIPPED on re-run
      "skipped"  → file was skipped (already existed); not re-examined
      "error"    → transfer failed; will be RETRIED on re-run

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COMPARE REPORT FORMAT  (compare_report.json)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    {
      "run_id":      "20260426-120015-COMPARE",
      "created_at":  "2026-04-26T12:00:15",
      "left":        "/abs/path/to/left",
      "right":       "/abs/path/to/right",
      "depth":       0,
      "checksum":    false,
      "stats": {
        "left_total":         1000,
        "right_total":         998,
        "only_in_left":          3,
        "only_in_right":         1,
        "size_mismatch":         2,
        "checksum_mismatch":     0,
        "ok":                  995
      },
      "only_in_left":      ["rel/path/a.pkl", ...],
      "only_in_right":     ["rel/path/b.pkl", ...],
      "size_mismatch":     [{"rel_path": "...", "left_size": N, "right_size": M}, ...],
      "checksum_mismatch": [{"rel_path": "...", "left_md5": "...", "right_md5": "..."}, ...],
      "ok":                ["rel/path/c.pkl", ...]
    }

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TAIL MONITORING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    tail -f tools/transfer_logs/<run_id>/progress.txt   # live
    tail -n 30 tools/transfer_logs/<run_id>/progress.txt  # summary

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXIT CODES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    0   Transfer complete, verification passed (or --no-verify), no errors.
        Compare: directories are identical (or --copy-diff completed cleanly).
    1   One or more transfer errors or verification warnings.
        Compare: differences found (see compare_report.json for details).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from tqdm import tqdm as _tqdm_cls

    _TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TQDM_AVAILABLE = False


# =============================================================================
# GLOBAL DEFAULTS — edit these for no-argument convenience
# =============================================================================
SOURCE: str = "/datahome/gfalouji/repos/autonomous.maritime/navigation/compass/results"
DESTINATION: str = "/data-project/marine/compass"
CUT_MODE: bool = False
# Per-run logs land in LOG_DIR/<run_id>/progress.txt
LOG_DIR: str = str(Path(__file__).parent / "transfer_logs")


# =============================================================================
# TYPES
# =============================================================================
# (abs_path, size_bytes, md5_or_None)
FileRecord = Tuple[Path, int, Optional[str]]

# {rel_path_str: entry_dict} — keyed by the "rel_path" field in manifest.json
ManifestIndex = Dict[str, Dict]


@dataclass
class CompareResult:
    """Structured result of a directory comparison."""

    left: Path
    right: Path
    depth: int
    checksum: bool

    # rel_path strings grouped by outcome
    only_in_left: List[str] = field(default_factory=list)
    only_in_right: List[str] = field(default_factory=list)
    size_mismatch: List[Dict] = field(default_factory=list)    # {rel_path, left_size, right_size}
    checksum_mismatch: List[Dict] = field(default_factory=list)  # {rel_path, left_md5, right_md5}
    ok: List[str] = field(default_factory=list)

    @property
    def has_diff(self) -> bool:
        return bool(self.only_in_left or self.only_in_right or
                    self.size_mismatch or self.checksum_mismatch)

    def diff_rel_paths(self) -> List[str]:
        """All rel_paths that differ (only_in_left + mismatches). Used for --copy-diff."""
        paths = list(self.only_in_left)
        paths += [e["rel_path"] for e in self.size_mismatch]
        paths += [e["rel_path"] for e in self.checksum_mismatch]
        return paths


# =============================================================================
# LOGGING
# =============================================================================
class ProgressLogger:
    """Writes every structured log line to both stdout and a line-buffered file.

    Section headers / summaries go through ``tqdm.write()`` when a tqdm bar
    is active so the bar rendering is not corrupted.  High-frequency per-file
    lines are written to the *file only* via ``log_file_only()`` to keep the
    terminal clean.
    """

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(log_path, "w", buffering=1)  # line-buffered → tail-safe

    def log(self, msg: str = "") -> None:
        """Emit to stdout (tqdm-safe) and to the log file."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}" if msg else ""
        if _TQDM_AVAILABLE:
            _tqdm_cls.write(line)
        else:
            print(line)
        self._fh.write(line + "\n")

    def log_file_only(self, msg: str = "") -> None:
        """Emit to the log file only — for high-frequency per-file lines."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}" if msg else ""
        self._fh.write(line + "\n")

    def separator(self, char: str = "=", width: int = 72) -> None:
        self.log(char * width)

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()


# =============================================================================
# HELPERS
# =============================================================================
def _human_size(n_bytes: int) -> str:
    value = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} PB"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def _scan(root: Path, logger: ProgressLogger) -> Tuple[List[FileRecord], int]:
    """Walk *root* and collect every regular file with its size."""
    logger.log("Scanning source tree ...")
    records: List[FileRecord] = []
    total = 0
    if root.is_file():
        sz = root.stat().st_size
        records.append((root, sz, None))
        total += sz
    else:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                sz = p.stat().st_size
                records.append((p, sz, None))
                total += sz
    logger.log(f"Found {len(records)} file(s)  --  {_human_size(total)} total")
    return records, total


def _scan_index(root: Path, depth: int) -> Dict[str, int]:
    """Walk *root* up to *depth* levels, return {rel_path_str: size_bytes}.

    depth=0 means unlimited.
    """
    index: Dict[str, int] = {}
    root = root.resolve()
    root_depth = len(root.parts)

    if root.is_file():
        index[root.name] = root.stat().st_size
        return index

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if depth > 0 and (len(p.parts) - root_depth) > depth:
            continue
        rel = str(p.relative_to(root))
        try:
            index[rel] = p.stat().st_size
        except OSError:
            pass
    return index


# =============================================================================
# MANIFEST  (public API — importable for use in other scripts)
# =============================================================================
def load_manifest(path: Path) -> ManifestIndex:
    """Load a manifest.json and return a dict keyed by *rel_path*.

    Example
    -------
    ::

        from tools.assets_mover import load_manifest
        idx = load_manifest(Path("tools/transfer_logs/20260426-100533-COPY/manifest.json"))
        if "results/foo.pkl" in idx and idx["results/foo.pkl"]["transfer_status"] == "ok":
            print("already copied")
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {e["rel_path"]: e for e in data.get("files", [])}


def write_manifest(
    path: Path,
    *,
    run_id: str,
    operation: str,
    src: Path,
    dst: Path,
    checksum: bool,
    transferred: List[FileRecord],
    skipped: List[FileRecord],
    errors: List[Tuple[Path, Exception]],
    src_base: Path,
    verify_index: Optional[Dict[str, str]] = None,
) -> None:
    """Write a structured JSON manifest of the transfer run."""
    error_set = {str(p.relative_to(src_base)) for p, _ in errors}

    files = []

    for src_file, size_bytes, md5 in transferred:
        rel = str(src_file.relative_to(src_base))
        t_status = "error" if rel in error_set else "ok"
        v_status = (verify_index or {}).get(rel, "unverified") if t_status == "ok" else "unverified"
        files.append({"rel_path": rel, "size_bytes": size_bytes, "md5": md5,
                      "transfer_status": t_status, "verify_status": v_status})

    for src_file, size_bytes, md5 in skipped:
        rel = str(src_file.relative_to(src_base))
        files.append({"rel_path": rel, "size_bytes": size_bytes, "md5": md5,
                      "transfer_status": "skipped", "verify_status": "skipped"})

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "operation": operation,
        "source": str(src),
        "destination": str(dst),
        "checksum": checksum,
        "stats": {
            "total_files": len(transferred) + len(skipped),
            "transferred": len(transferred) - len(errors),
            "skipped": len(skipped),
            "errors": len(errors),
        },
        "files": files,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)


def write_compare_report(path: Path, result: "CompareResult", run_id: str) -> None:
    """Write a structured JSON compare report."""
    report = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "left": str(result.left),
        "right": str(result.right),
        "depth": result.depth,
        "checksum": result.checksum,
        "stats": {
            "left_total": (len(result.only_in_left) + len(result.size_mismatch) +
                           len(result.checksum_mismatch) + len(result.ok)),
            "right_total": (len(result.only_in_right) + len(result.size_mismatch) +
                            len(result.checksum_mismatch) + len(result.ok)),
            "only_in_left": len(result.only_in_left),
            "only_in_right": len(result.only_in_right),
            "size_mismatch": len(result.size_mismatch),
            "checksum_mismatch": len(result.checksum_mismatch),
            "ok": len(result.ok),
        },
        "only_in_left": result.only_in_left,
        "only_in_right": result.only_in_right,
        "size_mismatch": result.size_mismatch,
        "checksum_mismatch": result.checksum_mismatch,
        "ok": result.ok,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


# =============================================================================
# TRANSFER
# =============================================================================
def transfer(
    src: Path,
    dst_root: Path,
    cut: bool,
    checksum: bool,
    logger: ProgressLogger,
    *,
    skip_existing: bool = False,
    prev_manifest: Optional[ManifestIndex] = None,
    overwrite: bool = False,
    workers: int = 1,
) -> Tuple[List[FileRecord], List[FileRecord], List[Tuple[Path, Exception]]]:
    """Copy or move *src* into *dst_root*, preserving the internal hierarchy.

    Returns
    -------
    transferred, skipped, errors
    """
    logger.separator()
    op_label = "CUT" if cut else "COPY"
    logger.log(f"Operation      : {op_label}")
    logger.log(f"Source         : {src}")
    logger.log(f"Destination    : {dst_root}")
    logger.log(f"Checksum       : {'yes (MD5)' if checksum else 'no (size only)'}")
    logger.log(f"Skip-existing  : {skip_existing}")
    logger.log(f"From-manifest  : {'yes' if prev_manifest is not None else 'no'}")
    logger.log(f"Overwrite      : {overwrite}")
    logger.log(f"Workers        : {workers}")
    logger.separator()

    records, total_bytes = _scan(src, logger)
    n_total = len(records)
    if n_total == 0:
        logger.log("WARNING: source is empty -- nothing to transfer.")
        logger.separator()
        return [], [], []

    dst_root.mkdir(parents=True, exist_ok=True)
    src_base = src.parent

    skip_set: set = set()
    if not overwrite:
        for src_file, scanned_size, _ in records:
            rel_str = str(src_file.relative_to(src_base))
            if prev_manifest is not None:
                entry = prev_manifest.get(rel_str)
                if entry and entry.get("transfer_status") == "ok" and entry.get("size_bytes") == scanned_size:
                    skip_set.add(rel_str)
                    continue
            if skip_existing:
                dst_file = dst_root / src_file.relative_to(src_base)
                if dst_file.exists() and dst_file.stat().st_size == scanned_size:
                    skip_set.add(rel_str)

    to_transfer = [(p, sz, md5) for p, sz, md5 in records
                   if str(p.relative_to(src_base)) not in skip_set]
    skipped_records = [(p, sz, md5) for p, sz, md5 in records
                       if str(p.relative_to(src_base)) in skip_set]

    n_to_transfer = len(to_transfer)
    logger.separator("-")
    logger.log(
        f"Transfer plan  : {n_to_transfer} file(s) to transfer, "
        f"{len(skip_set)} to skip  (total {n_total})"
    )
    logger.separator("-")

    start_time = time.monotonic()
    transferred_bytes = 0
    transferred: List[FileRecord] = []
    errors: List[Tuple[Path, Exception]] = []
    lock = threading.Lock()

    bar = (
        _tqdm_cls(
            total=n_to_transfer,
            desc=op_label,
            unit="file",
            smoothing=0.1,
            mininterval=0.5,
            dynamic_ncols=True,
            file=sys.stderr,
            disable=not sys.stderr.isatty(),
            leave=True,
        )
        if _TQDM_AVAILABLE
        else None
    )

    def _do_one(rec: FileRecord) -> Tuple[FileRecord, Optional[Exception]]:
        src_file, scanned_size, _ = rec
        rel = src_file.relative_to(src_base)
        dst_file = dst_root / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        src_md5: Optional[str] = None
        try:
            if checksum and not cut:
                src_md5 = _md5(src_file)
            if cut:
                shutil.move(str(src_file), str(dst_file))
            else:
                shutil.copy2(str(src_file), str(dst_file))
            return (src_file, scanned_size, src_md5), None
        except Exception as exc:
            return (src_file, scanned_size, None), exc

    try:
        if workers <= 1:
            digits = len(str(n_to_transfer))
            for idx, rec in enumerate(to_transfer, 1):
                src_file, scanned_size, _ = rec
                rel = src_file.relative_to(src_base)

                elapsed = time.monotonic() - start_time
                speed = transferred_bytes / elapsed if elapsed > 0 else 0
                remaining = (total_bytes - transferred_bytes) / speed if speed > 0 else 0
                eta = str(timedelta(seconds=int(remaining))) if speed > 0 else "--:--:--"
                vol_done = _human_size(transferred_bytes)
                vol_total = _human_size(total_bytes)
                speed_str = f"{_human_size(int(speed))}/s" if speed > 0 else "--"

                logger.log_file_only(
                    f"[{idx:{digits}}/{n_to_transfer}] {transferred_bytes / max(total_bytes, 1) * 100:5.1f}%  "
                    f"{vol_done}/{vol_total}  {speed_str}  ETA {eta}  ->  {rel}"
                )
                if bar is not None:
                    bar.set_postfix_str(
                        f"{vol_done}/{vol_total}  {speed_str}  ETA {eta}",
                        refresh=False,
                    )

                result_rec, exc = _do_one(rec)
                if exc is not None:
                    errors.append((src_file, exc))
                    logger.log(f"  !! ERROR transferring {rel}: {exc}")
                else:
                    transferred_bytes += scanned_size
                transferred.append(result_rec)

                if bar is not None:
                    bar.update(1)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_do_one, rec): rec for rec in to_transfer}
                for fut in concurrent.futures.as_completed(futures):
                    result_rec, exc = fut.result()
                    src_file, scanned_size, _ = futures[fut]
                    rel = src_file.relative_to(src_base)
                    with lock:
                        if exc is not None:
                            errors.append((src_file, exc))
                            logger.log(f"  !! ERROR transferring {rel}: {exc}")
                        else:
                            transferred_bytes += scanned_size
                        transferred.append(result_rec)
                        logger.log_file_only(f"[done] {rel}")
                        if bar is not None:
                            bar.update(1)
    finally:
        if bar is not None:
            bar.close()

    elapsed_total = time.monotonic() - start_time
    logger.separator("-")
    logger.log("TRANSFER SUMMARY")
    logger.log(f"  Elapsed      : {timedelta(seconds=int(elapsed_total))}")
    logger.log(f"  Transferred  : {len(transferred) - len(errors)} / {n_to_transfer}")
    logger.log(f"  Skipped      : {len(skipped_records)}")
    logger.log(f"  Volume       : {_human_size(transferred_bytes)}")
    if errors:
        logger.log(f"  Errors       : {len(errors)}")
        for err_path, err_exc in errors:
            logger.log(f"    x {err_path.relative_to(src_base)}  --  {err_exc}")
    else:
        logger.log("  Errors       : none")
    logger.separator()

    return transferred, skipped_records, errors


# =============================================================================
# SWEEP VERIFICATION
# =============================================================================
def verify(
    src: Path,
    dst_root: Path,
    cut: bool,
    transferred: List[FileRecord],
    checksum: bool,
    logger: ProgressLogger,
) -> Tuple[bool, Dict[str, str]]:
    """Sweep-compare every transferred file against the destination."""
    logger.log("SWEEP VERIFICATION")
    logger.separator("-")

    if not transferred:
        logger.log("  Nothing to verify (all files were skipped or list is empty).")
        logger.separator("-")
        logger.log("  Verdict : OK  N/A")
        logger.separator()
        return True, {}

    src_base = src.parent
    n_total = len(transferred)

    missing_dst: List[Path] = []
    size_mismatch: List[Tuple[Path, int, int]] = []
    checksum_fail: List[Path] = []
    leftover_src: List[Path] = []
    verify_index: Dict[str, str] = {}
    ok_count = 0

    verify_bar = (
        _tqdm_cls(
            total=n_total,
            desc="verify",
            unit="file",
            smoothing=0.1,
            mininterval=0.5,
            dynamic_ncols=True,
            file=sys.stderr,
            disable=not sys.stderr.isatty(),
            leave=True,
        )
        if _TQDM_AVAILABLE
        else None
    )

    try:
        for src_file, scanned_size, recorded_md5 in transferred:
            rel = src_file.relative_to(src_base)
            rel_str = str(rel)
            dst_file = dst_root / rel

            if not dst_file.exists():
                missing_dst.append(rel)
                verify_index[rel_str] = "missing"
                if verify_bar is not None:
                    verify_bar.update(1)
                continue

            dst_size = dst_file.stat().st_size
            if dst_size != scanned_size:
                size_mismatch.append((rel, scanned_size, dst_size))
                verify_index[rel_str] = "size_mismatch"
                if verify_bar is not None:
                    verify_bar.update(1)
                continue

            if checksum:
                dst_md5 = _md5(dst_file)
                if cut:
                    if recorded_md5 is not None and recorded_md5 != dst_md5:
                        checksum_fail.append(rel)
                        verify_index[rel_str] = "checksum_fail"
                        if verify_bar is not None:
                            verify_bar.update(1)
                        continue
                else:
                    if src_file.exists() and _md5(src_file) != dst_md5:
                        checksum_fail.append(rel)
                        verify_index[rel_str] = "checksum_fail"
                        if verify_bar is not None:
                            verify_bar.update(1)
                        continue

            verify_index[rel_str] = "ok"
            ok_count += 1
            if verify_bar is not None:
                verify_bar.update(1)

    finally:
        if verify_bar is not None:
            verify_bar.close()

    if cut:
        for src_file, _, _ in transferred:
            if src_file.exists():
                leftover_src.append(src_file)
                verify_index[str(src_file.relative_to(src_base))] = "leftover"

    logger.log(f"  Total files checked : {n_total}")
    logger.log(f"  Verified OK         : {ok_count}")

    if missing_dst:
        logger.log(f"  Missing in destination ({len(missing_dst)}):")
        for p in missing_dst:
            logger.log(f"    x {p}")

    if size_mismatch:
        logger.log(f"  Size mismatch ({len(size_mismatch)}):")
        for p, expected, actual in size_mismatch:
            logger.log(f"    x {p}  expected={_human_size(expected)}  actual={_human_size(actual)}")

    if checksum_fail:
        logger.log(f"  Checksum mismatch ({len(checksum_fail)}):")
        for p in checksum_fail:
            logger.log(f"    x {p}")

    if leftover_src:
        logger.log(f"  Source files still present after cut ({len(leftover_src)}) -- NOT removed:")
        for p in leftover_src:
            logger.log(f"    x {p}")

    all_ok = not (missing_dst or size_mismatch or checksum_fail or leftover_src)
    logger.separator("-")
    if all_ok:
        logger.log("  Verdict : OK  ALL OK -- transfer verified successfully.")
    else:
        logger.log("  Verdict : WARN  WARNINGS detected -- review items above.")
    logger.separator()
    return all_ok, verify_index


# =============================================================================
# COMPARE
# =============================================================================
def compare(
    left: Path,
    right: Path,
    depth: int,
    checksum: bool,
    logger: ProgressLogger,
) -> CompareResult:
    """Compare two directories and return a :class:`CompareResult`.

    Parameters
    ----------
    left / right:
        Directories to compare.  Relative paths from *left* are used as keys.
    depth:
        How many directory levels to descend.  0 = unlimited.
    checksum:
        When True, compute MD5 for files with identical sizes to detect
        silent corruption.
    """
    result = CompareResult(left=left, right=right, depth=depth, checksum=checksum)

    logger.separator()
    logger.log("COMPARE")
    logger.log(f"  Left     : {left}")
    logger.log(f"  Right    : {right}")
    logger.log(f"  Depth    : {'unlimited' if depth == 0 else depth}")
    logger.log(f"  Checksum : {'yes (MD5)' if checksum else 'no (size only)'}")
    logger.separator("-")

    logger.log("Scanning left ...")
    left_idx = _scan_index(left, depth)
    logger.log(f"  {len(left_idx)} file(s) in left")

    logger.log("Scanning right ...")
    right_idx = _scan_index(right, depth)
    logger.log(f"  {len(right_idx)} file(s) in right")
    logger.separator("-")

    left_keys = set(left_idx)
    right_keys = set(right_idx)

    result.only_in_left = sorted(left_keys - right_keys)
    result.only_in_right = sorted(right_keys - left_keys)
    common = sorted(left_keys & right_keys)

    n_common = len(common)
    bar = (
        _tqdm_cls(
            total=n_common,
            desc="compare",
            unit="file",
            smoothing=0.1,
            mininterval=0.5,
            dynamic_ncols=True,
            file=sys.stderr,
            disable=not sys.stderr.isatty(),
            leave=True,
        )
        if _TQDM_AVAILABLE and n_common > 0
        else None
    )

    try:
        for rel_str in common:
            l_size = left_idx[rel_str]
            r_size = right_idx[rel_str]

            if l_size != r_size:
                result.size_mismatch.append(
                    {"rel_path": rel_str, "left_size": l_size, "right_size": r_size}
                )
            elif checksum:
                l_md5 = _md5(left.resolve() / rel_str)
                r_md5 = _md5(right.resolve() / rel_str)
                if l_md5 != r_md5:
                    result.checksum_mismatch.append(
                        {"rel_path": rel_str, "left_md5": l_md5, "right_md5": r_md5}
                    )
                else:
                    result.ok.append(rel_str)
            else:
                result.ok.append(rel_str)

            if bar is not None:
                bar.update(1)
    finally:
        if bar is not None:
            bar.close()

    logger.separator("-")
    logger.log("COMPARE SUMMARY")
    logger.log(f"  Only in left         : {len(result.only_in_left)}")
    logger.log(f"  Only in right        : {len(result.only_in_right)}")
    logger.log(f"  Size mismatch        : {len(result.size_mismatch)}")
    logger.log(f"  Checksum mismatch    : {len(result.checksum_mismatch)}")
    logger.log(f"  Identical            : {len(result.ok)}")
    logger.separator("-")

    if result.only_in_left:
        logger.log(f"  Files only in LEFT ({len(result.only_in_left)}):")
        for p in result.only_in_left[:20]:
            logger.log(f"    + {p}")
        if len(result.only_in_left) > 20:
            logger.log(f"    ... and {len(result.only_in_left) - 20} more (see report)")

    if result.only_in_right:
        logger.log(f"  Files only in RIGHT ({len(result.only_in_right)}):")
        for p in result.only_in_right[:20]:
            logger.log(f"    - {p}")
        if len(result.only_in_right) > 20:
            logger.log(f"    ... and {len(result.only_in_right) - 20} more (see report)")

    if result.size_mismatch:
        logger.log(f"  Size mismatches ({len(result.size_mismatch)}):")
        for e in result.size_mismatch[:10]:
            logger.log(
                f"    ~ {e['rel_path']}  "
                f"left={_human_size(e['left_size'])}  right={_human_size(e['right_size'])}"
            )
        if len(result.size_mismatch) > 10:
            logger.log(f"    ... and {len(result.size_mismatch) - 10} more (see report)")

    if result.checksum_mismatch:
        logger.log(f"  Checksum mismatches ({len(result.checksum_mismatch)}):")
        for e in result.checksum_mismatch[:10]:
            logger.log(f"    ~ {e['rel_path']}")
        if len(result.checksum_mismatch) > 10:
            logger.log(f"    ... and {len(result.checksum_mismatch) - 10} more (see report)")

    if not result.has_diff:
        logger.log("  Verdict : OK  Directories are IDENTICAL.")
    else:
        total_diff = (len(result.only_in_left) + len(result.size_mismatch) +
                      len(result.checksum_mismatch))
        logger.log(f"  Verdict : DIFF  {total_diff} difference(s) found.")
    logger.separator()

    return result


def _copy_diff(
    result: CompareResult,
    cut: bool,
    overwrite: bool,
    workers: int,
    logger: ProgressLogger,
) -> Tuple[int, int, int]:
    """Copy (or cut) the diff files from left to right.

    Transfers only_in_left + size/checksum mismatches.
    Identical files (result.ok) are never touched.

    Returns (transferred_count, skipped_count, error_count).
    """
    op_label = "CUT-DIFF" if cut else "COPY-DIFF"
    diff_paths = result.diff_rel_paths()

    logger.separator()
    logger.log(f"{op_label}  --  {len(diff_paths)} file(s) to transfer")
    logger.log(f"  From      : {result.left}")
    logger.log(f"  To        : {result.right}")
    logger.log(f"  Overwrite : {overwrite}")
    logger.log(f"  Workers   : {workers}")
    logger.separator("-")

    if not diff_paths:
        logger.log("  Nothing to do -- no differences found.")
        logger.separator()
        return 0, 0, 0

    n_total = len(diff_paths)
    transferred_count = 0
    skipped_count = 0
    error_count = 0
    lock = threading.Lock()

    bar = (
        _tqdm_cls(
            total=n_total,
            desc=op_label,
            unit="file",
            smoothing=0.1,
            mininterval=0.5,
            dynamic_ncols=True,
            file=sys.stderr,
            disable=not sys.stderr.isatty(),
            leave=True,
        )
        if _TQDM_AVAILABLE
        else None
    )

    def _do(rel_str: str) -> Tuple[str, str]:
        src_file = result.left.resolve() / rel_str
        dst_file = result.right.resolve() / rel_str

        if not src_file.exists():
            return rel_str, "error:source missing"

        if not overwrite and dst_file.exists():
            try:
                if dst_file.stat().st_size == src_file.stat().st_size:
                    return rel_str, "skip"
            except OSError:
                pass

        dst_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            if cut:
                shutil.move(str(src_file), str(dst_file))
            else:
                shutil.copy2(str(src_file), str(dst_file))
            return rel_str, "ok"
        except Exception as exc:
            return rel_str, f"error:{exc}"

    try:
        if workers <= 1:
            for rel_str in diff_paths:
                _, status = _do(rel_str)
                with lock:
                    if status == "ok":
                        transferred_count += 1
                        logger.log_file_only(f"[ok]   {rel_str}")
                    elif status == "skip":
                        skipped_count += 1
                        logger.log_file_only(f"[skip] {rel_str}")
                    else:
                        error_count += 1
                        logger.log(f"  !! ERROR {status}  {rel_str}")
                    if bar is not None:
                        bar.update(1)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_do, rel_str): rel_str for rel_str in diff_paths}
                for fut in concurrent.futures.as_completed(futures):
                    rel_str, status = fut.result()
                    with lock:
                        if status == "ok":
                            transferred_count += 1
                            logger.log_file_only(f"[ok]   {rel_str}")
                        elif status == "skip":
                            skipped_count += 1
                            logger.log_file_only(f"[skip] {rel_str}")
                        else:
                            error_count += 1
                            logger.log(f"  !! ERROR {status}  {rel_str}")
                        if bar is not None:
                            bar.update(1)
    finally:
        if bar is not None:
            bar.close()

    logger.separator("-")
    logger.log(f"{op_label} COMPLETE")
    logger.log(f"  Transferred : {transferred_count}")
    logger.log(f"  Skipped     : {skipped_count}")
    logger.log(f"  Errors      : {error_count}")
    logger.separator()

    return transferred_count, skipped_count, error_count


# =============================================================================
# MAIN
# =============================================================================
def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--log-dir", default=LOG_DIR, metavar="DIR",
                   help=f"Parent dir for per-run log directories (default: {LOG_DIR})")
    p.add_argument("--run-id", default=None, metavar="ID",
                   help="Override the auto-generated run identifier.")


def main() -> None:
    root_parser = argparse.ArgumentParser(
        prog="assets_mover.py",
        description=(
            "Flexible file/directory transfer and comparison utility.\n"
            "Subcommands: copy (default), compare.\n"
            "Run without a subcommand for backward-compatible copy mode."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = root_parser.add_subparsers(dest="subcommand")

    # -- copy subcommand (also the implicit default) ---------------------------
    copy_parser = subparsers.add_parser(
        "copy",
        help="Copy or move files/directories (default mode).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    copy_parser.add_argument("source", nargs="?", default=SOURCE)
    copy_parser.add_argument("destination", nargs="?", default=DESTINATION)
    copy_parser.add_argument("--cut", action="store_true", default=CUT_MODE)
    copy_parser.add_argument("--skip-existing", action="store_true")
    copy_parser.add_argument("--from-manifest", metavar="FILE")
    copy_parser.add_argument("--overwrite", action="store_true")
    copy_parser.add_argument("--checksum", action="store_true")
    copy_parser.add_argument("--no-verify", action="store_true")
    copy_parser.add_argument("--no-manifest", action="store_true")
    copy_parser.add_argument("--workers", type=int, default=1, metavar="N")
    _add_common_args(copy_parser)

    # -- compare subcommand ----------------------------------------------------
    cmp_parser = subparsers.add_parser(
        "compare",
        help="Compare two directories and optionally copy/cut the differences.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cmp_parser.add_argument("left", help="Left (source) directory.")
    cmp_parser.add_argument("right", help="Right (destination) directory.")
    cmp_parser.add_argument("--depth", type=int, default=0, metavar="N",
                            help="Max directory depth to compare (0 = unlimited).")
    cmp_parser.add_argument("--checksum", action="store_true",
                            help="Use MD5 for same-size files.")
    cmp_parser.add_argument("--copy-diff", action="store_true",
                            help="Copy files only-in-left and mismatches to right.")
    cmp_parser.add_argument("--cut-diff", action="store_true",
                            help="Move (cut) files only-in-left and mismatches to right.")
    cmp_parser.add_argument("--overwrite", action="store_true",
                            help="Overwrite files at right when copying/cutting diff.")
    cmp_parser.add_argument("--workers", type=int, default=1, metavar="N",
                            help="Parallel workers for --copy-diff / --cut-diff.")
    cmp_parser.add_argument("--no-report", action="store_true",
                            help="Do not write compare_report.json.")
    _add_common_args(cmp_parser)

    # Detect bare invocation (no subcommand -> default to copy)
    argv = sys.argv[1:]
    known_subcommands = {"copy", "compare"}
    if argv and argv[0] not in known_subcommands and not argv[0].startswith("-"):
        argv = ["copy"] + argv
    elif not argv:
        argv = ["copy"]

    args = root_parser.parse_args(argv)

    # =========================================================================
    # COPY / CUT path
    # =========================================================================
    if args.subcommand == "copy":
        src = Path(args.source).expanduser().resolve()
        dst = Path(args.destination).expanduser().resolve()
        op_label = "CUT" if args.cut else "COPY"

        run_id = args.run_id or f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{op_label}"
        run_dir = Path(args.log_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "progress.txt"
        manifest_path = run_dir / "manifest.json"

        logger = ProgressLogger(log_path)
        logger.separator()
        logger.log(f"assets_mover.py  --  run_id: {run_id}")
        logger.log(f"Started at  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"Run dir     : {run_dir}")
        logger.log(f"Tail log    : tail -f {log_path}")
        logger.separator()

        if not src.exists():
            logger.log(f"FATAL: source path does not exist: {src}")
            logger.separator()
            logger.close()
            sys.exit(1)

        prev_manifest: Optional[ManifestIndex] = None
        if args.from_manifest:
            fm_path = Path(args.from_manifest).expanduser().resolve()
            if not fm_path.exists():
                logger.log(f"FATAL: --from-manifest path does not exist: {fm_path}")
                logger.close()
                sys.exit(1)
            prev_manifest = load_manifest(fm_path)
            ok_count = sum(1 for e in prev_manifest.values() if e.get("transfer_status") == "ok")
            logger.log(f"Loaded manifest: {fm_path}  ({len(prev_manifest)} entries, {ok_count} ok)")

        transferred, skipped, errors = transfer(
            src, dst, args.cut, args.checksum, logger,
            skip_existing=args.skip_existing,
            prev_manifest=prev_manifest,
            overwrite=args.overwrite,
            workers=args.workers,
        )
        src_base = src.parent

        verify_index: Optional[Dict[str, str]] = None
        if not args.no_verify and transferred:
            all_ok, verify_index = verify(src, dst, args.cut, transferred, args.checksum, logger)
        else:
            all_ok = len(errors) == 0

        if not args.no_manifest:
            write_manifest(
                manifest_path,
                run_id=run_id,
                operation=op_label,
                src=src,
                dst=dst,
                checksum=args.checksum,
                transferred=transferred,
                skipped=skipped,
                errors=errors,
                src_base=src_base,
                verify_index=verify_index,
            )
            logger.log(f"Manifest written : {manifest_path}")

        if all_ok and not errors:
            final_status = "SUCCESS -- transfer complete and verified."
        elif not errors and not all_ok:
            final_status = "COMPLETED WITH VERIFICATION WARNINGS -- see log."
        elif errors and all_ok:
            final_status = "COMPLETED WITH TRANSFER ERRORS -- see log."
        else:
            final_status = "COMPLETED WITH ERRORS AND WARNINGS -- see log."

        logger.separator()
        logger.log(f"FINAL STATUS : {final_status}")
        logger.separator()
        logger.log(f"assets_mover.py  --  finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.separator()
        logger.close()

        sys.exit(0 if (all_ok and not errors) else 1)

    # =========================================================================
    # COMPARE path
    # =========================================================================
    elif args.subcommand == "compare":
        left = Path(args.left).expanduser().resolve()
        right = Path(args.right).expanduser().resolve()

        run_id = args.run_id or f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-COMPARE"
        run_dir = Path(args.log_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "progress.txt"
        report_path = run_dir / "compare_report.json"

        logger = ProgressLogger(log_path)
        logger.separator()
        logger.log(f"assets_mover.py  --  run_id: {run_id}")
        logger.log(f"Started at  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"Run dir     : {run_dir}")
        logger.log(f"Tail log    : tail -f {log_path}")
        logger.separator()

        for p, label in ((left, "left"), (right, "right")):
            if not p.exists():
                logger.log(f"FATAL: {label} path does not exist: {p}")
                logger.separator()
                logger.close()
                sys.exit(1)

        cmp_result = compare(left, right, args.depth, args.checksum, logger)

        if not args.no_report:
            write_compare_report(report_path, cmp_result, run_id)
            logger.log(f"Compare report   : {report_path}")

        # Optional copy / cut of diff
        if (args.copy_diff or args.cut_diff) and cmp_result.has_diff:
            t_count, s_count, e_count = _copy_diff(
                cmp_result, cut=args.cut_diff, overwrite=args.overwrite,
                workers=args.workers, logger=logger,
            )
            all_ok = e_count == 0
        else:
            all_ok = not cmp_result.has_diff

        if not cmp_result.has_diff:
            final_status = "IDENTICAL -- no differences found."
        elif not (args.copy_diff or args.cut_diff):
            total_diff = (len(cmp_result.only_in_left) + len(cmp_result.size_mismatch) +
                          len(cmp_result.checksum_mismatch))
            final_status = (
                f"DIFFERENCES FOUND -- {total_diff} file(s) differ.  "
                "Use --copy-diff to sync them.  See compare_report.json."
            )
            all_ok = False
        elif all_ok:
            final_status = "COMPARE + COPY-DIFF SUCCESS -- all differences transferred."
        else:
            final_status = "COMPARE + COPY-DIFF COMPLETED WITH ERRORS -- see log."

        logger.separator()
        logger.log(f"FINAL STATUS : {final_status}")
        logger.separator()
        logger.log(f"assets_mover.py  --  finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.separator()
        logger.close()

        sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
