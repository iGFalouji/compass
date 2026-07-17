# assets_mover.py — User Manual & Cheatsheet

A self-contained Python utility for transferring, verifying, and comparing experiment assets.
Lives in `tools/` so it is version-controlled alongside the code.

---

## Table of Contents

1. [Quick-start](#1-quick-start)
2. [Concepts](#2-concepts)
3. [Synopsis](#3-synopsis)
4. [Copy / Cut](#4-copy--cut)
   - [Options reference](#copy--cut-options)
   - [Examples](#copy--cut-examples)
5. [Compare](#5-compare)
   - [Options reference](#compare-options)
   - [Examples](#compare-examples)
6. [Monitoring: tail & tmux](#6-monitoring-tail--tmux)
7. [Log directory layout](#7-log-directory-layout)
8. [Manifest format](#8-manifest-format-manifestjson)
9. [Compare-report format](#9-compare-report-format-compare_reportjson)
10. [Exit codes](#10-exit-codes)
11. [Global defaults](#11-global-defaults)
12. [Recipes](#12-recipes)

---

## 1. Quick-start

```bash
cd /datahome/gfalouji/repos/autonomous.maritime/navigation/compass

# Copy the default SOURCE → DESTINATION (globals set in the script)
.venv/bin/python tools/assets_mover.py

# Copy an explicit source tree to a backup location
.venv/bin/python tools/assets_mover.py results/ /data-project/marine/compass/results/

# Compare two directories and report differences
.venv/bin/python tools/assets_mover.py compare results/ /data-project/marine/compass/results/

# Compare and copy only the new/changed files (safe sync, no overwrite)
.venv/bin/python tools/assets_mover.py compare results/ /data-project/marine/compass/results/ --copy-diff
```

---

## 2. Concepts

| Term | Meaning |
|---|---|
| **run** | One invocation of the script; produces a timestamped sub-directory under `tools/transfer_logs/`. |
| **run_id** | Auto-generated identifier: `YYYYMMDD-HHMMSS-COPY`, `-CUT`, or `-COMPARE`. Override with `--run-id`. |
| **manifest** | `manifest.json` written after every copy/cut run — lists every file with its transfer and verify status. |
| **compare report** | `compare_report.json` written after every compare run — lists only-in-left, only-in-right, size/checksum mismatches, and identical files. |
| **diff** | Files that are in LEFT but not in RIGHT, or exist in both but with different sizes/checksums. |
| **copy-diff** | After a compare, copy the diff files from LEFT → RIGHT preserving directory structure. |
| **incremental** | Use a previous manifest to skip files already verified as transferred (`--from-manifest`). |

---

## 3. Synopsis

```
# Default (implicit copy subcommand)
python tools/assets_mover.py [SOURCE] [DESTINATION] [OPTIONS]

# Explicit copy subcommand
python tools/assets_mover.py copy [SOURCE] [DESTINATION] [OPTIONS]

# Compare subcommand
python tools/assets_mover.py compare LEFT RIGHT [OPTIONS]
```

`SOURCE` and `DESTINATION` default to the globals hardcoded at the top of the script.

---

## 4. Copy / Cut

### Copy / Cut Options

| Flag | Default | Description |
|---|---|---|
| `SOURCE` _(positional)_ | global `SOURCE` | Source file or directory. |
| `DESTINATION` _(positional)_ | global `DESTINATION` | Destination root. Hierarchy is preserved under it. |
| `--cut` | `False` | **Move** (delete source) instead of copy. |
| `--skip-existing` | `False` | Skip a file if the destination already exists with the same size. Useful for **resuming**. |
| `--from-manifest FILE` | — | **Incremental mode.** Load a previous `manifest.json`; skip every file already recorded as `"ok"`. |
| `--overwrite` | `False` | Re-copy everything, ignoring `--skip-existing` and `--from-manifest`. |
| `--checksum` | `False` | Verify with MD5 in addition to size. Slower, detects silent corruption. |
| `--no-verify` | `False` | Skip the post-transfer sweep. |
| `--no-manifest` | `False` | Do not write `manifest.json`. |
| `--workers N` | `1` | Parallel transfer threads. Useful for high-latency shares. |
| `--log-dir DIR` | `tools/transfer_logs/` | Parent directory for per-run log sub-directories. |
| `--run-id ID` | auto | Override the auto-generated run identifier. |

### Copy / Cut Examples

```bash
# 1. Run with global defaults (no args)
python tools/assets_mover.py

# 2. Copy a single file
python tools/assets_mover.py /data/run42/metrics.csv /backup/run42/
# → /backup/run42/metrics.csv

# 3. Copy a directory tree (hierarchy preserved)
python tools/assets_mover.py /data/results/ /backup/compass/
# → /backup/compass/results/experiments/…

# 4. Move (cut) a directory tree
python tools/assets_mover.py /data/results/ /backup/ --cut

# 5. Copy with MD5 checksum verification
python tools/assets_mover.py /data/results/ /backup/ --checksum

# 6. Resume an interrupted copy
python tools/assets_mover.py /data/results/ /backup/ --skip-existing

# 7. Incremental copy — only copy new files since the last run
#    (Run 1 already created the manifest automatically)
python tools/assets_mover.py /data/results/ /backup/ \
    --from-manifest tools/transfer_logs/20260426-100533-COPY/manifest.json

# 8. Force re-copy everything
python tools/assets_mover.py /data/results/ /backup/ --overwrite

# 9. Parallel copy with 8 threads
python tools/assets_mover.py /data/results/ /backup/ --workers 8

# 10. Copy without writing a manifest (lightweight one-shot)
python tools/assets_mover.py /data/results/ /backup/ --no-manifest --no-verify

# 11. Custom log directory
python tools/assets_mover.py /data/results/ /backup/ --log-dir /tmp/transfer_logs

# 12. Named run (readable in ls output)
python tools/assets_mover.py /data/results/ /backup/ --run-id final-backup-2026
```

---

## 5. Compare

Scans both directories, groups every file into one of five buckets:

| Bucket | Meaning |
|---|---|
| `only_in_left` | Present in LEFT, missing in RIGHT |
| `only_in_right` | Present in RIGHT, missing in LEFT |
| `size_mismatch` | Same path, different byte sizes |
| `checksum_mismatch` | Same path, same size, different MD5 _(only when `--checksum`)_ |
| `ok` | Identical |

### Compare Options

| Flag | Default | Description |
|---|---|---|
| `LEFT` _(positional)_ | — | Reference / source directory. |
| `RIGHT` _(positional)_ | — | Target / backup directory. |
| `--depth N` | `0` (unlimited) | Limit scan depth. `1` = top-level only, `2` = one level deep, etc. |
| `--checksum` | `False` | Compute MD5 for same-size files (detect silent bit-rot). |
| `--copy-diff` | `False` | Copy `only_in_left` + mismatches from LEFT → RIGHT after comparing. |
| `--cut-diff` | `False` | Like `--copy-diff` but **moves** (deletes source). |
| `--overwrite` | `False` | With `--copy-diff` / `--cut-diff`: replace files that already exist in RIGHT. |
| `--workers N` | `1` | Parallel workers for the copy/cut step. |
| `--no-report` | `False` | Do not write `compare_report.json`. |
| `--log-dir DIR` | `tools/transfer_logs/` | Parent dir for per-run log sub-directory. |
| `--run-id ID` | auto | Override the auto-generated run identifier. |

### Compare Examples

```bash
# 13. Compare repo results/ vs remote backup (size only, full depth)
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/

# Inspect the report:
cat tools/transfer_logs/<run_id>/compare_report.json

# 14. Shallow comparison — top-level files/dirs only
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/ \
    --depth 1

# 15. Deep recursive comparison with MD5 checksums
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/ \
    --checksum

# 16. Compare and copy differences — safe sync (no overwrite)
#     Only files missing or changed in the backup are transferred.
#     Files already identical are untouched.
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/ \
    --copy-diff

# 17. Compare and copy differences — overwrite mismatches
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/ \
    --copy-diff --overwrite

# 18. Compare and move differences (cut from source after copying)
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/ \
    --cut-diff

# 19. Compare + copy-diff with 4 parallel workers
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/ \
    --copy-diff --workers 4

# 20. Compare with depth=2 then copy diff with checksum verification
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/ \
    --depth 2 --checksum --copy-diff

# 21. Compare but skip the JSON report
python tools/assets_mover.py compare \
    results/ \
    /data-project/marine/compass/results/ \
    --no-report
```

---

## 6. Monitoring: tail & tmux

### Tail the log in real time

```bash
# The run_id is printed at startup — grab it and tail:
tail -f tools/transfer_logs/<run_id>/progress.txt

# Print the last 30 lines (summary after a run):
tail -n 30 tools/transfer_logs/<run_id>/progress.txt

# Show only the summary section:
grep -E "SUMMARY|Verdict|Elapsed|Transferred|Errors|FINAL" \
    tools/transfer_logs/<run_id>/progress.txt
```

### Find the latest run_id automatically

```bash
# Latest run of any kind:
ls -t tools/transfer_logs/ | head -1

# Latest COPY run:
ls -t tools/transfer_logs/ | grep COPY | head -1

# Latest COMPARE run:
ls -t tools/transfer_logs/ | grep COMPARE | head -1

# Tail the latest run:
tail -f tools/transfer_logs/$(ls -t tools/transfer_logs/ | head -1)/progress.txt
```

### Run in a detached tmux session

```bash
# Start a background copy session
tmux new-session -d -s assets_copy \
    "cd /datahome/gfalouji/repos/autonomous.maritime/navigation/compass && \
     .venv/bin/python tools/assets_mover.py; \
     echo '=== Done — press Enter ==='; read"

# Attach to see the tqdm progress bar:
tmux attach -t assets_copy

# Detach without killing the job:
# Ctrl-b  d

# Kill the session when done:
tmux kill-session -t assets_copy
```

### Run a compare + copy-diff in tmux and tail from another terminal

```bash
# Terminal 1 — start the job
tmux new-session -d -s cmp_sync \
    "cd /datahome/gfalouji/repos/autonomous.maritime/navigation/compass && \
     .venv/bin/python tools/assets_mover.py compare \
         results/ \
         /data-project/marine/compass/results/ \
         --copy-diff --workers 4; \
     echo '=== Done ==='; read"

# Terminal 2 — monitor the log (run_id printed in the first few lines)
RUN=$(ls -t tools/transfer_logs/ | grep COMPARE | head -1)
tail -f tools/transfer_logs/$RUN/progress.txt

# Terminal 2 — attach to see the tqdm bar too
tmux attach -t cmp_sync
```

### List all past runs

```bash
ls -lhrt tools/transfer_logs/
# YYYYMMDD-HHMMSS-COPY, -CUT, or -COMPARE
```

---

## 7. Log Directory Layout

```
tools/
  assets_mover.py
  transfer_logs/
    20260426-100533-COPY/          ← copy / cut run
      progress.txt                 ← line-buffered; tail-safe
      manifest.json                ← full file-level transfer record
    20260426-120015-COMPARE/       ← compare run
      progress.txt
      compare_report.json          ← diff buckets + stats
```

Every run writes `progress.txt`. Copy/cut runs additionally write `manifest.json`. Compare runs write `compare_report.json`.

---

## 8. Manifest Format (`manifest.json`)

Written after every copy/cut run.

```json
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
      "rel_path":        "experiments/E1/seed000/metrics.pkl",
      "size_bytes":      12345,
      "md5":             null,
      "transfer_status": "ok",
      "verify_status":   "ok"
    }
  ]
}
```

### `transfer_status` values

| Value | Meaning |
|---|---|
| `"ok"` | Transferred successfully |
| `"error"` | Transfer failed (will be **retried** on `--from-manifest` re-run) |
| `"skipped"` | Already at destination; not re-examined |

### `verify_status` values

| Value | Meaning |
|---|---|
| `"ok"` | Destination file exists with matching size (and MD5 if `--checksum`) |
| `"missing"` | Destination file not found after transfer |
| `"size_mismatch"` | Destination size differs from source |
| `"checksum_fail"` | MD5 mismatch |
| `"skipped"` | File was skipped; verification not performed |
| `"unverified"` | Transfer errored; verification skipped |

### Load a manifest in Python

```python
from tools.assets_mover import load_manifest
from pathlib import Path

idx = load_manifest(Path("tools/transfer_logs/20260426-100533-COPY/manifest.json"))

# Check one file
entry = idx.get("experiments/E1/seed000/metrics.pkl")
if entry and entry["transfer_status"] == "ok":
    print("already copied")

# Count errors
errors = [e for e in idx.values() if e["transfer_status"] == "error"]
print(f"{len(errors)} files failed")
```

---

## 9. Compare-Report Format (`compare_report.json`)

Written after every compare run (unless `--no-report`).

```json
{
  "run_id":      "20260426-120015-COMPARE",
  "created_at":  "2026-04-26T12:00:15",
  "left":        "/abs/path/to/left",
  "right":       "/abs/path/to/right",
  "depth":       0,
  "checksum":    false,
  "stats": {
    "left_total":         81754,
    "right_total":        81749,
    "only_in_left":           5,
    "only_in_right":          0,
    "size_mismatch":          2,
    "checksum_mismatch":      0,
    "ok":                 81747
  },
  "only_in_left":      ["smoke/20260425/run.log", "..."],
  "only_in_right":     [],
  "size_mismatch":     [
    {"rel_path": "experiments/E1/seed000/events.out.tfevents",
     "left_size": 524288, "right_size": 491520}
  ],
  "checksum_mismatch": [],
  "ok":                ["experiments/E1/seed000/metrics.pkl", "..."]
}
```

### Inspect from the terminal

```bash
# Pretty-print the stats block only
python3 -c "
import json; r = json.load(open('tools/transfer_logs/<run_id>/compare_report.json'))
import pprint; pprint.pprint(r['stats'])
"

# List files only in LEFT (candidates to copy)
python3 -c "
import json; r = json.load(open('tools/transfer_logs/<run_id>/compare_report.json'))
for p in r['only_in_left']: print(p)
"

# List size mismatches
python3 -c "
import json; r = json.load(open('tools/transfer_logs/<run_id>/compare_report.json'))
for e in r['size_mismatch']:
    print(e['rel_path'], e['left_size'], '->', e['right_size'])
"
```

---

## 10. Exit Codes

| Code | Meaning |
|---|---|
| `0` | **copy/cut**: transfer complete, verification passed (or `--no-verify`), zero errors. **compare**: directories identical, or `--copy-diff` completed with zero errors. |
| `1` | Any transfer error, verification warning, or (for compare without `--copy-diff`) differences found. |

Useful in shell scripts:

```bash
.venv/bin/python tools/assets_mover.py compare results/ /backup/results/ --copy-diff
if [ $? -eq 0 ]; then
    echo "Sync complete — directories are now identical."
else
    echo "Sync finished with warnings — check the log."
fi
```

---

## 11. Global Defaults

Edit these constants at the top of `tools/assets_mover.py` for zero-argument convenience:

```python
SOURCE      = "/datahome/gfalouji/repos/.../results"   # source path
DESTINATION = "/data-project/marine/compass"            # destination root
CUT_MODE    = False                                     # True → always cut
LOG_DIR     = str(Path(__file__).parent / "transfer_logs")
```

With the globals set, `python tools/assets_mover.py` alone transfers `SOURCE` → `DESTINATION`.

---

## 12. Recipes

### Full backup from scratch

```bash
tmux new-session -d -s backup \
    ".venv/bin/python tools/assets_mover.py \
         results/ /data-project/marine/compass/results/; read"
tail -f tools/transfer_logs/$(ls -t tools/transfer_logs/ | head -1)/progress.txt
```

### Resume an interrupted backup

```bash
LAST=$(ls -t tools/transfer_logs/ | grep COPY | head -1)
.venv/bin/python tools/assets_mover.py results/ /data-project/marine/compass/results/ \
    --from-manifest tools/transfer_logs/$LAST/manifest.json
```

### Nightly incremental sync (cron)

```bash
# Add to crontab:  0 2 * * * /bin/bash /path/to/nightly_sync.sh
#!/bin/bash
set -e
cd /datahome/gfalouji/repos/autonomous.maritime/navigation/compass
LAST=$(ls -t tools/transfer_logs/ | grep COPY | head -1 || echo "")
if [ -n "$LAST" ]; then
    MANIFEST="--from-manifest tools/transfer_logs/$LAST/manifest.json"
else
    MANIFEST=""
fi
.venv/bin/python tools/assets_mover.py results/ /data-project/marine/compass/results/ $MANIFEST
```

### Check backup integrity (checksums)

```bash
.venv/bin/python tools/assets_mover.py compare \
    results/ /data-project/marine/compass/results/ \
    --checksum
# Exit 0 → all files identical including MD5
```

### Sync only new experiment results (safe — never overwrites)

```bash
.venv/bin/python tools/assets_mover.py compare \
    results/experiments/ \
    /data-project/marine/compass/results/experiments/ \
    --copy-diff
# Only files missing in the backup are transferred.
# Existing files (even mismatches) are left untouched.
```

### Force-update mismatched files

```bash
.venv/bin/python tools/assets_mover.py compare \
    results/ /data-project/marine/compass/results/ \
    --copy-diff --overwrite
```

### Large transfer with parallel workers + live monitoring

```bash
# Terminal 1
tmux new-session -d -s big_sync \
    ".venv/bin/python tools/assets_mover.py \
         results/ /data-project/marine/compass/results/ \
         --workers 8 --checksum; read"

# Terminal 2
tail -f tools/transfer_logs/$(ls -t tools/transfer_logs/ | head -1)/progress.txt
```

### Programmatic use from another script

```python
from pathlib import Path
from tools.assets_mover import (
    ProgressLogger, compare, _copy_diff, write_compare_report
)

log_dir = Path("tools/transfer_logs/my_run")
log_dir.mkdir(parents=True, exist_ok=True)
logger = ProgressLogger(log_dir / "progress.txt")

result = compare(
    left=Path("results/"),
    right=Path("/data-project/marine/compass/results/"),
    depth=0,
    checksum=False,
    logger=logger,
)

if result.has_diff:
    write_compare_report(log_dir / "compare_report.json", result, "my_run")
    _copy_diff(result, cut=False, overwrite=False, workers=4, logger=logger)

logger.close()
```

---

*Script location:* [tools/assets_mover.py](assets_mover.py)
