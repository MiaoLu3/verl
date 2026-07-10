#!/usr/bin/env python3
"""
Build a leakage-free ALFWorld RL training split by symlinking every
``trial_<T-id>`` dir from a source train tree into a destination tree, EXCEPT
those whose ``T-id`` appears in one or more SFT data parquets.

Usage:
    python tools/build_alfworld_rl_split_excl_sft.py \
        --src $ALFWORLD_DATA/json_2.1.1/train \
        --dst $ALFWORLD_DATA/json_2.1.1/train_excl_S35x64_AB \
        --exclude-from sft_data/splits/S35x64_fwon8_prop_v1_1rollout_messages/A.parquet \
        --exclude-from sft_data/splits/S35x64_fwon8_prop_v1_1rollout_messages/B.parquet

Layout assumptions: the source tree mirrors the standard ALFWorld layout
   <src>/<task_dir>/trial_<T-id>/{game.tw-pddl, traj_data.json, ...}
The destination is constructed as
   <dst>/<task_dir>/trial_<T-id>     <-- symlink to absolute source trial dir
If every trial of a task_dir is excluded, the empty task_dir is omitted.

Symlinks point at absolute source paths so the destination tree is portable
within the same lustre filesystem.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

try:
    import pyarrow.parquet as pq
except ImportError as e:  # pragma: no cover
    print("ERROR: pyarrow required (`pip install pyarrow`).", file=sys.stderr)
    raise


def load_excluded_ids(parquets: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for p in parquets:
        t = pq.read_table(p, columns=["gamefile_id"])
        ids = t.column("gamefile_id").to_pylist()
        before = len(out)
        out.update(ids)
        added = len(out) - before
        print(f"[exclude] {p}: rows={len(ids)} unique_added={added}")
    return out


def enumerate_trial_dirs(src: Path) -> list[tuple[Path, str]]:
    """Return list of (trial_dir_abs, t_id) for every trial under src."""
    pairs: list[tuple[Path, str]] = []
    for task_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for trial_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            name = trial_dir.name
            if not name.startswith("trial_"):
                continue
            t_id = name[len("trial_"):]
            pairs.append((trial_dir.resolve(), t_id))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Source ALFWorld train root (contains <task>/trial_*/)")
    ap.add_argument("--dst", required=True, help="Destination root (will be created)")
    ap.add_argument("--exclude-from", action="append", default=[], help="Parquet whose `gamefile_id` column lists T-ids to exclude. May be passed multiple times.")
    ap.add_argument("--exclude-ids-file", action="append", default=[], help="Text file with one T-id per line.")
    ap.add_argument("--dry-run", action="store_true", help="Just print stats; don't create symlinks.")
    ap.add_argument("--force", action="store_true", help="Allow writing into a non-empty --dst.")
    args = ap.parse_args()

    src = Path(args.src).expanduser().resolve()
    dst = Path(args.dst).expanduser()

    if not src.is_dir():
        print(f"ERROR: --src is not a directory: {src}", file=sys.stderr)
        return 2

    excluded = load_excluded_ids(args.exclude_from)
    for f in args.exclude_ids_file:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    excluded.add(line)
    print(f"[exclude] total unique T-ids to exclude: {len(excluded)}")

    pairs = enumerate_trial_dirs(src)
    print(f"[src] {src}: total trials={len(pairs)}")

    src_ids = {t_id for _, t_id in pairs}
    missing = excluded - src_ids
    if missing:
        print(f"WARNING: {len(missing)} excluded T-ids not found in --src (showing up to 5):")
        for m in list(missing)[:5]:
            print(f"  {m}")

    keep_pairs = [(p, t) for p, t in pairs if t not in excluded]
    drop = len(pairs) - len(keep_pairs)
    print(f"[plan] keep {len(keep_pairs)} / drop {drop} (target excluded {len(excluded)})")

    if args.dry_run:
        print("[dry-run] not creating any symlinks. Exiting.")
        return 0

    if dst.exists():
        if not args.force and any(dst.iterdir()):
            print(f"ERROR: --dst exists and is non-empty: {dst}. Use --force to overwrite.", file=sys.stderr)
            return 2
    else:
        dst.mkdir(parents=True)

    # We mirror task_dir and trial_dir as REAL dirs and symlink the FILES
    # inside each trial. This is required because `os.walk(root)` (which is
    # what verl's _enumerate_gamefiles uses) does not recurse into symlinked
    # directories by default, so symlinking trial dirs would hide their
    # `game.tw-pddl` from enumeration.
    created_dirs = 0
    created_files = 0
    skipped = 0
    for trial_abs, t_id in keep_pairs:
        task_name = trial_abs.parent.name
        out_trial = dst / task_name / f"trial_{t_id}"
        if out_trial.exists() and not out_trial.is_symlink():
            if not args.force:
                skipped += 1
                continue
        out_trial.mkdir(parents=True, exist_ok=True)
        created_dirs += 1
        for entry in trial_abs.iterdir():
            link = out_trial / entry.name
            if link.is_symlink() or link.exists():
                if args.force:
                    if link.is_symlink() or link.is_file():
                        link.unlink()
                    else:
                        continue
                else:
                    continue
            link.symlink_to(entry.resolve())
            created_files += 1

    print(f"[done] mirrored {created_dirs} trial dirs ({created_files} file-symlinks); skipped {skipped}; dst={dst}")

    # Recount: count actual *.tw-pddl files reachable
    pddl = sum(1 for _ in dst.glob("*/trial_*/game.tw-pddl"))
    print(f"[verify] dst game.tw-pddl count: {pddl}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
