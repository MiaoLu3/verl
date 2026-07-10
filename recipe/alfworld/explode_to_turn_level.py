"""Explode multi-turn SFT parquets into per-turn rows.

Input: parquet with columns `tokens_input_ids` (full token tape) and
`tokens_loss_mask` (1 at every assistant-turn token incl `<|im_end|>`,
0 elsewhere). One row per trajectory.

Output: PretokenizedSFTDataset-compatible parquet with one row per
(trajectory, assistant_turn_k). For each turn k:
    tokens_input_ids = full_ids[:end_of_turn_k]
    tokens_loss_mask = 0 everywhere except [start_of_turn_k:end_of_turn_k]

The format matches Phase-2 DAgger output so per-turn baselines can be
compared/merged with DAgger relabel rows directly.

Usage:
    python -m recipe.alfworld.explode_to_turn_level \\
        --in_parquets A.parquet [B.parquet ...] \\
        --out_parquet A_turn_level.parquet
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd


def _assistant_turn_spans(loss_mask: list[int]) -> list[tuple[int, int]]:
    """Return [(start, end), ...] for each contiguous mask=1 run."""
    spans: list[tuple[int, int]] = []
    n = len(loss_mask)
    i = 0
    while i < n:
        if loss_mask[i] == 1:
            j = i
            while j < n and loss_mask[j] == 1:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def explode_row(row: dict) -> list[dict]:
    """Yield one new row per assistant turn in `row`."""
    ids = list(row["tokens_input_ids"])
    mask = list(row["tokens_loss_mask"])
    if len(ids) != len(mask):
        return []
    spans = _assistant_turn_spans(mask)
    out: list[dict] = []
    gid = row.get("gamefile_id", "unknown")
    task_type = row.get("task_type", "unknown")
    rollout_idx = int(row.get("rollout_idx", 0))
    won = bool(row.get("won", False))
    for k, (s, e) in enumerate(spans):
        new_ids = ids[:e]
        new_mask = [0] * len(new_ids)
        for i in range(s, e):
            new_mask[i] = 1
        out.append({
            "tokens_input_ids": [int(x) for x in new_ids],
            "tokens_loss_mask": [int(x) for x in new_mask],
            "response_loss_ones": int(sum(new_mask)),
            "pretok_input_len": int(len(new_ids)),
            "gamefile_id": gid,
            "task_type": task_type,
            "rollout_idx": rollout_idx,
            "turn_idx": int(k),
            "won": won,
            "messages": [],  # sanity field; not used by PretokenizedSFTDataset
            "tools": [],
            "enable_thinking": "none",
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_parquets", nargs="+", required=True,
                    help="One or more input parquets. All concatenated and "
                         "exploded.")
    ap.add_argument("--out_parquet", required=True)
    args = ap.parse_args()

    frames = []
    for p in args.in_parquets:
        if not os.path.exists(p):
            sys.exit(f"[explode] missing input: {p}")
        df = pd.read_parquet(p)
        print(f"[explode] read {p}: {len(df)} rows", flush=True)
        if "tokens_input_ids" not in df.columns or "tokens_loss_mask" not in df.columns:
            sys.exit(f"[explode] {p} missing tokens_input_ids / tokens_loss_mask columns")
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    print(f"[explode] total input rows: {len(df_all)}", flush=True)

    out_rows: list[dict] = []
    total_loss_ones = 0
    for _, row in df_all.iterrows():
        for r in explode_row(row):
            out_rows.append(r)
            total_loss_ones += r["response_loss_ones"]

    df_out = pd.DataFrame(out_rows)
    print(f"[explode] exploded rows: {len(df_out)}", flush=True)
    print(f"[explode] total trainable tokens: {total_loss_ones}", flush=True)
    if len(df_out) == 0:
        sys.exit("[explode] no rows produced — input may have empty masks")

    by_task = df_out["task_type"].value_counts().to_dict()
    print(f"[explode] by task_type: {by_task}", flush=True)
    os.makedirs(os.path.dirname(args.out_parquet) or ".", exist_ok=True)
    df_out.to_parquet(args.out_parquet)
    print(f"[explode] wrote {args.out_parquet} ({os.path.getsize(args.out_parquet)/1e6:.1f} MB)",
          flush=True)


if __name__ == "__main__":
    main()
