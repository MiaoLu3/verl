"""Build (P_sft, P_rollout) splits for S10x256 A+B ablation.

Mirror of build_S19x128_AB_ablate_splits.py for the S10x256_fwon8_prop_v1 scheme:
A=256 games, B=256 games, A+B=512 games.

S10x256 doesn't have a pre-built _1rollout directory, so we pick the first row
per gamefile_id from A.parquet / B.parquet (all rows are won=True), then explode
to turnlevel via explode_to_turn_level.explode_row.

Outputs into sft_data/splits/S10x256_AB_ablate/:
  AB_turnlevel.parquet           (combined A+B turnlevel, base for r-slicing)
  psft_r{r}_gids.json
  prollout_r{r}_gids.json
  psft_r{r}_turnlevel.parquet
  prollout_r{r}_turnlevel.parquet

Usage:
    python scripts/build_S10x256_AB_ablate_splits.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import pandas as pd

ROOT = "/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl"
sys.path.insert(0, ROOT)
from recipe.alfworld.explode_to_turn_level import explode_row  # noqa: E402

SCHEME_DIR = f"{ROOT}/sft_data/splits/S10x256_fwon8_prop_v1"
OUT_DIR = f"{ROOT}/sft_data/splits/S10x256_AB_ablate"
RATIOS = [0, 20, 50, 70, 90, 100]
N_AB = 512  # 256 + 256


def first_per_game(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("gamefile_id", as_index=False).first()


def explode_one_rollout(parquet_path: str) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    one = first_per_game(df)
    rows: list[dict] = []
    for _, r in one.iterrows():
        rows.extend(explode_row(r.to_dict()))
    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    a = pd.read_parquet(f"{SCHEME_DIR}/A.parquet")
    a_gids = first_per_game(a)["gamefile_id"].tolist()
    b = pd.read_parquet(f"{SCHEME_DIR}/B.parquet")
    b_gids = first_per_game(b)["gamefile_id"].tolist()
    assert len(a_gids) == 256 and len(b_gids) == 256, (len(a_gids), len(b_gids))
    assert not (set(a_gids) & set(b_gids)), "A∩B should be empty"
    ab_gids = a_gids + b_gids
    assert len(ab_gids) == N_AB and len(set(ab_gids)) == N_AB

    with open(f"{OUT_DIR}/AB_gids_order.json", "w") as f:
        json.dump({"gamefile_ids": ab_gids, "n_games": N_AB, "order": "A_then_B", "scheme": "S10x256_fwon8_prop_v1"}, f, indent=2)

    a_turn_path = f"{OUT_DIR}/A_turnlevel.parquet"
    b_turn_path = f"{OUT_DIR}/B_turnlevel.parquet"
    ab_turn_path = f"{OUT_DIR}/AB_turnlevel.parquet"
    if not os.path.exists(ab_turn_path):
        print("Exploding 1rollout (first-row-per-game) parquets to turnlevel...")
        a_turn = explode_one_rollout(f"{SCHEME_DIR}/A.parquet")
        a_turn.to_parquet(a_turn_path, index=False)
        print(f"  A_turnlevel: rows={len(a_turn)} games={a_turn['gamefile_id'].nunique()} tok={int(a_turn['response_loss_ones'].sum())}")
        b_turn = explode_one_rollout(f"{SCHEME_DIR}/B.parquet")
        b_turn.to_parquet(b_turn_path, index=False)
        print(f"  B_turnlevel: rows={len(b_turn)} games={b_turn['gamefile_id'].nunique()} tok={int(b_turn['response_loss_ones'].sum())}")
        ab_turn = pd.concat([a_turn, b_turn], ignore_index=True)
        ab_turn.to_parquet(ab_turn_path, index=False)
    else:
        ab_turn = pd.read_parquet(ab_turn_path)
        print(f"Loaded existing AB_turnlevel: rows={len(ab_turn)}")

    assert ab_turn["gamefile_id"].nunique() == N_AB, ab_turn["gamefile_id"].nunique()
    total_tok = int(ab_turn["response_loss_ones"].sum())
    print(f"S10x256 A+B turnlevel: rows={len(ab_turn)} games={N_AB} total_loss_tokens={total_tok}\n")

    rows = []
    for r in RATIOS:
        n_psft = math.floor(N_AB * r / 100)
        psft_gids = ab_gids[:n_psft]
        prollout_gids = ab_gids[n_psft:]
        assert len(psft_gids) + len(prollout_gids) == N_AB

        psft_set = set(psft_gids)
        prollout_set = set(prollout_gids)
        psft_turn = ab_turn[ab_turn["gamefile_id"].isin(psft_set)].reset_index(drop=True)
        prollout_turn = ab_turn[ab_turn["gamefile_id"].isin(prollout_set)].reset_index(drop=True)

        psft_tok = int(psft_turn["response_loss_ones"].sum()) if len(psft_turn) else 0
        prollout_tok = int(prollout_turn["response_loss_ones"].sum()) if len(prollout_turn) else 0

        with open(f"{OUT_DIR}/psft_r{r}_gids.json", "w") as f:
            json.dump({"gamefile_ids": psft_gids, "n_games": n_psft, "ratio_pct": r, "role": "psft", "scheme": "S10x256_AB_ablate"}, f, indent=2)
        with open(f"{OUT_DIR}/prollout_r{r}_gids.json", "w") as f:
            json.dump({"gamefile_ids": prollout_gids, "n_games": N_AB - n_psft, "ratio_pct": r, "role": "prollout", "scheme": "S10x256_AB_ablate"}, f, indent=2)

        if len(psft_turn):
            psft_turn.to_parquet(f"{OUT_DIR}/psft_r{r}_turnlevel.parquet", index=False)
        if len(prollout_turn):
            prollout_turn.to_parquet(f"{OUT_DIR}/prollout_r{r}_turnlevel.parquet", index=False)

        print(
            f"r={r:>3}%: psft games={n_psft:>3} rows={len(psft_turn):>5} tok={psft_tok:>7}  "
            f"|  prollout games={N_AB-n_psft:>3} rows={len(prollout_turn):>5} tok={prollout_tok:>7}"
        )
        rows.append({
            "ratio_pct": r,
            "n_psft_games": n_psft,
            "n_prollout_games": N_AB - n_psft,
            "psft_rows": len(psft_turn),
            "prollout_rows": len(prollout_turn),
            "psft_tokens": psft_tok,
            "prollout_tokens": prollout_tok,
        })

    summary = {
        "scheme": "S10x256_fwon8_prop_v1",
        "ab_total_tokens": total_tok,
        "ab_total_games": N_AB,
        "ab_total_rows": len(ab_turn),
        "ab_gids_order": "A_then_B",
        "rows": rows,
    }
    with open(f"{OUT_DIR}/SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written to {OUT_DIR}/SUMMARY.json")


if __name__ == "__main__":
    main()
