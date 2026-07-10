"""Build (P_sft, P_rollout) splits for S19x128 A+B ablation.

Mirror of build_AB_ablate_splits.py / build_S70x32_AB_ablate_splits.py for the
S19x128_fwon8_prop_v1 scheme: A=128 games, B=128 games, A+B=256 games.

Since S19x128 doesn't have a pre-built turnlevel directory, we build A_turnlevel,
B_turnlevel, and A_B_turnlevel by exploding the 1rollout parquets first.

Outputs into sft_data/splits/S19x128_AB_ablate/:
  AB_turnlevel.parquet           (combined A+B turnlevel, used as base)
  psft_r{r}_gids.json
  prollout_r{r}_gids.json
  psft_r{r}_turnlevel.parquet
  prollout_r{r}_turnlevel.parquet

Usage:
    python scripts/build_S19x128_AB_ablate_splits.py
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

SCHEME_DIR = f"{ROOT}/sft_data/splits/S19x128_fwon8_prop_v1"
ROLLOUT_DIR = f"{ROOT}/sft_data/splits/S19x128_fwon8_prop_v1_1rollout"
OUT_DIR = f"{ROOT}/sft_data/splits/S19x128_AB_ablate"
RATIOS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
N_AB = 256  # 128 + 128


def explode_parquet(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    rows: list[dict] = []
    for _, r in df.iterrows():
        rows.extend(explode_row(r.to_dict()))
    out = pd.DataFrame(rows)
    return out


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # Build A and B gids ordering (A first, then B)
    a = pd.read_parquet(f"{SCHEME_DIR}/A.parquet")
    a_gids = a["gamefile_id"].drop_duplicates().tolist()
    b_full = pd.read_parquet(f"{SCHEME_DIR}/B.parquet")
    b_gids = b_full["gamefile_id"].drop_duplicates().tolist()
    assert len(a_gids) == 128 and len(b_gids) == 128, (len(a_gids), len(b_gids))
    assert not (set(a_gids) & set(b_gids)), "A∩B should be empty"
    ab_gids = a_gids + b_gids
    assert len(ab_gids) == N_AB and len(set(ab_gids)) == N_AB

    with open(f"{OUT_DIR}/AB_gids_order.json", "w") as f:
        json.dump({"gamefile_ids": ab_gids, "n_games": N_AB, "order": "A_then_B", "scheme": "S19x128_fwon8_prop_v1"}, f, indent=2)

    # Build A and B turnlevel (explode the 1-rollout parquets)
    a_turn_path = f"{OUT_DIR}/A_turnlevel.parquet"
    b_turn_path = f"{OUT_DIR}/B_turnlevel.parquet"
    ab_turn_path = f"{OUT_DIR}/AB_turnlevel.parquet"
    if not os.path.exists(ab_turn_path):
        print("Exploding 1rollout parquets to turnlevel...")
        a_turn = explode_parquet(f"{ROLLOUT_DIR}/A.parquet")
        a_turn.to_parquet(a_turn_path, index=False)
        print(f"  A_turnlevel: rows={len(a_turn)} games={a_turn['gamefile_id'].nunique()} tok={int(a_turn['response_loss_ones'].sum())}")
        b_turn = explode_parquet(f"{ROLLOUT_DIR}/B.parquet")
        b_turn.to_parquet(b_turn_path, index=False)
        print(f"  B_turnlevel: rows={len(b_turn)} games={b_turn['gamefile_id'].nunique()} tok={int(b_turn['response_loss_ones'].sum())}")
        ab_turn = pd.concat([a_turn, b_turn], ignore_index=True)
        ab_turn.to_parquet(ab_turn_path, index=False)
    else:
        ab_turn = pd.read_parquet(ab_turn_path)
        print(f"Loaded existing AB_turnlevel: rows={len(ab_turn)}")

    assert ab_turn["gamefile_id"].nunique() == N_AB, ab_turn["gamefile_id"].nunique()
    total_tok = int(ab_turn["response_loss_ones"].sum())
    print(f"S19x128 A+B turnlevel: rows={len(ab_turn)} games={N_AB} total_loss_tokens={total_tok}\n")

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
            json.dump({"gamefile_ids": psft_gids, "n_games": n_psft, "ratio_pct": r, "role": "psft", "scheme": "S19x128_AB_ablate"}, f, indent=2)
        with open(f"{OUT_DIR}/prollout_r{r}_gids.json", "w") as f:
            json.dump({"gamefile_ids": prollout_gids, "n_games": N_AB - n_psft, "ratio_pct": r, "role": "prollout", "scheme": "S19x128_AB_ablate"}, f, indent=2)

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
        "scheme": "S19x128_fwon8_prop_v1",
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
