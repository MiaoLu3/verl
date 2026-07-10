"""Build (P_sft, P_rollout) splits for A+B ablation.

Order: A_gids (from A.parquet) followed by B_gids (from B_gids.json) -- so
ratio=50% reproduces the existing k3-mix experiment exactly. For each ratio
r in {0,10,20,30,40,50}, write:

  sft_data/splits/S35x64_AB_ablate/psft_r{r}_gids.json     (whitelist for SFT-stage filter)
  sft_data/splits/S35x64_AB_ablate/prollout_r{r}_gids.json (whitelist for Phase-1 student rollout)
  sft_data/splits/S35x64_AB_ablate/psft_r{r}_turnlevel.parquet     (subset of A_B_turnlevel)
  sft_data/splits/S35x64_AB_ablate/prollout_r{r}_turnlevel.parquet (subset, used as Phase-3 token target)

Token target for Phase 3 = prollout_r{r}_turnlevel `response_loss_ones` sum.

Usage:
    python scripts/build_AB_ablate_splits.py
"""

from __future__ import annotations

import json
import math
import os

import pandas as pd

ROOT = "/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl"
SCHEME_DIR = f"{ROOT}/sft_data/splits/S35x64_fwon8_prop_v1"
TURN_DIR = f"{ROOT}/sft_data/splits/S35x64_fwon8_prop_v1_1rollout_turnlevel"
OUT_DIR = f"{ROOT}/sft_data/splits/S35x64_AB_ablate"
RATIOS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    a = pd.read_parquet(f"{SCHEME_DIR}/A.parquet")
    a_gids = a["gamefile_id"].drop_duplicates().tolist()
    with open(f"{SCHEME_DIR}/B_gids.json") as f:
        b_gids = json.load(f)["gamefile_ids"]
    assert len(a_gids) == 64 and len(b_gids) == 64, (len(a_gids), len(b_gids))
    assert not (set(a_gids) & set(b_gids)), "A∩B should be empty"
    ab_gids = a_gids + b_gids
    assert len(ab_gids) == 128 and len(set(ab_gids)) == 128

    # Save the canonical AB gids ordering (A then B) for reference
    with open(f"{OUT_DIR}/AB_gids_order.json", "w") as f:
        json.dump({"gamefile_ids": ab_gids, "n_games": 128, "order": "A_then_B"}, f, indent=2)

    ab_turn = pd.read_parquet(f"{TURN_DIR}/A_B_turnlevel.parquet")
    assert ab_turn["gamefile_id"].nunique() == 128, ab_turn["gamefile_id"].nunique()
    total_tok = int(ab_turn["response_loss_ones"].sum())
    print(f"A+B turnlevel: rows={len(ab_turn)} games=128 total_loss_tokens={total_tok}")

    rows = []
    for r in RATIOS:
        n_psft = math.floor(128 * r / 100)
        psft_gids = ab_gids[:n_psft]
        prollout_gids = ab_gids[n_psft:]
        assert len(psft_gids) + len(prollout_gids) == 128
        assert not (set(psft_gids) & set(prollout_gids))

        psft_set = set(psft_gids)
        prollout_set = set(prollout_gids)
        psft_turn = ab_turn[ab_turn["gamefile_id"].isin(psft_set)].reset_index(drop=True)
        prollout_turn = ab_turn[ab_turn["gamefile_id"].isin(prollout_set)].reset_index(drop=True)
        assert psft_turn["gamefile_id"].nunique() == n_psft
        assert prollout_turn["gamefile_id"].nunique() == 128 - n_psft

        psft_tok = int(psft_turn["response_loss_ones"].sum()) if len(psft_turn) else 0
        prollout_tok = int(prollout_turn["response_loss_ones"].sum())

        psft_json = {
            "gamefile_ids": psft_gids,
            "n_games": n_psft,
            "ratio_pct": r,
            "role": "psft",
            "scheme": "S35x64_AB_ablate",
        }
        prollout_json = {
            "gamefile_ids": prollout_gids,
            "n_games": 128 - n_psft,
            "ratio_pct": r,
            "role": "prollout",
            "scheme": "S35x64_AB_ablate",
        }
        with open(f"{OUT_DIR}/psft_r{r}_gids.json", "w") as f:
            json.dump(psft_json, f, indent=2)
        with open(f"{OUT_DIR}/prollout_r{r}_gids.json", "w") as f:
            json.dump(prollout_json, f, indent=2)

        if len(psft_turn):
            psft_turn.to_parquet(f"{OUT_DIR}/psft_r{r}_turnlevel.parquet", index=False)
        prollout_turn.to_parquet(f"{OUT_DIR}/prollout_r{r}_turnlevel.parquet", index=False)

        print(
            f"r={r:>2}%: psft games={n_psft:>3} rows={len(psft_turn):>4} tok={psft_tok:>6}  "
            f"|  prollout games={128-n_psft:>3} rows={len(prollout_turn):>4} tok={prollout_tok:>6}"
        )
        rows.append({
            "ratio_pct": r,
            "n_psft_games": n_psft,
            "n_prollout_games": 128 - n_psft,
            "psft_rows": len(psft_turn),
            "prollout_rows": len(prollout_turn),
            "psft_tokens": psft_tok,
            "prollout_tokens": prollout_tok,
        })

    summary = {
        "ab_total_tokens": total_tok,
        "ab_total_games": 128,
        "ab_total_rows": len(ab_turn),
        "ab_gids_order": "A_then_B",
        "rows": rows,
    }
    with open(f"{OUT_DIR}/SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written to {OUT_DIR}/SUMMARY.json")


if __name__ == "__main__":
    main()
