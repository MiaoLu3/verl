"""Build (P_sft, P_rollout) splits for S70x32 A+B ablation.

Mirror of build_AB_ablate_splits.py but for the S70x32_fwon8_prop_v1 scheme:
A+B = 64 games / 687 rows / 147k loss tokens.

Order: A_gids (from A.parquet) + B_gids (from B_gids.json) so r=50% reproduces
the existing S70x32 k3-mix exactly.

Outputs into sft_data/splits/S70x32_AB_ablate/:
  psft_r{r}_gids.json
  prollout_r{r}_gids.json
  psft_r{r}_turnlevel.parquet     (subset of A_B_turnlevel)
  prollout_r{r}_turnlevel.parquet (Phase-3 token target)

Usage:
    python scripts/build_S70x32_AB_ablate_splits.py
"""

from __future__ import annotations

import json
import math
import os

import pandas as pd

ROOT = "/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl"
SCHEME_DIR = f"{ROOT}/sft_data/splits/S70x32_fwon8_prop_v1"
TURN_DIR = f"{ROOT}/sft_data/splits/S70x32_fwon8_prop_v1_1rollout_turnlevel"
OUT_DIR = f"{ROOT}/sft_data/splits/S70x32_AB_ablate"
RATIOS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
N_AB = 64


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    a = pd.read_parquet(f"{SCHEME_DIR}/A.parquet")
    a_gids = a["gamefile_id"].drop_duplicates().tolist()
    with open(f"{SCHEME_DIR}/B_gids.json") as f:
        b_gids = json.load(f)["gamefile_ids"]
    assert len(a_gids) == 32 and len(b_gids) == 32, (len(a_gids), len(b_gids))
    assert not (set(a_gids) & set(b_gids))
    ab_gids = a_gids + b_gids
    assert len(ab_gids) == N_AB and len(set(ab_gids)) == N_AB

    with open(f"{OUT_DIR}/AB_gids_order.json", "w") as f:
        json.dump({"gamefile_ids": ab_gids, "n_games": N_AB, "order": "A_then_B", "scheme": "S70x32_fwon8_prop_v1"}, f, indent=2)

    ab_turn = pd.read_parquet(f"{TURN_DIR}/A_B_turnlevel.parquet")
    assert ab_turn["gamefile_id"].nunique() == N_AB
    total_tok = int(ab_turn["response_loss_ones"].sum())
    print(f"S70x32 A+B turnlevel: rows={len(ab_turn)} games={N_AB} total_loss_tokens={total_tok}")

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
            json.dump({"gamefile_ids": psft_gids, "n_games": n_psft, "ratio_pct": r, "role": "psft", "scheme": "S70x32_AB_ablate"}, f, indent=2)
        with open(f"{OUT_DIR}/prollout_r{r}_gids.json", "w") as f:
            json.dump({"gamefile_ids": prollout_gids, "n_games": N_AB - n_psft, "ratio_pct": r, "role": "prollout", "scheme": "S70x32_AB_ablate"}, f, indent=2)

        if len(psft_turn):
            psft_turn.to_parquet(f"{OUT_DIR}/psft_r{r}_turnlevel.parquet", index=False)
        if len(prollout_turn):
            prollout_turn.to_parquet(f"{OUT_DIR}/prollout_r{r}_turnlevel.parquet", index=False)

        print(
            f"r={r:>3}%: psft games={n_psft:>2} rows={len(psft_turn):>4} tok={psft_tok:>6}  "
            f"|  prollout games={N_AB-n_psft:>2} rows={len(prollout_turn):>4} tok={prollout_tok:>6}"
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
        "scheme": "S70x32_fwon8_prop_v1",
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
