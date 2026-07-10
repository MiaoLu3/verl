"""Truncate a kinf DAgger Phase-2 parquet to any target k <= k_eff.

Companion to ``dagger_teacher_label_xtok_kinf.py``. The kinf parquet
carries per-row ``seg_texts`` / ``seg_masks`` describing the full
trajectory as a sequence of text chunks; this script takes a target
``--k`` and materialises a parquet whose row-level schema matches the
strict-drop ``dagger_teacher_label_xtok_2step.py`` output at
``k_teacher_steps == k`` -- so downstream phases (token-budget match,
explode-to-turn-level, SFT) treat it identically.

Behaviour
---------
For each kinf row with ``k_eff`` clean teacher steps:

    * if ``k_eff < k`` and ``--keep_partial=keep`` -> kept truncated to
      ``k_eff`` (i.e., we keep the whole short trajectory). The output
      ``k_teacher_steps`` field is the row's k_eff in this case.
    * if ``k_eff < k`` and ``--keep_partial=drop`` -> the row is dropped.
      This matches the strict-drop semantics of the original _2step.py
      where a row was only emitted if all k teacher steps succeeded.
    * if ``k_eff >= k`` -> keep the first k clean teacher steps,
      retokenize, write a row with ``k_teacher_steps == k``.

Output schema matches ``_2step.py`` (PretokenizedSFTDataset-compatible):
    tokens_input_ids, tokens_loss_mask, response_loss_ones, messages,
    teacher_actions, finish_reasons, env_dones, env_rewards,
    k_teacher_steps, gamefile_id, task_type, rollout_idx, turn_idx,
    student_won, prompt_length_student_initial, pretok_input_len,
    student_model_path, teacher_model_path, ckpt_step, src_path

Usage
-----
    python -m recipe.alfworld.dagger_truncate_kinf_to_k \\
        --kinf_parquet /path/to/<exp>_kinf_p2.parquet \\
        --student_model /path/to/checkpoints/merged_hf/qwen3_0.6b_sft_... \\
        --k 3 \\
        --keep_partial drop \\
        --out_parquet /path/to/<exp>_kinf_k3_p2.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import pandas as pd


_IM_SPLIT_RE = re.compile(
    r"<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>|$)", re.DOTALL,
)


def _parse_chat_messages(decoded: str) -> list[dict]:
    out: list[dict] = []
    for m in _IM_SPLIT_RE.finditer(decoded):
        out.append({"role": m.group(1), "content": m.group(2).rstrip()})
    return out


def _trim_trailing_empty_assistant(msgs: list[dict]) -> list[dict]:
    if (
        msgs
        and msgs[-1].get("role") == "assistant"
        and not msgs[-1].get("content", "").strip()
    ):
        return msgs[:-1]
    return msgs


def truncate_row(
    row: dict,
    target_k: int,
    keep_partial: str,
    student_tokenizer,
) -> dict | None:
    """Returns the materialised row, or None if dropped."""
    k_eff = int(row.get("k_eff", 0))
    if k_eff <= 0:
        return None

    if k_eff < target_k:
        if keep_partial == "drop":
            return None
        # keep_partial == "keep": use the whole short trajectory as-is
        k_use = k_eff
    else:
        k_use = target_k

    seg_texts = list(row["seg_texts"])  # length 2 * k_eff
    seg_masks = list(row["seg_masks"])  # parallel
    # Trim to the first k_use clean teacher steps. Layout is:
    #   [prefix, resp_0, user_0, resp_1, user_1, ..., resp_{k_eff-1}]
    # For k_use we want chunks: prefix + (resp_j, user_j) for j in 0..k_use-2
    # + resp_{k_use-1}. Total chunks = 1 + 2*(k_use-1) + 1 = 2*k_use.
    n_chunks = 2 * k_use
    seg_texts = seg_texts[:n_chunks]
    seg_masks = seg_masks[:n_chunks]

    # Materialise via cumulative-prefix tokenization (same algorithm as
    # _2step.py / _kinf.py for SFT-compatible loss masking).
    cumulative_text = ""
    cumulative_lens: list[int] = []
    for seg_text in seg_texts:
        cumulative_text = cumulative_text + seg_text
        cum_ids = student_tokenizer(
            cumulative_text, add_special_tokens=False,
        ).input_ids
        cumulative_lens.append(len(cum_ids))

    seg_starts = [0] + cumulative_lens[:-1]
    seg_ends = cumulative_lens
    full_ids = student_tokenizer(
        cumulative_text, add_special_tokens=False,
    ).input_ids
    if cumulative_lens[-1] != len(full_ids):
        # boundary drift; should be very rare. Skip the row.
        return None

    tokens_input_ids = list(full_ids)
    tokens_loss_mask = [0] * len(tokens_input_ids)
    for (seg_mask, seg_s, seg_e) in zip(
        seg_masks, seg_starts, seg_ends, strict=True,
    ):
        if seg_mask == 1:
            for i in range(seg_s, seg_e):
                tokens_loss_mask[i] = 1
    response_loss_ones = int(sum(tokens_loss_mask))

    # Sanity messages reconstruction at k_use.
    try:
        prefix_messages = _trim_trailing_empty_assistant(
            _parse_chat_messages(seg_texts[0])
        )
        follow_messages: list[dict] = []
        # seg_texts[1] = resp_0, seg_texts[2] = user_0, ...
        for j in range(k_use):
            resp_text = seg_texts[1 + 2 * j]
            asst_content = resp_text
            if asst_content.endswith("<|im_end|>\n"):
                asst_content = asst_content[: -len("<|im_end|>\n")]
            elif asst_content.endswith("<|im_end|>"):
                asst_content = asst_content[: -len("<|im_end|>")]
            follow_messages.append(
                {"role": "assistant", "content": asst_content.rstrip()}
            )
            if j < k_use - 1:
                ut = seg_texts[2 + 2 * j]
                m = _IM_SPLIT_RE.search(ut)
                u_content = m.group(2).rstrip() if m else ut
                follow_messages.append(
                    {"role": "user", "content": u_content}
                )
        messages = list(prefix_messages) + follow_messages
    except Exception:
        messages = []

    # env_dones / env_rewards: kinf stored these on a per-clean-step basis
    # with length depending on stop_reason. For the truncated row at k_use,
    # we want length k_use - 1 if no terminal step is included, else k_use
    # (matching _2step.py behaviour which drops env_dones from final step).
    _ed = row.get("env_dones")
    _er = row.get("env_rewards")
    src_env_dones = list(_ed) if _ed is not None else []
    src_env_rewards = list(_er) if _er is not None else []
    # _2step.py records env between consecutive teacher steps; final step's
    # env is NOT stepped. Take the first (k_use - 1) entries.
    env_dones_out = src_env_dones[: max(0, k_use - 1)]
    env_rewards_out = src_env_rewards[: max(0, k_use - 1)]

    _ta = row.get("teacher_actions")
    _fr = row.get("finish_reasons")
    teacher_actions_out = (list(_ta) if _ta is not None else [])[:k_use]
    finish_reasons_out = (list(_fr) if _fr is not None else [])[:k_use]

    out = {
        "messages": messages,
        "tools": [],
        "enable_thinking": True,
        "gamefile_id": row["gamefile_id"],
        "task_type": row["task_type"],
        "rollout_idx": int(row["rollout_idx"]),
        "turn_idx": int(row["turn_idx"]),
        "student_won": bool(row["student_won"]),
        "won": True,
        "k_teacher_steps": int(k_use),
        "teacher_actions": teacher_actions_out,
        "finish_reasons": finish_reasons_out,
        "env_dones": env_dones_out,
        "env_rewards": env_rewards_out,
        "prompt_length_student_initial": int(row["prompt_length_student_initial"]),
        "response_loss_ones": int(response_loss_ones),
        "pretok_input_len": int(len(tokens_input_ids)),
        "tokens_input_ids": [int(x) for x in tokens_input_ids],
        "tokens_loss_mask": [int(x) for x in tokens_loss_mask],
        "student_model_path": row["student_model_path"],
        "teacher_model_path": row["teacher_model_path"],
        "ckpt_step": int(row["ckpt_step"]),
        "src_path": row["src_path"],
        # ---- truncation provenance ----
        "kinf_k_eff": int(k_eff),
        "kinf_stop_reason": row.get("stop_reason", ""),
        "truncated_to_k": int(k_use),
        "is_partial_kept": bool(k_use < target_k),
    }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kinf_parquet", required=True,
                   help="Phase-2 kinf parquet (output of "
                        "dagger_teacher_label_xtok_kinf.py).")
    p.add_argument("--student_model", required=True,
                   help="Path to student tokenizer (must match the one "
                        "used to produce kinf_parquet).")
    p.add_argument("--k", type=int, required=True,
                   help="Target number of teacher steps to keep.")
    p.add_argument("--keep_partial",
                   choices=["drop", "keep"], default="drop",
                   help="What to do with rows where k_eff < target k. "
                        "drop -> match strict _2step.py semantics; "
                        "keep -> keep the whole short trajectory at k_eff.")
    p.add_argument("--out_parquet", required=True)
    args = p.parse_args()

    from transformers import AutoTokenizer

    print(f"[truncate-kinf] loading kinf parquet: {args.kinf_parquet}",
          flush=True)
    df = pd.read_parquet(args.kinf_parquet)
    n_in = len(df)
    print(f"[truncate-kinf] {n_in} rows in input", flush=True)
    if n_in == 0:
        sys.exit("[truncate-kinf] empty input parquet")

    print(f"[truncate-kinf] loading student tokenizer: {args.student_model}",
          flush=True)
    student_tokenizer = AutoTokenizer.from_pretrained(
        args.student_model, trust_remote_code=True,
    )

    t_start = time.time()
    out_rows: list[dict] = []
    n_drop_zero_keff = 0
    n_drop_short = 0
    n_kept_full = 0
    n_kept_partial = 0
    for _, row in df.iterrows():
        rd = row.to_dict()
        k_eff = int(rd.get("k_eff", 0))
        if k_eff <= 0:
            n_drop_zero_keff += 1
            continue
        if k_eff < args.k and args.keep_partial == "drop":
            n_drop_short += 1
            continue
        out = truncate_row(rd, args.k, args.keep_partial, student_tokenizer)
        if out is None:
            n_drop_short += 1
            continue
        if out["truncated_to_k"] < args.k:
            n_kept_partial += 1
        else:
            n_kept_full += 1
        out_rows.append(out)

    df_out = pd.DataFrame(out_rows)
    if len(df_out):
        df_out = df_out.sort_values(
            by=["gamefile_id", "rollout_idx", "turn_idx"]
        ).reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_parquet)) or ".",
                exist_ok=True)
    df_out.to_parquet(args.out_parquet, engine="pyarrow", index=False)
    size_mb = os.path.getsize(args.out_parquet) / (1024 * 1024)
    total_loss_ones = int(df_out["response_loss_ones"].sum()) if len(df_out) else 0
    wall = time.time() - t_start
    print(
        f"[truncate-kinf] wrote {args.out_parquet} ({size_mb:.1f} MB)  "
        f"rows={len(df_out)}  trainable_tokens(student)={total_loss_ones}  "
        f"wall={wall:.1f}s",
        flush=True,
    )
    print(
        f"[truncate-kinf]  in={n_in}  kept_full={n_kept_full}  "
        f"kept_partial={n_kept_partial}  drop_zero_keff={n_drop_zero_keff}  "
        f"drop_short={n_drop_short}",
        flush=True,
    )

    manifest = {
        "phase": "dagger_phase2_kinf_truncate",
        "kinf_parquet": os.path.abspath(args.kinf_parquet),
        "out_parquet": os.path.abspath(args.out_parquet),
        "student_model": args.student_model,
        "target_k": int(args.k),
        "keep_partial": args.keep_partial,
        "n_input_rows": int(n_in),
        "n_output_rows": int(len(df_out)),
        "n_kept_full": int(n_kept_full),
        "n_kept_partial": int(n_kept_partial),
        "n_drop_zero_keff": int(n_drop_zero_keff),
        "n_drop_short": int(n_drop_short),
        "trainable_tokens_total_student": int(total_loss_ones),
        "trainable_tokens_per_row_mean_student":
            float(df_out["response_loss_ones"].mean()) if len(df_out) else 0.0,
        "by_task_type": {
            t: int(c) for t, c in
            df_out["task_type"].value_counts().to_dict().items()
        } if len(df_out) else {},
        "wall_time_s": wall,
    }
    sidecar = args.out_parquet.replace(".parquet", ".manifest.json")
    with open(sidecar, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"[truncate-kinf] manifest -> {sidecar}", flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
