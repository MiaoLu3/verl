"""DAgger Phase 2 (cross-tokenizer): label student-visited states with the
teacher's expert action when student and teacher are from DIFFERENT
tokenizer families (e.g. Qwen2.5-0.5B student + Qwen3-8B teacher).

Why a separate file?
--------------------
The single-family labeler ``dagger_teacher_label.py`` feeds the rollout's
exact ``tokens.input_ids`` to the teacher engine, which only works when
student and teacher share a vocabulary. For cross-family DAgger we have
to bridge at the **text** level: decode the student's prefix with the
student tokenizer, re-encode with the teacher tokenizer, generate, then
emit a messages-format parquet that the student's SFT pipeline
(``MultiTurnSFTDataset``) can re-tokenize itself.

Output schema
-------------
Designed for ``PretokenizedSFTDataset`` -- the Qwen3 single-family
DAgger pipeline already uses that path because ``MultiTurnSFTDataset``
would unconditionally loss-mask every assistant turn (which here
includes the student's failing historical actions, not just the
teacher's expert action). We therefore re-tokenize prefix+response
under the *student* tokenizer and emit the explicit token tape +
loss-mask:

    tokens_input_ids  : student_tok(prefix) ++ student_tok(teacher_resp)
                        (concatenated, byte-faithful when BPE doesn't
                        merge across the ``<|im_start|>assistant\\n``
                        boundary -- which it shouldn't, since that's a
                        special-token + newline, both atomic).
    tokens_loss_mask  : 0s for the prefix region, 1s for the teacher
                        response region. Loss is computed *only* on the
                        teacher response.
    messages          : list[{role, content}] kept as a sanity column;
                        not used by PretokenizedSFTDataset, but useful
                        for debugging.
    enable_thinking   : True (teacher rolls with thinking; preserved
                        verbatim in messages and in the tape).
    response_loss_ones: sum(tokens_loss_mask) -- count of trainable
                        tokens; consumed by Phase-3 token-budget match.
    gamefile_id, task_type, rollout_idx, turn_idx, student_won, ...
    student_model_path, teacher_model_path, ckpt_step

Usage
-----
    python -m recipe.alfworld.dagger_teacher_label_xtok \\
        --student_run_dir /path/to/student_rollouts/dagger_qwen2.5_0.5b_... \\
        --student_model   /path/to/checkpoints/merged_hf/qwen2.5_0.5b_sft_... \\
        --teacher_model   /path/to/checkpoints/merged_hf/qwen3_8b_rl_step570 \\
        --out_parquet     /path/to/sft_data/dagger/qwen2.5_0.5b_A_on_B_xtok_step570.parquet \\
        --tp 4 --concurrency 32 --temperature 0.4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from glob import glob
from typing import Any

import pandas as pd


_IM_SPLIT_RE = re.compile(
    r"<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>|$)", re.DOTALL,
)


def _parse_chat_messages(decoded: str) -> list[dict]:
    out: list[dict] = []
    for m in _IM_SPLIT_RE.finditer(decoded):
        out.append({"role": m.group(1), "content": m.group(2).rstrip()})
    return out


def _str_to_bool(s: str) -> bool:
    s = s.strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {s!r}")


def _assistant_turn_starts(loss_mask: list[int]) -> list[int]:
    """Indices ``i`` where ``loss_mask[i]==1 and loss_mask[i-1]==0`` -- the
    start of each assistant-generated span. The slice ``input_ids[:i]`` is
    exactly the prompt the student conditioned on at turn k (still in the
    student's vocabulary).
    """
    starts: list[int] = []
    for i in range(1, len(loss_mask)):
        if loss_mask[i] == 1 and loss_mask[i - 1] == 0:
            starts.append(i)
    return starts


# ----------------------------------------------------------------------
# vLLM teacher engine (token-level interface; we feed it teacher-tokenized
# prompt ids regardless of where the text came from).
# ----------------------------------------------------------------------
class TeacherEngine:
    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int,
        max_model_len: int,
        gpu_memory_utilization: float,
        enforce_eager: bool,
        dtype: str,
    ):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        print(
            f"[teacher-xtok] loading vllm AsyncLLM model={model_path} tp={tensor_parallel_size} "
            f"max_model_len={max_model_len} gpu_util={gpu_memory_utilization} "
            f"enforce_eager={enforce_eager} dtype={dtype}",
            flush=True,
        )
        t0 = time.time()
        engine_args = AsyncEngineArgs(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            dtype=dtype,
            trust_remote_code=True,
            disable_log_stats=True,
            enable_log_requests=False,
        )
        self.engine = AsyncLLM.from_engine_args(engine_args)
        print(f"[teacher-xtok] vllm AsyncLLM loaded in {time.time() - t0:.1f}s", flush=True)
        self._req_seq = 0
        self._req_seq_lock = asyncio.Lock()

    async def _next_req_id(self, base: str) -> str:
        async with self._req_seq_lock:
            self._req_seq += 1
            n = self._req_seq
        return f"{base}-{n}"

    async def generate(
        self,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        request_id: str,
        stop_token_ids: list[int] | None = None,
    ) -> tuple[list[int], str | None]:
        from vllm import SamplingParams as VLSP
        from vllm import TokensPrompt

        sp_kwargs = dict(
            temperature=float(sampling_params.get("temperature", 0.4)),
            top_p=float(sampling_params.get("top_p", 1.0)),
            top_k=int(sampling_params.get("top_k", -1)),
            repetition_penalty=float(sampling_params.get("repetition_penalty", 1.0)),
            max_tokens=int(sampling_params.get("max_tokens", 4096)),
        )
        if stop_token_ids:
            sp_kwargs["stop_token_ids"] = list(stop_token_ids)
        vllm_sp = VLSP(**sp_kwargs)

        prompt = TokensPrompt(prompt_token_ids=list(prompt_ids))
        rid = await self._next_req_id(request_id)

        final_output = None
        async for out in self.engine.generate(
            prompt=prompt, sampling_params=vllm_sp, request_id=rid,
        ):
            final_output = out
        if final_output is None:
            raise RuntimeError(f"vllm AsyncLLM yielded no outputs for request {rid}")
        gen = final_output.outputs[0]
        return list(gen.token_ids), getattr(gen, "finish_reason", None)


# ----------------------------------------------------------------------
# Build state batch from Phase-1 student dump (cross-tokenizer flavour:
# we additionally decode the prefix with the *student* tokenizer so the
# downstream worker can re-encode it under the teacher tokenizer).
# ----------------------------------------------------------------------
def collect_states(
    student_run_dir: str,
    keep: str,
    student_tokenizer,
) -> list[dict]:
    pattern = os.path.join(student_run_dir, "by_task_type", "*", "*.jsonl")
    files = sorted(glob(pattern))
    if not files:
        sys.exit(f"[teacher-xtok] no JSONL files matched {pattern}")
    print(f"[teacher-xtok] found {len(files)} student trajectory jsonls", flush=True)

    states: list[dict] = []
    n_skipped_filter = 0
    n_skipped_bad = 0
    for path in files:
        try:
            with open(path) as f:
                rec = json.load(f)
        except Exception as e:
            print(f"[teacher-xtok] skip {path}: {type(e).__name__}: {e}", file=sys.stderr)
            n_skipped_bad += 1
            continue
        if keep == "won" and not rec.get("won", False):
            n_skipped_filter += 1
            continue
        if keep == "losing" and rec.get("won", False):
            n_skipped_filter += 1
            continue

        ids = rec.get("tokens", {}).get("input_ids") or []
        mask = rec.get("tokens", {}).get("loss_mask") or []
        if not ids or not mask or len(ids) != len(mask):
            print(
                f"[teacher-xtok] skip {path}: missing or mismatched tokens "
                f"(ids={len(ids)} mask={len(mask)})",
                file=sys.stderr,
            )
            n_skipped_bad += 1
            continue

        starts = _assistant_turn_starts(mask)
        if not starts:
            n_skipped_bad += 1
            continue

        gid = rec.get("gamefile_id", "unknown")
        task_type = rec.get("task_type", "unknown")
        rollout_idx = int(rec.get("rollout_idx", 0))
        won = bool(rec.get("won", False))
        ids_int = [int(x) for x in ids]
        for k, s in enumerate(starts):
            prefix_ids_student = list(ids_int[:s])
            # Decode the prefix in the STUDENT vocabulary -> ChatML text.
            # Historical <think>...</think> blocks survive because we
            # don't go through apply_chat_template.
            prefix_text = student_tokenizer.decode(
                prefix_ids_student, skip_special_tokens=False,
            )
            states.append({
                "gamefile_id": gid,
                "task_type": task_type,
                "rollout_idx": rollout_idx,
                "turn_idx": int(k),
                "student_won": won,
                "prefix_text": prefix_text,
                "prefix_len_student": int(len(prefix_ids_student)),
                "src_path": path,
            })

    print(
        f"[teacher-xtok] collected {len(states)} (gid, turn) states "
        f"(skipped_filter={n_skipped_filter}, skipped_bad={n_skipped_bad}, "
        f"filter={keep})",
        flush=True,
    )
    return states


# ----------------------------------------------------------------------
# Main async driver
# ----------------------------------------------------------------------
async def _run(args):
    from transformers import AutoTokenizer

    student_tokenizer = AutoTokenizer.from_pretrained(
        args.student_model, trust_remote_code=True,
    )
    teacher_tokenizer = AutoTokenizer.from_pretrained(
        args.teacher_model, trust_remote_code=True,
    )
    teacher_im_end_id = teacher_tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(teacher_im_end_id, int) or teacher_im_end_id < 0:
        sys.exit("[teacher-xtok] could not resolve <|im_end|> token id from teacher tokenizer")
    print(
        f"[teacher-xtok] student_tok={args.student_model} "
        f"teacher_tok={args.teacher_model} teacher_im_end_id={teacher_im_end_id}",
        flush=True,
    )

    states = collect_states(args.student_run_dir, args.keep, student_tokenizer)
    if args.max_states > 0:
        states = states[: args.max_states]
        print(f"[teacher-xtok] truncated to first {len(states)} states (--max_states)",
              flush=True)

    # Re-encode each prefix under the teacher tokenizer and length-filter
    # against teacher max_model_len.
    prepared: list[dict] = []
    n_too_long = 0
    for s in states:
        teacher_prompt_ids = teacher_tokenizer(
            s["prefix_text"], add_special_tokens=False,
        ).input_ids
        if len(teacher_prompt_ids) + args.max_tokens_per_turn > args.max_model_len:
            n_too_long += 1
            continue
        s["teacher_prompt_ids"] = list(teacher_prompt_ids)
        prepared.append(s)
    print(
        f"[teacher-xtok] kept {len(prepared)} states "
        f"(dropped {n_too_long} too-long for max_model_len={args.max_model_len} "
        f"with max_tokens={args.max_tokens_per_turn})",
        flush=True,
    )
    if not prepared:
        sys.exit("[teacher-xtok] no states to label after length filter")

    teacher = TeacherEngine(
        model_path=args.teacher_model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=bool(args.enforce_eager),
        dtype=args.dtype,
    )

    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens_per_turn,
        "repetition_penalty": 1.0,
    }
    print(f"[teacher-xtok] sampling_params={sampling_params}", flush=True)

    queue: asyncio.Queue = asyncio.Queue()
    for s in prepared:
        queue.put_nowait(s)
    for _ in range(args.concurrency):
        queue.put_nowait(None)

    results: list[dict] = []
    results_lock = asyncio.Lock()
    t_start = time.time()
    n_done = 0
    n_total = len(prepared)

    async def _worker(wid: int):
        nonlocal n_done
        while True:
            s = await queue.get()
            if s is None:
                queue.task_done()
                return
            t0 = time.time()
            try:
                resp_ids, finish = await teacher.generate(
                    prompt_ids=s["teacher_prompt_ids"],
                    sampling_params=sampling_params,
                    request_id=f"{s['gamefile_id']}__r{s['rollout_idx']}__t{s['turn_idx']}",
                    stop_token_ids=[teacher_im_end_id],
                )
            except Exception as e:
                print(
                    f"[teacher-xtok] FAIL gid={s['gamefile_id']} t={s['turn_idx']} "
                    f"worker={wid}: {type(e).__name__}: {e}",
                    flush=True,
                )
                queue.task_done()
                continue

            # Mirror the rollout convention: every assistant turn ends with
            # <|im_end|>. vLLM may or may not include it depending on
            # version; append iff missing.
            if not resp_ids or resp_ids[-1] != teacher_im_end_id:
                resp_ids = list(resp_ids) + [teacher_im_end_id]
            else:
                resp_ids = list(resp_ids)

            # Decode teacher response in TEACHER vocab -> text, then strip
            # the trailing <|im_end|> for messages-format.
            try:
                teacher_resp_text = teacher_tokenizer.decode(
                    resp_ids, skip_special_tokens=False,
                )
            except Exception as e:
                teacher_resp_text = f"<decode failed: {e}>"

            content = teacher_resp_text.rstrip()
            if content.endswith("<|im_end|>"):
                content = content[: -len("<|im_end|>")].rstrip()

            # Reconstruct the prefix as messages by parsing the student-
            # decoded text, then append the teacher's response as the
            # final assistant turn.
            #
            # The decoded prefix ends at the "<|im_start|>assistant\n"
            # boundary the student would have continued from, with no
            # closing <|im_end|>. _IM_SPLIT_RE happily matches that as a
            # trailing assistant turn with empty content -- if we keep it,
            # the row ends up with two consecutive assistant turns (an
            # empty one followed by the teacher's), which Qwen-style chat
            # templates render as "<|im_start|>assistant\n<|im_end|>\n
            # <|im_start|>assistant\n..." -- garbage that teaches the
            # student to emit an empty turn after every user observation.
            # Drop the empty trailing assistant message before appending.
            prefix_messages = _parse_chat_messages(s["prefix_text"])
            if (
                prefix_messages
                and prefix_messages[-1].get("role") == "assistant"
                and not prefix_messages[-1].get("content", "").strip()
            ):
                prefix_messages = prefix_messages[:-1]
            messages = list(prefix_messages) + [
                {"role": "assistant", "content": content}
            ]

            # Re-tokenize prefix + teacher response under the *student*
            # tokenizer to produce a PretokenizedSFTDataset-compatible row:
            # tokens_input_ids = student_ids(prefix) ++ student_ids(resp)
            # tokens_loss_mask = [0]*len(prefix_ids) + [1]*len(resp_ids)
            #
            # This is the load-bearing piece for cross-tokenizer DAgger:
            # MultiTurnSFTDataset would compute loss on every assistant
            # turn (including the student's failing historical actions
            # baked into the prefix), so we can't go through that path.
            # PretokenizedSFTDataset reads the explicit mask we write here
            # and only computes loss on tokens=1 -- i.e. just the teacher
            # response. Same contract the single-family Qwen3 labeler
            # honours, just re-tokenized under the student vocab.
            prefix_text = s["prefix_text"]
            full_text = prefix_text + teacher_resp_text
            try:
                full_ids = student_tokenizer(
                    full_text, add_special_tokens=False,
                ).input_ids
                prefix_only_ids = student_tokenizer(
                    prefix_text, add_special_tokens=False,
                ).input_ids
                prefix_len = len(prefix_only_ids)
                # Sanity: prefix tokens should be a clean prefix of the
                # full tokenization. The boundary is at "<|im_start|>
                # assistant\n" -- a special token followed by '\n' --
                # which is BPE-atomic, so this should always hold. If a
                # tokenizer corner case breaks the invariant, fall back
                # to separate-then-concat (loses byte-faithfulness across
                # the boundary but keeps the mask correct).
                if list(full_ids[:prefix_len]) != list(prefix_only_ids):
                    resp_only_ids = student_tokenizer(
                        teacher_resp_text, add_special_tokens=False,
                    ).input_ids
                    tokens_input_ids = list(prefix_only_ids) + list(resp_only_ids)
                else:
                    tokens_input_ids = list(full_ids)
                tokens_loss_mask = (
                    [0] * prefix_len
                    + [1] * (len(tokens_input_ids) - prefix_len)
                )
                response_loss_ones = int(sum(tokens_loss_mask))
            except Exception as e:
                print(
                    f"[teacher-xtok] tokenize FAIL gid={s['gamefile_id']} "
                    f"t={s['turn_idx']} worker={wid}: {type(e).__name__}: {e}",
                    flush=True,
                )
                queue.task_done()
                continue

            row = {
                "messages": messages,
                "tools": [],
                "enable_thinking": True,
                "gamefile_id": s["gamefile_id"],
                "task_type": s["task_type"],
                "rollout_idx": int(s["rollout_idx"]),
                "turn_idx": int(s["turn_idx"]),
                "student_won": bool(s["student_won"]),
                "won": True,  # treating teacher action as gold
                "prompt_length_teacher": int(len(s["teacher_prompt_ids"])),
                "prompt_length_student": int(prefix_len),
                "response_length_teacher": int(len(resp_ids)),
                "response_loss_ones": response_loss_ones,
                "pretok_input_len": int(len(tokens_input_ids)),
                "tokens_input_ids": [int(x) for x in tokens_input_ids],
                "tokens_loss_mask": [int(x) for x in tokens_loss_mask],
                "student_model_path": args.student_model,
                "teacher_model_path": args.teacher_model,
                "ckpt_step": int(args.ckpt_step),
                "finish_reason": finish or "",
                "src_path": s["src_path"],
            }

            elapsed = time.time() - t0
            async with results_lock:
                results.append(row)
                n_done += 1
                cur_done = n_done
            if cur_done == 1 or cur_done % max(1, n_total // 20) == 0 or cur_done == n_total:
                total_elapsed = time.time() - t_start
                rate = cur_done / max(1e-6, total_elapsed)
                print(
                    f"[teacher-xtok] [{cur_done}/{n_total}] gid={s['gamefile_id']} "
                    f"t={s['turn_idx']} t_prompt_len={len(s['teacher_prompt_ids'])} "
                    f"t_resp_len={len(resp_ids)} s_resp_len={response_loss_ones} "
                    f"ep={elapsed:.1f}s rate={rate:.2f}/s total={total_elapsed:.1f}s",
                    flush=True,
                )
            queue.task_done()

    workers = [asyncio.create_task(_worker(w)) for w in range(args.concurrency)]
    await asyncio.gather(*workers)

    # ----------------------------------------------------------------
    # Write parquet
    # ----------------------------------------------------------------
    df = pd.DataFrame(results)
    df = df.sort_values(by=["gamefile_id", "rollout_idx", "turn_idx"]).reset_index(drop=True)
    print(f"[teacher-xtok] writing {len(df)} rows -> {args.out_parquet}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_parquet)) or ".", exist_ok=True)
    df.to_parquet(args.out_parquet, engine="pyarrow", index=False)
    size_mb = os.path.getsize(args.out_parquet) / (1024 * 1024)
    total_loss_ones = int(df["response_loss_ones"].sum()) if len(df) else 0
    print(
        f"[teacher-xtok] wrote {args.out_parquet} ({size_mb:.1f} MB)  "
        f"rows={len(df)}  trainable_tokens(student)={total_loss_ones}",
        flush=True,
    )

    manifest = {
        "phase": "dagger_phase2_xtok",
        "student_run_dir": os.path.abspath(args.student_run_dir),
        "student_model": args.student_model,
        "teacher_model": args.teacher_model,
        "ckpt_step": int(args.ckpt_step),
        "out_parquet": os.path.abspath(args.out_parquet),
        "n_rows": int(len(df)),
        "n_unique_games": int(df["gamefile_id"].nunique()) if len(df) else 0,
        "trainable_tokens_total_student": int(total_loss_ones),
        "trainable_tokens_per_row_mean_student":
            float(df["response_loss_ones"].mean()) if len(df) else 0.0,
        "by_task_type": {
            t: int(c) for t, c in df["task_type"].value_counts().to_dict().items()
        } if len(df) else {},
        "sampling_params": sampling_params,
        "max_model_len": int(args.max_model_len),
        "max_tokens_per_turn": int(args.max_tokens_per_turn),
        "keep_filter": args.keep,
        "prefix_source": "student_decoded_text_re_encoded_with_teacher",
        "output_format": "pretokenized_for_PretokenizedSFTDataset(+messages_sanity)",
        "args": {k: v for k, v in vars(args).items()},
        "wall_time_s": time.time() - t_start,
    }
    sidecar = args.out_parquet.replace(".parquet", ".manifest.json")
    with open(sidecar, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"[teacher-xtok] manifest -> {sidecar}", flush=True)

    return manifest


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--student_run_dir", required=True,
                   help="Phase-1 dump root: <root>/by_task_type/<task>/<gid>__rollout_<n>.jsonl.")
    p.add_argument("--student_model", required=True,
                   help="Path to the student HF ckpt (used for tokenizer-only decoding "
                        "of the rollout prefix and re-tokenizing the teacher response "
                        "for the trainable-token count).")
    p.add_argument("--teacher_model", required=True,
                   help="Path to the teacher HF ckpt (e.g. merged_hf/qwen3_8b_rl_step570). "
                        "Used by the vLLM engine and for re-encoding/decoding teacher I/O.")
    p.add_argument("--out_parquet", required=True,
                   help="Output SFT parquet path (messages-format).")
    p.add_argument("--ckpt_step", type=int, default=570,
                   help="Teacher ckpt step (metadata only).")

    p.add_argument("--keep", choices=["all", "won", "losing"], default="all",
                   help="Filter student trajectories by outcome before extracting states.")
    p.add_argument("--max_states", type=int, default=-1,
                   help="If >0, cap total (gid, turn) states (post-sort). For smoke tests.")

    # vLLM engine
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--enforce_eager", action="store_true", default=False)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--concurrency", type=int, default=32)

    # Sampling
    p.add_argument("--temperature", type=float, default=0.4)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=-1)
    p.add_argument("--max_tokens_per_turn", type=int, default=4096)
    return p.parse_args()


def main():
    args = parse_args()
    for k, v in sorted(vars(args).items()):
        print(f"[teacher-xtok] arg.{k} = {v}", flush=True)
    asyncio.run(_run(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
