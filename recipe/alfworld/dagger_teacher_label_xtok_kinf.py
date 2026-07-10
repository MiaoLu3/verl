"""DAgger Phase 2 (cross-tokenizer, **k-unbounded** teacher rollout).

Sibling of ``dagger_teacher_label_xtok_2step.py``. Same cross-family
bridging (student/teacher tokenizers can differ; we re-tokenize with the
student tokenizer for the SFT-pipeline-compatible output), but instead
of taking exactly ``k`` teacher steps per student state and dropping the
entire row on any failure, we run the teacher until one of:

    * env returns done=True after a teacher step       -> stop=env_done
    * teacher fails to produce a parseable <action>    -> stop=teacher_no_action
    * teacher emits an action not in admissible set    -> stop=action_not_admissible
    * env returns "Nothing happens." after teacher act -> stop=env_rejection_obs
    * runtime length filter exceeded                   -> stop=length_filter_runtime
    * we hit the ``--k_max`` upper bound               -> stop=max_k_reached

We always save the **partial trajectory up to k_eff clean teacher steps**,
where a "clean" step is one whose response parsed cleanly AND was
admissible AND did not cause env rejection. Specifically:

    * teacher_no_action / action_not_admissible / length_filter_runtime at
      step j  ->  k_eff = j      (failing step's response NOT saved)
    * env_rejection_obs at step j -> k_eff = j  (this step's response NOT
      saved, matching the strict-drop behaviour of _2step.py for
      consistency with k=3 baselines)
    * env_done at step j   -> k_eff = j + 1     (this step IS counted)
    * max_k_reached after step j -> k_eff = j + 1 (env not stepped after)

Per row we save **segment-aligned text chunks** so that a companion
script can later cheaply truncate to any target k <= k_eff without
re-running the teacher:

    seg_texts: list[str]   = [prefix,
                              teacher_resp[0], user_turn[0],
                              teacher_resp[1], user_turn[1], ...,
                              teacher_resp[k_eff - 1]]
    seg_masks: list[int]   = [0, 1, 0, 1, 0, ..., 1]  (same length)

So len(seg_texts) == 2 * k_eff. To truncate to k <= k_eff: take
``seg_texts[:2*k]`` / ``seg_masks[:2*k]``, concat, re-tokenize with
student tokenizer, derive ``tokens_input_ids`` / ``tokens_loss_mask``
exactly as we do below for the full-k_eff materialisation.

We also save per-step accounting:

    step_loss_ones:  list[int]  (length k_eff) -- student-tokenizer
                                                  trainable tokens per step
    step_teacher_resp_tokens: list[int] (length k_eff) -- teacher-tokenizer
                                                  response tokens per step
                                                  (includes <|im_end|>)
    step_env_done:   list[bool]  -- env_done flag after each clean step's
                                    env.step (length k_eff iff stop in
                                    {env_done, env_rejection_obs} or the
                                    failure was pre-env-step; else
                                    k_eff - 1 for max_k_reached)
    step_env_reward: list[float] -- same length as step_env_done

Materialised SFT fields (matching _2step.py's output schema, but at
k = k_eff -- i.e., the FULL kinf trajectory):

    tokens_input_ids
    tokens_loss_mask
    response_loss_ones
    messages (sanity reconstruction)
    teacher_actions  (length k_eff)
    finish_reasons   (length k_eff)
    env_dones        (length k_eff if env stepped after last clean step,
                      else k_eff - 1)
    env_rewards      (same length as env_dones)
    pretok_input_len
    prompt_length_student_initial
    gamefile_id, task_type, rollout_idx, turn_idx, student_won, src_path

Usage
-----
    python -m recipe.alfworld.dagger_teacher_label_xtok_kinf \\
        --student_run_dir /path/to/student_rollouts/phase1_... \\
        --student_model   /path/to/checkpoints/merged_hf/qwen3_0.6b_sft_... \\
        --teacher_model   /path/to/checkpoints/merged_hf/qwen3_8b_rl_step570 \\
        --alf_config_path recipe/alfworld/config_tw.yaml \\
        --out_parquet     /path/to/sft_data/dagger/<exp>_p2_kinf.parquet \\
        --k_max 50 --max_assistant_turns 50 \\
        --tp 4 --concurrency 32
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
_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
_ADMIS_RE = re.compile(
    r"admissible actions of the current situation are:\s*(\[[^\]]*\])\.?",
    re.IGNORECASE,
)
_NOTHING_RE = re.compile(r"Nothing happens\.", re.IGNORECASE)


def _parse_admissible_from_text(text: str) -> list[str] | None:
    m = _ADMIS_RE.search(text)
    if not m:
        return None
    return re.findall(r"'([^']+)'", m.group(1))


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


def _parse_action(text: str) -> str | None:
    m = _ACTION_RE.findall(text)
    if not m:
        return None
    return m[-1].strip()


def _assistant_turn_starts(loss_mask: list[int]) -> list[int]:
    starts: list[int] = []
    for i in range(1, len(loss_mask)):
        if loss_mask[i] == 1 and loss_mask[i - 1] == 0:
            starts.append(i)
    return starts


def _extract_student_actions_from_messages(messages: list[dict]) -> list[str]:
    actions: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        a = _parse_action(m.get("content", "") or "")
        actions.append(a or "")
    return actions


# ----------------------------------------------------------------------
# vLLM teacher engine -- same as _2step.py.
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
            f"[teacher-xtok-kinf] loading vllm AsyncLLM model={model_path} "
            f"tp={tensor_parallel_size} max_model_len={max_model_len} "
            f"gpu_util={gpu_memory_utilization} enforce_eager={enforce_eager} "
            f"dtype={dtype}",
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
        print(
            f"[teacher-xtok-kinf] vllm AsyncLLM loaded in {time.time() - t0:.1f}s",
            flush=True,
        )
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
# State collection -- identical to _2step.py.
# ----------------------------------------------------------------------
def collect_states(
    student_run_dir: str,
    keep: str,
    student_tokenizer,
) -> list[dict]:
    pattern = os.path.join(student_run_dir, "by_task_type", "*", "*.jsonl")
    files = sorted(glob(pattern))
    if not files:
        sys.exit(f"[teacher-xtok-kinf] no JSONL files matched {pattern}")
    print(
        f"[teacher-xtok-kinf] found {len(files)} student trajectory jsonls",
        flush=True,
    )

    states: list[dict] = []
    n_skipped_filter = 0
    n_skipped_bad = 0
    for path in files:
        try:
            with open(path) as f:
                rec = json.load(f)
        except Exception as e:
            print(
                f"[teacher-xtok-kinf] skip {path}: {type(e).__name__}: {e}",
                file=sys.stderr,
            )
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
        gamefile = rec.get("gamefile") or rec.get("gamefile_path") or ""
        msgs = rec.get("messages") or []
        student_actions = _extract_student_actions_from_messages(msgs)
        if len(student_actions) < len(starts):
            n_skipped_bad += 1
            continue

        ids_int = [int(x) for x in ids]
        for k, s in enumerate(starts):
            prefix_text = student_tokenizer.decode(
                ids_int[:s], skip_special_tokens=False,
            )
            states.append({
                "gamefile": gamefile,
                "gamefile_id": gid,
                "task_type": task_type,
                "rollout_idx": rollout_idx,
                "turn_idx": int(k),
                "student_won": won,
                "prefix_text": prefix_text,
                "prefix_len_student": int(s),
                "student_actions_so_far": list(student_actions[:k]),
                "src_path": path,
            })

    print(
        f"[teacher-xtok-kinf] collected {len(states)} (gid, turn) states "
        f"(skipped_filter={n_skipped_filter}, skipped_bad={n_skipped_bad}, "
        f"filter={keep})",
        flush=True,
    )
    return states


# ----------------------------------------------------------------------
# ALFWorld user-turn rendering -- identical to _2step.py.
# ----------------------------------------------------------------------
def _format_alfworld_user_text(obs: str, admissible: list[str]) -> str:
    from .prompts import ALFWORLD_TEMPLATE_NO_HIS_V2
    reformatted = "\n ".join(f"'{s}'" for s in admissible if s != "help")
    return ALFWORLD_TEMPLATE_NO_HIS_V2.format(
        current_observation=obs,
        admissible_actions=reformatted,
    )


def _wrap_user_turn(text: str) -> str:
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


# ----------------------------------------------------------------------
# Main async driver
# ----------------------------------------------------------------------
async def _run(args):
    import ray
    from transformers import AutoTokenizer

    if not ray.is_initialized():
        ray.init(
            ignore_reinit_error=True,
            num_cpus=int(args.num_cpus),
            include_dashboard=False,
            log_to_driver=True,
        )

    student_tokenizer = AutoTokenizer.from_pretrained(
        args.student_model, trust_remote_code=True,
    )
    teacher_tokenizer = AutoTokenizer.from_pretrained(
        args.teacher_model, trust_remote_code=True,
    )
    teacher_im_end_id = teacher_tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(teacher_im_end_id, int) or teacher_im_end_id < 0:
        sys.exit("[teacher-xtok-kinf] could not resolve <|im_end|> id from teacher tokenizer")
    print(
        f"[teacher-xtok-kinf] student_tok={args.student_model} "
        f"teacher_tok={args.teacher_model} teacher_im_end_id={teacher_im_end_id} "
        f"k_max={args.k_max} max_assistant_turns={args.max_assistant_turns}",
        flush=True,
    )

    states = collect_states(args.student_run_dir, args.keep, student_tokenizer)
    if args.max_states > 0:
        states = states[: args.max_states]
        print(
            f"[teacher-xtok-kinf] truncated to first {len(states)} states (--max_states)",
            flush=True,
        )

    # Pre-tokenize each prefix under the teacher tokenizer and apply a
    # generous up-front length filter (we still re-check per-step at
    # runtime). For kinf the worst case is k_max steps' worth of teacher
    # responses + interleaved env user turns, but rather than reject any
    # state that could conceivably overflow, we use a soft estimate and
    # rely on the runtime length_filter_runtime check to gracefully stop
    # individual states early.
    EST_USER_TURN_TOK = 512
    SOFT_BUDGET = (
        args.k_max * args.max_tokens_per_turn
        + max(0, args.k_max - 1) * EST_USER_TURN_TOK
    )
    prepared: list[dict] = []
    n_too_long_hard = 0
    for s in states:
        teacher_prompt_ids = teacher_tokenizer(
            s["prefix_text"], add_special_tokens=False,
        ).input_ids
        # Hard reject only if even 1 teacher step couldn't fit
        if len(teacher_prompt_ids) + args.max_tokens_per_turn > args.max_model_len:
            n_too_long_hard += 1
            continue
        s["teacher_prompt_ids_step1"] = list(teacher_prompt_ids)
        # Per-state cap: never exceed k_max, never exceed
        # (max_assistant_turns - turn_idx) so we end at the same global
        # turn budget the student rollout used.
        per_state_k_cap = max(
            1,
            min(
                int(args.k_max),
                int(args.max_assistant_turns) - int(s["turn_idx"]),
            ),
        )
        s["per_state_k_cap"] = per_state_k_cap
        prepared.append(s)
    print(
        f"[teacher-xtok-kinf] kept {len(prepared)} states "
        f"(dropped {n_too_long_hard} hard-too-long for "
        f"max_model_len={args.max_model_len}, soft_budget={SOFT_BUDGET})",
        flush=True,
    )
    if not prepared:
        sys.exit("[teacher-xtok-kinf] no states to label after length filter")

    teacher = TeacherEngine(
        model_path=args.teacher_model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=bool(args.enforce_eager),
        dtype=args.dtype,
    )

    from .alfworld_env_pool import AlfWorldEnvPool
    pool_size = int(args.pool_size or args.concurrency)
    print(
        f"[teacher-xtok-kinf] starting AlfWorldEnvPool size={pool_size}",
        flush=True,
    )
    pool = AlfWorldEnvPool(
        alf_config_path=args.alf_config_path,
        pool_size=pool_size,
        seed_base=int(args.seed_base),
        is_train=True,
        history_length=0,
    )
    print("[teacher-xtok-kinf] env pool ready", flush=True)

    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens_per_turn,
        "repetition_penalty": 1.0,
    }
    print(f"[teacher-xtok-kinf] sampling_params={sampling_params}", flush=True)

    queue: asyncio.Queue = asyncio.Queue()
    for s in prepared:
        queue.put_nowait(s)
    for _ in range(args.concurrency):
        queue.put_nowait(None)

    results: list[dict] = []
    results_lock = asyncio.Lock()
    # NOTE: under kinf semantics, "drops" are stop_reasons -- counting them
    # for observability, but they do NOT discard the row anymore.
    stop_counts: dict[str, int] = {
        "env_done": 0,
        "max_k_reached": 0,
        "teacher_no_action": 0,
        "action_not_admissible": 0,
        "env_rejection_obs": 0,
        "length_filter_runtime": 0,
        "env_replay_fail": 0,
        "env_done_early": 0,
        "tokenize_fail": 0,
        "boundary_drift": 0,
    }
    stop_lock = asyncio.Lock()
    t_start = time.time()
    n_done = 0
    n_total = len(prepared)

    async def _bump_stop(reason: str):
        async with stop_lock:
            stop_counts[reason] = stop_counts.get(reason, 0) + 1

    async def _worker(wid: int):
        nonlocal n_done
        while True:
            s = await queue.get()
            if s is None:
                queue.task_done()
                return
            t0 = time.time()

            actor = await pool.acquire()
            try:
                # ----- replay env to student's turn k -----
                try:
                    await actor.reset.remote(gamefile=s["gamefile"])
                    done_early = False
                    for a in s["student_actions_so_far"]:
                        _o, _adm, _r, done, _info = await actor.step.remote(a)
                        if done:
                            done_early = True
                            break
                except Exception as e:
                    print(
                        f"[teacher-xtok-kinf] env_replay FAIL gid={s['gamefile_id']} "
                        f"t={s['turn_idx']} worker={wid}: {type(e).__name__}: {e}",
                        flush=True,
                    )
                    await _bump_stop("env_replay_fail")
                    queue.task_done()
                    continue
                if done_early:
                    await _bump_stop("env_done_early")
                    queue.task_done()
                    continue

                # ----- run teacher until stop -----
                full_text = s["prefix_text"]
                clean_resp_texts: list[str] = []
                clean_user_turn_texts: list[str] = []
                clean_actions: list[str] = []
                clean_finish_reasons: list[str] = []
                clean_env_dones: list[bool] = []
                clean_env_rewards: list[float] = []
                clean_teacher_resp_tokens: list[int] = []
                stop_reason: str = "max_k_reached"
                # Admissible list at the state where teacher will act next.
                current_admis = _parse_admissible_from_text(s["prefix_text"])
                k_cap = int(s["per_state_k_cap"])

                for j in range(k_cap):
                    t_prompt_ids = teacher_tokenizer(
                        full_text, add_special_tokens=False,
                    ).input_ids
                    if len(t_prompt_ids) + args.max_tokens_per_turn > args.max_model_len:
                        stop_reason = "length_filter_runtime"
                        break

                    try:
                        resp_ids, finish = await teacher.generate(
                            prompt_ids=list(t_prompt_ids),
                            sampling_params=sampling_params,
                            request_id=(
                                f"{s['gamefile_id']}__r{s['rollout_idx']}__"
                                f"t{s['turn_idx']}__step{j}"
                            ),
                            stop_token_ids=[teacher_im_end_id],
                        )
                    except Exception as e:
                        print(
                            f"[teacher-xtok-kinf] gen FAIL gid={s['gamefile_id']} "
                            f"t={s['turn_idx']} step={j} worker={wid}: "
                            f"{type(e).__name__}: {e}",
                            flush=True,
                        )
                        stop_reason = "teacher_no_action"
                        break

                    if not resp_ids or resp_ids[-1] != teacher_im_end_id:
                        resp_ids = list(resp_ids) + [teacher_im_end_id]
                    else:
                        resp_ids = list(resp_ids)
                    teacher_resp_token_count = len(resp_ids)

                    resp_text = teacher_tokenizer.decode(
                        resp_ids, skip_special_tokens=False,
                    )
                    if not resp_text.endswith("<|im_end|>"):
                        resp_text = resp_text.rstrip() + "<|im_end|>"
                    resp_text_with_sep = resp_text + "\n"

                    action = _parse_action(resp_text)
                    if action is None:
                        stop_reason = "teacher_no_action"
                        break
                    if current_admis is not None and action not in current_admis:
                        stop_reason = "action_not_admissible"
                        break

                    # ---- step is clean so far; tentatively step env ----
                    is_last_step = j == k_cap - 1
                    if is_last_step:
                        # Last allowed teacher step. Don't step env after.
                        clean_resp_texts.append(resp_text_with_sep)
                        clean_actions.append(action)
                        clean_finish_reasons.append(finish or "")
                        clean_teacher_resp_tokens.append(teacher_resp_token_count)
                        full_text = full_text + resp_text_with_sep
                        stop_reason = "max_k_reached"
                        break

                    try:
                        obs_j, adm_j, _r_j, done_j, info_j = (
                            await actor.step.remote(action)
                        )
                    except Exception as e:
                        print(
                            f"[teacher-xtok-kinf] actor.step FAIL gid={s['gamefile_id']} "
                            f"t={s['turn_idx']} step={j} action={action!r}: "
                            f"{type(e).__name__}: {e}",
                            flush=True,
                        )
                        stop_reason = "env_replay_fail"
                        break

                    # Env was stepped. Decide whether to commit this step
                    # as "clean" based on env response.
                    if _NOTHING_RE.search(obs_j[:200]):
                        # "Nothing happens." => mirror _2step.py strict-drop
                        # semantics: do NOT count this teacher step as clean.
                        stop_reason = "env_rejection_obs"
                        break

                    # Commit clean step j.
                    clean_resp_texts.append(resp_text_with_sep)
                    clean_actions.append(action)
                    clean_finish_reasons.append(finish or "")
                    clean_env_dones.append(bool(done_j))
                    clean_env_rewards.append(float(info_j.get("won", 0)))
                    clean_teacher_resp_tokens.append(teacher_resp_token_count)

                    if done_j:
                        full_text = full_text + resp_text_with_sep
                        stop_reason = "env_done"
                        break

                    user_text = _format_alfworld_user_text(obs_j, adm_j)
                    user_wrap = _wrap_user_turn(user_text)
                    clean_user_turn_texts.append(user_wrap)
                    full_text = full_text + resp_text_with_sep + user_wrap
                    current_admis = list(adm_j) if adm_j is not None else None

                k_eff = len(clean_resp_texts)
                await _bump_stop(stop_reason)
            finally:
                await pool.release(actor)

            if k_eff == 0:
                # Empty trajectory -- still write a stub row so we can
                # account for it in the dataset, but it has no training
                # tokens.
                row = _make_empty_row(
                    s, stop_reason, args,
                )
                async with results_lock:
                    results.append(row)
                    n_done += 1
                queue.task_done()
                continue

            # ----- build seg_texts / seg_masks describing the trajectory
            seg_texts: list[str] = [s["prefix_text"]]
            seg_masks: list[int] = [0]
            for j in range(k_eff):
                seg_texts.append(clean_resp_texts[j])
                seg_masks.append(1)
                if j < k_eff - 1:
                    seg_texts.append(clean_user_turn_texts[j])
                    seg_masks.append(0)

            # ----- materialise tokens_input_ids + tokens_loss_mask via
            # cumulative-prefix tokenization (matching _2step.py) -----
            try:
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
                    await _bump_stop("boundary_drift")
                    queue.task_done()
                    continue

                tokens_input_ids = list(full_ids)
                tokens_loss_mask = [0] * len(tokens_input_ids)
                step_loss_ones: list[int] = [0] * k_eff
                step_idx_in_clean = 0
                for (seg_mask, seg_s, seg_e) in zip(
                    seg_masks, seg_starts, seg_ends, strict=True,
                ):
                    if seg_mask == 1:
                        for i in range(seg_s, seg_e):
                            tokens_loss_mask[i] = 1
                        step_loss_ones[step_idx_in_clean] = seg_e - seg_s
                        step_idx_in_clean += 1
                response_loss_ones = int(sum(tokens_loss_mask))
            except Exception as e:
                print(
                    f"[teacher-xtok-kinf] tokenize FAIL gid={s['gamefile_id']} "
                    f"t={s['turn_idx']} worker={wid}: {type(e).__name__}: {e}",
                    flush=True,
                )
                await _bump_stop("tokenize_fail")
                queue.task_done()
                continue

            # ----- sanity messages reconstruction -----
            try:
                prefix_messages = _trim_trailing_empty_assistant(
                    _parse_chat_messages(s["prefix_text"])
                )
                follow_messages: list[dict] = []
                for j in range(k_eff):
                    asst_content = clean_resp_texts[j]
                    if asst_content.endswith("<|im_end|>\n"):
                        asst_content = asst_content[: -len("<|im_end|>\n")]
                    elif asst_content.endswith("<|im_end|>"):
                        asst_content = asst_content[: -len("<|im_end|>")]
                    follow_messages.append(
                        {"role": "assistant", "content": asst_content.rstrip()}
                    )
                    if j < k_eff - 1:
                        ut = clean_user_turn_texts[j]
                        m = _IM_SPLIT_RE.search(ut)
                        u_content = m.group(2).rstrip() if m else ut
                        follow_messages.append(
                            {"role": "user", "content": u_content}
                        )
                messages = list(prefix_messages) + follow_messages
            except Exception:
                messages = []

            row = {
                "messages": messages,
                "tools": [],
                "enable_thinking": True,
                "gamefile_id": s["gamefile_id"],
                "task_type": s["task_type"],
                "rollout_idx": int(s["rollout_idx"]),
                "turn_idx": int(s["turn_idx"]),
                "student_won": bool(s["student_won"]),
                "won": True,
                # ---- kinf-specific bookkeeping ----
                "k_eff": int(k_eff),
                "k_cap": int(k_cap),
                "stop_reason": stop_reason,
                "seg_texts": list(seg_texts),
                "seg_masks": [int(x) for x in seg_masks],
                "step_loss_ones": [int(x) for x in step_loss_ones],
                "step_teacher_resp_tokens": [
                    int(x) for x in clean_teacher_resp_tokens
                ],
                # ---- match _2step output schema (at k=k_eff) ----
                "k_teacher_steps": int(k_eff),
                "teacher_actions": list(clean_actions),
                "finish_reasons": list(clean_finish_reasons),
                "env_dones": list(clean_env_dones),
                "env_rewards": list(clean_env_rewards),
                "prompt_length_student_initial": int(s["prefix_len_student"]),
                "response_loss_ones": int(response_loss_ones),
                "pretok_input_len": int(len(tokens_input_ids)),
                "tokens_input_ids": [int(x) for x in tokens_input_ids],
                "tokens_loss_mask": [int(x) for x in tokens_loss_mask],
                "student_model_path": args.student_model,
                "teacher_model_path": args.teacher_model,
                "ckpt_step": int(args.ckpt_step),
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
                    f"[teacher-xtok-kinf] [{cur_done}/{n_total}] "
                    f"gid={s['gamefile_id']} t={s['turn_idx']} k_eff={k_eff} "
                    f"stop={stop_reason} resp_loss_ones={response_loss_ones} "
                    f"ep={elapsed:.1f}s rate={rate:.2f}/s total={total_elapsed:.1f}s",
                    flush=True,
                )
            queue.task_done()

    workers = [asyncio.create_task(_worker(w)) for w in range(args.concurrency)]
    await asyncio.gather(*workers)

    try:
        await pool.close_all()
    except Exception as e:
        print(f"[teacher-xtok-kinf] pool.close_all warning: {e}", flush=True)

    # ---- write parquet ----
    df = pd.DataFrame(results)
    df = df.sort_values(by=["gamefile_id", "rollout_idx", "turn_idx"]).reset_index(drop=True)
    print(
        f"[teacher-xtok-kinf] writing {len(df)} rows -> {args.out_parquet}",
        flush=True,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_parquet)) or ".", exist_ok=True)
    df.to_parquet(args.out_parquet, engine="pyarrow", index=False)
    size_mb = os.path.getsize(args.out_parquet) / (1024 * 1024)
    total_loss_ones = int(df["response_loss_ones"].sum()) if len(df) else 0
    print(
        f"[teacher-xtok-kinf] wrote {args.out_parquet} ({size_mb:.1f} MB)  "
        f"rows={len(df)}  trainable_tokens(student,k_eff)={total_loss_ones}",
        flush=True,
    )
    print(f"[teacher-xtok-kinf] stop counts: {stop_counts}", flush=True)
    if len(df):
        keff_hist = df["k_eff"].value_counts().sort_index().to_dict()
        print(f"[teacher-xtok-kinf] k_eff histogram: {keff_hist}", flush=True)

    manifest = {
        "phase": "dagger_phase2_xtok_kinf",
        "k_max": int(args.k_max),
        "max_assistant_turns_cap": int(args.max_assistant_turns),
        "student_run_dir": os.path.abspath(args.student_run_dir),
        "student_model": args.student_model,
        "teacher_model": args.teacher_model,
        "alf_config_path": os.path.abspath(args.alf_config_path),
        "ckpt_step": int(args.ckpt_step),
        "out_parquet": os.path.abspath(args.out_parquet),
        "n_rows": int(len(df)),
        "n_unique_games": int(df["gamefile_id"].nunique()) if len(df) else 0,
        "trainable_tokens_total_student_at_keff": int(total_loss_ones),
        "trainable_tokens_per_row_mean_student_at_keff":
            float(df["response_loss_ones"].mean()) if len(df) else 0.0,
        "by_task_type": {
            t: int(c) for t, c in df["task_type"].value_counts().to_dict().items()
        } if len(df) else {},
        "stop_counts": stop_counts,
        "k_eff_histogram": (
            {int(k): int(v) for k, v in
             df["k_eff"].value_counts().sort_index().to_dict().items()}
            if len(df) else {}
        ),
        "sampling_params": sampling_params,
        "max_model_len": int(args.max_model_len),
        "max_tokens_per_turn": int(args.max_tokens_per_turn),
        "keep_filter": args.keep,
        "prefix_source": "student_decoded_text_re_encoded_with_teacher",
        "output_format": (
            "pretokenized_for_PretokenizedSFTDataset(+messages_sanity)_kinf"
        ),
        "args": {k: v for k, v in vars(args).items()},
        "wall_time_s": time.time() - t_start,
    }
    sidecar = args.out_parquet.replace(".parquet", ".manifest.json")
    with open(sidecar, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"[teacher-xtok-kinf] manifest -> {sidecar}", flush=True)
    return manifest


def _make_empty_row(s: dict, stop_reason: str, args) -> dict:
    """A stub row for states where k_eff == 0 (teacher failed at step 0).
    Carries no training tokens (tokens_loss_mask all zero), but preserves
    the (gid, turn_idx) identity and stop_reason for accounting."""
    prefix_text = s["prefix_text"]
    return {
        "messages": [],
        "tools": [],
        "enable_thinking": True,
        "gamefile_id": s["gamefile_id"],
        "task_type": s["task_type"],
        "rollout_idx": int(s["rollout_idx"]),
        "turn_idx": int(s["turn_idx"]),
        "student_won": bool(s["student_won"]),
        "won": True,
        "k_eff": 0,
        "k_cap": int(s["per_state_k_cap"]),
        "stop_reason": stop_reason,
        "seg_texts": [prefix_text],
        "seg_masks": [0],
        "step_loss_ones": [],
        "step_teacher_resp_tokens": [],
        "k_teacher_steps": 0,
        "teacher_actions": [],
        "finish_reasons": [],
        "env_dones": [],
        "env_rewards": [],
        "prompt_length_student_initial": int(s["prefix_len_student"]),
        "response_loss_ones": 0,
        "pretok_input_len": 0,
        "tokens_input_ids": [],
        "tokens_loss_mask": [],
        "student_model_path": args.student_model,
        "teacher_model_path": args.teacher_model,
        "ckpt_step": int(args.ckpt_step),
        "src_path": s["src_path"],
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--student_run_dir", required=True)
    p.add_argument("--student_model", required=True)
    p.add_argument("--teacher_model", required=True)
    p.add_argument("--alf_config_path", required=True)
    p.add_argument("--out_parquet", required=True)
    p.add_argument("--ckpt_step", type=int, default=570)

    p.add_argument("--k_max", type=int, default=50,
                   help="Hard upper bound on teacher steps per state. The "
                        "effective per-state cap is "
                        "min(k_max, max_assistant_turns - turn_idx).")
    p.add_argument("--max_assistant_turns", type=int, default=50,
                   help="Cap on total assistant turns per game (student "
                        "turns + teacher turns). Used to set the per-state "
                        "k cap so kinf trajectories don't exceed the same "
                        "global turn budget the student rollout used.")
    p.add_argument("--seed_base", type=int, default=12345)
    p.add_argument("--pool_size", type=int, default=0)
    p.add_argument("--num_cpus", type=int, default=16)
    p.add_argument("--keep", choices=["all", "won", "losing"], default="all")
    p.add_argument("--max_states", type=int, default=-1)

    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--max_model_len", type=int, default=24576)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--enforce_eager", action="store_true", default=False)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--concurrency", type=int, default=32)

    p.add_argument("--temperature", type=float, default=0.4)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=-1)
    p.add_argument("--max_tokens_per_turn", type=int, default=2048)
    return p.parse_args()


def main():
    args = parse_args()
    for k, v in sorted(vars(args).items()):
        print(f"[teacher-xtok-kinf] arg.{k} = {v}", flush=True)
    asyncio.run(_run(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
