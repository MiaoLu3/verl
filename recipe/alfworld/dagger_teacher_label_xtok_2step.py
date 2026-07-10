"""DAgger Phase 2 (cross-tokenizer, k-step teacher rollout).

Sibling of ``dagger_teacher_label_xtok.py``. Same cross-family bridging
(student/teacher tokenizers can differ; we re-tokenize with the student
tokenizer for the SFT-pipeline-compatible output), but for each
student-visited state we let the teacher continue for ``--k_teacher_steps``
turns instead of just one. Each teacher action is interleaved with a real
ALFWorld env step so the next teacher turn conditions on the correct
downstream observation.

Why ``k > 1``
-------------
Single-step DAgger only learns "given any student-induced state, what
would teacher do next?" -- the student never sees teacher's *sequential*
behaviour from any state. With ``k>1`` we add (i) coverage of mildly-
teacher-induced states (turn ``k+1``'s prefix is mostly student's tape +
one teacher action), where the teacher is more in-distribution and emits
better actions, and (ii) sequential coherence training: the student
learns the teacher's preferred 2-action openers from each visited state.

We emit **one row per (gid, turn_k)** with the response covering all ``k``
teacher actions, separated by the env's user-turn responses. The loss
mask is 1 on every teacher turn (so the SFT trainer learns each teacher
action) and 0 on the prefix and on every interleaved env-observation
user turn. This means Phase-3 token-budget matching subsamples atomically
at the (gid, turn_k) granularity -- both teacher actions get included or
excluded together.

Drop policy (matches user spec, see slack discussion)
-----------------------------------------------------
A row is **dropped** unless the teacher cleanly produces all ``k`` actions
*and* the env doesn't terminate before the last teacher step. Specifically:

    * if any teacher response j (1..k) lacks ``<action>...</action>``
      (e.g. ``finish_reason='length'`` or malformed): drop row
    * if env step returns ``done=True`` after teacher action j < k: drop row
    * length-filter against ``--max_model_len``: prefix + cumulative
      response budget must fit; otherwise drop row

This is intentionally strict: we only train on clean k-step expert
demonstrations.

Output schema (PretokenizedSFTDataset-compatible)
-------------------------------------------------
    tokens_input_ids  : student-tokenizer ids of
                        prefix ++ resp_1 ++ user_turn_1 ++ resp_2 ++ ...
    tokens_loss_mask  : 0 for prefix and for every interleaved env user
                        turn; 1 for every teacher response (incl. its
                        trailing <|im_end|>)
    messages          : sanity reconstruction of the full conversation
                        (alternating user / assistant turns); not used
                        by PretokenizedSFTDataset, kept for debugging
    response_loss_ones: sum(tokens_loss_mask)
    k_teacher_steps   : actually-emitted teacher steps in this row (==k
                        under the strict drop policy; left as a column
                        for forward compatibility)
    finish_reasons    : list[str] -- teacher finish reasons per step
    teacher_actions   : list[str] -- the parsed <action> strings, in order
    env_dones, env_rewards : list[bool|float] -- env response per step
    student_won, gamefile_id, task_type, rollout_idx, turn_idx, ...

Usage
-----
    python -m recipe.alfworld.dagger_teacher_label_xtok_2step \\
        --student_run_dir /path/to/student_rollouts/dagger_qwen2.5_0.5b_... \\
        --student_model   /path/to/checkpoints/merged_hf/qwen2.5_0.5b_sft_... \\
        --teacher_model   /path/to/checkpoints/merged_hf/qwen3_8b_rl_step570 \\
        --alf_config_path recipe/alfworld/config_tw.yaml \\
        --out_parquet     /path/to/sft_data/dagger/<exp>_p2_2step.parquet \\
        --k_teacher_steps 2 --tp 4 --concurrency 32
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
    """Extract admissible-actions list from a user-turn text. Returns None
    if not found. Used by the drop-policy checks: teacher actions must lie
    in the current admissible list, otherwise the row is dropped."""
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
    """Mirror dagger_teacher_label_xtok.py: drop the open-ended trailing
    ``role=assistant, content=""`` entry that arises from parsing a prefix
    that ends at ``<|im_start|>assistant\\n`` with no closing <|im_end|>.
    """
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
    """Return the student's action string for each assistant turn, in order.
    Used to replay the env up to the student's k-th decision point.
    """
    actions: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        a = _parse_action(m.get("content", "") or "")
        actions.append(a or "")  # keep position even if missing
    return actions


# ----------------------------------------------------------------------
# vLLM teacher engine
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
            f"[teacher-xtok-2step] loading vllm AsyncLLM model={model_path} "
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
            f"[teacher-xtok-2step] vllm AsyncLLM loaded in {time.time() - t0:.1f}s",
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
# State collection
# ----------------------------------------------------------------------
def collect_states(
    student_run_dir: str,
    keep: str,
    student_tokenizer,
) -> list[dict]:
    """Return one (state) dict per (trajectory, assistant_turn_k).

    Each state carries:
      * prefix_text             : decoded with student tokenizer
      * student_actions_so_far  : list of strings, length = turn_idx
                                  (used to replay env up to turn k)
      * gamefile                : full gamefile path (for env.reset(gamefile=...))
      * gamefile_id, task_type, rollout_idx, turn_idx, student_won
      * src_path
    """
    pattern = os.path.join(student_run_dir, "by_task_type", "*", "*.jsonl")
    files = sorted(glob(pattern))
    if not files:
        sys.exit(f"[teacher-xtok-2step] no JSONL files matched {pattern}")
    print(
        f"[teacher-xtok-2step] found {len(files)} student trajectory jsonls",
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
                f"[teacher-xtok-2step] skip {path}: {type(e).__name__}: {e}",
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
            # corrupt record: fewer parsable assistant actions than
            # token-mask turn starts. Skip whole trajectory.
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
        f"[teacher-xtok-2step] collected {len(states)} (gid, turn) states "
        f"(skipped_filter={n_skipped_filter}, skipped_bad={n_skipped_bad}, "
        f"filter={keep})",
        flush=True,
    )
    return states


# ----------------------------------------------------------------------
# ALFWorld user-turn rendering: matches alfworld_agent_loop's
# ``_render_alfworld_template`` (history_length=0 path -> NO_HIS_V2).
# ----------------------------------------------------------------------
def _format_alfworld_user_text(obs: str, admissible: list[str]) -> str:
    from .prompts import ALFWORLD_TEMPLATE_NO_HIS_V2
    reformatted = "\n ".join(f"'{s}'" for s in admissible if s != "help")
    return ALFWORLD_TEMPLATE_NO_HIS_V2.format(
        current_observation=obs,
        admissible_actions=reformatted,
    )


def _wrap_user_turn(text: str) -> str:
    """Wrap a raw user-turn text in ChatML user-turn + opening assistant
    boundary -- matches what the rollout tape contains between two
    assistant turns.
    """
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


# ----------------------------------------------------------------------
# Main async driver
# ----------------------------------------------------------------------
async def _run(args):
    import ray
    from transformers import AutoTokenizer

    # Pre-init Ray (mirrors eval_standalone): AlfWorldEnvPool would
    # otherwise fall back to defaults. We need it because each AlfWorld
    # actor runs in its own subprocess to isolate TextWorld parser
    # globals -- without that isolation, sharing a single AlfWorldSingleEnv
    # across asyncio workers explodes with "NoneType is not iterable" /
    # "pop from empty list" inside textworld's batch_env code.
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
        sys.exit("[teacher-xtok-2step] could not resolve <|im_end|> id from teacher tokenizer")
    print(
        f"[teacher-xtok-2step] student_tok={args.student_model} "
        f"teacher_tok={args.teacher_model} teacher_im_end_id={teacher_im_end_id} "
        f"k_teacher_steps={args.k_teacher_steps}",
        flush=True,
    )

    states = collect_states(args.student_run_dir, args.keep, student_tokenizer)
    if args.max_states > 0:
        states = states[: args.max_states]
        print(
            f"[teacher-xtok-2step] truncated to first {len(states)} states (--max_states)",
            flush=True,
        )

    # Pre-tokenize each prefix under the teacher tokenizer for length filter
    # and to feed the first teacher generation. We also keep a "rolling"
    # length budget: we need room for k * max_tokens_per_turn responses
    # plus the interleaved env user turns (estimated as ~512 tokens each).
    EST_USER_TURN_TOK = 512
    BUDGET = args.k_teacher_steps * args.max_tokens_per_turn + max(
        0, args.k_teacher_steps - 1
    ) * EST_USER_TURN_TOK
    prepared: list[dict] = []
    n_too_long = 0
    for s in states:
        teacher_prompt_ids = teacher_tokenizer(
            s["prefix_text"], add_special_tokens=False,
        ).input_ids
        if len(teacher_prompt_ids) + BUDGET > args.max_model_len:
            n_too_long += 1
            continue
        s["teacher_prompt_ids_step1"] = list(teacher_prompt_ids)
        prepared.append(s)
    print(
        f"[teacher-xtok-2step] kept {len(prepared)} states "
        f"(dropped {n_too_long} too-long for max_model_len={args.max_model_len} "
        f"with k-step budget={BUDGET})",
        flush=True,
    )
    if not prepared:
        sys.exit("[teacher-xtok-2step] no states to label after length filter")

    teacher = TeacherEngine(
        model_path=args.teacher_model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=bool(args.enforce_eager),
        dtype=args.dtype,
    )

    # Spin up the Ray-actor env pool (one TextWorld env per actor process,
    # so workers can share without parser-global pollution).
    from .alfworld_env_pool import AlfWorldEnvPool
    pool_size = int(args.pool_size or args.concurrency)
    print(
        f"[teacher-xtok-2step] starting AlfWorldEnvPool size={pool_size} "
        f"(this scans gamefiles per actor, ~10-20s per actor in parallel)",
        flush=True,
    )
    pool = AlfWorldEnvPool(
        alf_config_path=args.alf_config_path,
        pool_size=pool_size,
        seed_base=int(args.seed_base),
        is_train=True,
        history_length=0,
    )
    print("[teacher-xtok-2step] env pool ready", flush=True)

    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens_per_turn,
        "repetition_penalty": 1.0,
    }
    print(f"[teacher-xtok-2step] sampling_params={sampling_params}", flush=True)

    queue: asyncio.Queue = asyncio.Queue()
    for s in prepared:
        queue.put_nowait(s)
    for _ in range(args.concurrency):
        queue.put_nowait(None)

    results: list[dict] = []
    results_lock = asyncio.Lock()
    drop_counts: dict[str, int] = {
        "teacher_no_action": 0,
        "env_done_early": 0,
        "tokenize_fail": 0,
        "env_replay_fail": 0,
        "boundary_drift": 0,
        "length_filter_runtime": 0,
        "action_not_admissible": 0,
        "env_rejection_obs": 0,
    }
    drop_lock = asyncio.Lock()
    t_start = time.time()
    n_done = 0
    n_total = len(prepared)

    async def _bump_drop(reason: str):
        async with drop_lock:
            drop_counts[reason] = drop_counts.get(reason, 0) + 1

    async def _worker(wid: int):
        nonlocal n_done
        while True:
            s = await queue.get()
            if s is None:
                queue.task_done()
                return
            t0 = time.time()
            row = None  # set on success; outer block writes results

            # Acquire a Ray actor for this state's env interaction. Each
            # actor is its own subprocess so TextWorld parser globals
            # stay isolated. Hold across teacher steps so env state
            # persists between actor.step() calls.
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
                        f"[teacher-xtok-2step] env_replay FAIL gid={s['gamefile_id']} "
                        f"t={s['turn_idx']} worker={wid}: {type(e).__name__}: {e}",
                        flush=True,
                    )
                    await _bump_drop("env_replay_fail")
                    queue.task_done()
                    continue
                if done_early:
                    await _bump_drop("env_done_early")
                    queue.task_done()
                    continue

                # ----- run teacher for k steps, stepping env between -----
                full_text = s["prefix_text"]
                teacher_resp_texts: list[str] = []
                user_turn_texts: list[str] = []  # k-1 of these
                teacher_actions: list[str] = []
                finish_reasons: list[str] = []
                env_dones: list[bool] = []
                env_rewards: list[float] = []
                ok = True
                # Admissible list at the state where teacher will act next.
                # For j=0 this is parsed from the prefix's last user turn
                # (env-replay just brought us to that state). For j>0 it's
                # whatever env.step returned after the previous teacher
                # action. Used to drop rows where teacher emits an action
                # outside the admissible set.
                current_admis = _parse_admissible_from_text(s["prefix_text"])

                for j in range(args.k_teacher_steps):
                    t_prompt_ids = teacher_tokenizer(
                        full_text, add_special_tokens=False,
                    ).input_ids
                    if len(t_prompt_ids) + args.max_tokens_per_turn > args.max_model_len:
                        await _bump_drop("length_filter_runtime")
                        ok = False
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
                            f"[teacher-xtok-2step] gen FAIL gid={s['gamefile_id']} "
                            f"t={s['turn_idx']} step={j} worker={wid}: "
                            f"{type(e).__name__}: {e}",
                            flush=True,
                        )
                        ok = False
                        break

                    if not resp_ids or resp_ids[-1] != teacher_im_end_id:
                        resp_ids = list(resp_ids) + [teacher_im_end_id]
                    else:
                        resp_ids = list(resp_ids)

                    resp_text = teacher_tokenizer.decode(
                        resp_ids, skip_special_tokens=False,
                    )
                    if not resp_text.endswith("<|im_end|>"):
                        resp_text = resp_text.rstrip() + "<|im_end|>"
                    resp_text_with_sep = resp_text + "\n"

                    teacher_resp_texts.append(resp_text_with_sep)
                    finish_reasons.append(finish or "")

                    action = _parse_action(resp_text)
                    if action is None:
                        await _bump_drop("teacher_no_action")
                        ok = False
                        break
                    if current_admis is not None and action not in current_admis:
                        await _bump_drop("action_not_admissible")
                        ok = False
                        break
                    teacher_actions.append(action)

                    if j == args.k_teacher_steps - 1:
                        full_text = full_text + resp_text_with_sep
                        break

                    # Step env with this teacher action via the Ray actor.
                    try:
                        obs_j, adm_j, _r_j, done_j, info_j = (
                            await actor.step.remote(action)
                        )
                    except Exception as e:
                        print(
                            f"[teacher-xtok-2step] actor.step FAIL gid={s['gamefile_id']} "
                            f"t={s['turn_idx']} step={j} action={action!r}: "
                            f"{type(e).__name__}: {e}",
                            flush=True,
                        )
                        ok = False
                        break
                    env_dones.append(bool(done_j))
                    env_rewards.append(float(info_j.get("won", 0)))
                    if done_j:
                        await _bump_drop("env_done_early")
                        ok = False
                        break
                    if _NOTHING_RE.search(obs_j[:200]):
                        # env rejected the teacher action ("Nothing happens.")
                        # — the next teacher turn would condition on a
                        # rejection observation, teaching the student to
                        # recover from teacher's own hallucination. Drop.
                        await _bump_drop("env_rejection_obs")
                        ok = False
                        break

                    user_text = _format_alfworld_user_text(obs_j, adm_j)
                    user_wrap = _wrap_user_turn(user_text)
                    user_turn_texts.append(user_wrap)
                    full_text = full_text + resp_text_with_sep + user_wrap
                    # update admis for next iteration
                    current_admis = list(adm_j) if adm_j is not None else None

                if not ok:
                    queue.task_done()
                    continue
            finally:
                # Always release the actor before yielding back to the
                # task loop, even if we hit `continue` above.
                await pool.release(actor)

            # ----------------------------------------------------------
            # Build student-tokenized output: tokens_input_ids + segmented
            # tokens_loss_mask. Walk segment by segment, appending to
            # full_text and using student tokenizer length deltas to bound
            # each segment in the FULL tokenization.
            # ----------------------------------------------------------
            try:
                # Segment plan:
                #   seg[0] = prefix_text                 mask=0
                #   seg[1] = teacher_resp_texts[0]       mask=1
                #   seg[2] = user_turn_texts[0]          mask=0
                #   seg[3] = teacher_resp_texts[1]       mask=1
                #   ...
                segments: list[tuple[str, int]] = [(s["prefix_text"], 0)]
                for j in range(args.k_teacher_steps):
                    segments.append((teacher_resp_texts[j], 1))
                    if j < args.k_teacher_steps - 1:
                        segments.append((user_turn_texts[j], 0))

                # Tokenize each cumulative prefix, take deltas as segment lens.
                cumulative_text = ""
                cumulative_lens: list[int] = []
                for seg_text, _ in segments:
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
                # Sanity: cumulative_lens[-1] should equal len(full_ids).
                if cumulative_lens[-1] != len(full_ids):
                    await _bump_drop("boundary_drift")
                    queue.task_done()
                    continue

                tokens_input_ids = list(full_ids)
                tokens_loss_mask = [0] * len(tokens_input_ids)
                for (seg_text, seg_mask), seg_s, seg_e in zip(
                    segments, seg_starts, seg_ends, strict=True,
                ):
                    if seg_mask == 1:
                        for i in range(seg_s, seg_e):
                            tokens_loss_mask[i] = 1
                response_loss_ones = int(sum(tokens_loss_mask))
            except Exception as e:
                print(
                    f"[teacher-xtok-2step] tokenize FAIL gid={s['gamefile_id']} "
                    f"t={s['turn_idx']} worker={wid}: {type(e).__name__}: {e}",
                    flush=True,
                )
                await _bump_drop("tokenize_fail")
                queue.task_done()
                continue

            # Sanity messages reconstruction.
            try:
                prefix_messages = _trim_trailing_empty_assistant(
                    _parse_chat_messages(s["prefix_text"])
                )
                follow_messages: list[dict] = []
                for j in range(args.k_teacher_steps):
                    # teacher response j -> assistant
                    asst_content = teacher_resp_texts[j]
                    # strip trailing <|im_end|>\n for content
                    if asst_content.endswith("<|im_end|>\n"):
                        asst_content = asst_content[: -len("<|im_end|>\n")]
                    elif asst_content.endswith("<|im_end|>"):
                        asst_content = asst_content[: -len("<|im_end|>")]
                    follow_messages.append(
                        {"role": "assistant", "content": asst_content.rstrip()}
                    )
                    if j < args.k_teacher_steps - 1:
                        # parse the user-turn text out of the wrapped string
                        ut = user_turn_texts[j]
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
                "k_teacher_steps": int(args.k_teacher_steps),
                "teacher_actions": list(teacher_actions),
                "finish_reasons": list(finish_reasons),
                "env_dones": list(env_dones),
                "env_rewards": list(env_rewards),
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
                    f"[teacher-xtok-2step] [{cur_done}/{n_total}] "
                    f"gid={s['gamefile_id']} t={s['turn_idx']} k={args.k_teacher_steps} "
                    f"resp_loss_ones={response_loss_ones} "
                    f"ep={elapsed:.1f}s rate={rate:.2f}/s total={total_elapsed:.1f}s",
                    flush=True,
                )
            queue.task_done()

    workers = [asyncio.create_task(_worker(w)) for w in range(args.concurrency)]
    await asyncio.gather(*workers)

    # Tear down the env pool (best effort; ray.shutdown is left for the
    # process to handle).
    try:
        await pool.close_all()
    except Exception as e:
        print(f"[teacher-xtok-2step] pool.close_all warning: {e}", flush=True)

    # ---- write parquet ----
    df = pd.DataFrame(results)
    df = df.sort_values(by=["gamefile_id", "rollout_idx", "turn_idx"]).reset_index(drop=True)
    print(
        f"[teacher-xtok-2step] writing {len(df)} rows -> {args.out_parquet}",
        flush=True,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_parquet)) or ".", exist_ok=True)
    df.to_parquet(args.out_parquet, engine="pyarrow", index=False)
    size_mb = os.path.getsize(args.out_parquet) / (1024 * 1024)
    total_loss_ones = int(df["response_loss_ones"].sum()) if len(df) else 0
    print(
        f"[teacher-xtok-2step] wrote {args.out_parquet} ({size_mb:.1f} MB)  "
        f"rows={len(df)}  trainable_tokens(student)={total_loss_ones}",
        flush=True,
    )
    print(f"[teacher-xtok-2step] drop counts: {drop_counts}", flush=True)

    manifest = {
        "phase": "dagger_phase2_xtok_kstep",
        "k_teacher_steps": int(args.k_teacher_steps),
        "student_run_dir": os.path.abspath(args.student_run_dir),
        "student_model": args.student_model,
        "teacher_model": args.teacher_model,
        "alf_config_path": os.path.abspath(args.alf_config_path),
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
        "drop_counts": drop_counts,
        "sampling_params": sampling_params,
        "max_model_len": int(args.max_model_len),
        "max_tokens_per_turn": int(args.max_tokens_per_turn),
        "keep_filter": args.keep,
        "prefix_source": "student_decoded_text_re_encoded_with_teacher",
        "output_format": (
            "pretokenized_for_PretokenizedSFTDataset(+messages_sanity)_kstep"
        ),
        "args": {k: v for k, v in vars(args).items()},
        "wall_time_s": time.time() - t_start,
    }
    sidecar = args.out_parquet.replace(".parquet", ".manifest.json")
    with open(sidecar, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"[teacher-xtok-2step] manifest -> {sidecar}", flush=True)
    return manifest


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--student_run_dir", required=True)
    p.add_argument("--student_model", required=True)
    p.add_argument("--teacher_model", required=True)
    p.add_argument("--alf_config_path", required=True,
                   help="ALFWorld config yaml (used by AlfWorldSingleEnv to "
                        "replay env between teacher steps).")
    p.add_argument("--out_parquet", required=True)
    p.add_argument("--ckpt_step", type=int, default=570)

    p.add_argument("--k_teacher_steps", type=int, default=2,
                   help="How many consecutive teacher actions to label per "
                        "(gid, turn_k) state. Each row contains all k actions "
                        "with the corresponding env observations interleaved.")
    p.add_argument("--seed_base", type=int, default=12345,
                   help="Base seed for AlfWorldEnvPool (each actor in the pool "
                        "uses seed_base + i).")
    p.add_argument("--pool_size", type=int, default=0,
                   help="Number of AlfWorldActor processes in the env pool. "
                        "If 0, defaults to --concurrency (one actor per worker, "
                        "so workers never block waiting for an env).")
    p.add_argument("--num_cpus", type=int, default=16,
                   help="num_cpus passed to ray.init at startup.")
    p.add_argument("--keep", choices=["all", "won", "losing"], default="all")
    p.add_argument("--max_states", type=int, default=-1)

    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--enforce_eager", action="store_true", default=False)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--concurrency", type=int, default=32)

    p.add_argument("--temperature", type=float, default=0.4)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=-1)
    p.add_argument("--max_tokens_per_turn", type=int, default=4096)
    return p.parse_args()


def main():
    args = parse_args()
    for k, v in sorted(vars(args).items()):
        print(f"[teacher-xtok-2step] arg.{k} = {v}", flush=True)
    asyncio.run(_run(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
