"""
Rollout generation for SMT-LIB program training.

Supports three modes controlled by config:

1. Z3-only mode (SmtlibEnvironment): Binary reward from symbolic
   verification. Uses /verify_answer endpoint.

2. Combined mode (SmtlibGraderEnvironment): Z3 symbolic reward +
   LLM autoformalization quality grading. Uses /verify_combined endpoint.
   The combined reward is:
     reward = z3_weight * z3_reward + quality_weight * (quality_score / 7)

3. Incremental mode (cfg.actor.incremental_verification = true):
   For very long SMT-LIB programs (1000s-10000s of lines). Uses
   /verify_incremental endpoint which verifies command-by-command and
   gives partial credit via progress_ratio (0.0–1.0). The reward blends
   the correctness signal with the progress signal:
     reward = correctness_weight * z3_reward + progress_weight * progress_ratio
   This ensures models get reward for valid prefixes even if the full
   program has errors partway through.
"""

import logging
import os
import random
import time

import aiohttp
from omegaconf import DictConfig
from pydantic import BaseModel

from pipelinerl.async_llm import llm_async_generate, make_training_text
from pipelinerl.rollouts import BaseMetrics, RolloutResult
from pipelinerl.world import Job
from tapeagents.core import Prompt
from tapeagents.llms.trainable import TrainableLLM

from .verifier_api import (
    verify_answer_rpc,
    verify_combined_rpc,
    verify_incremental_rpc,
    verify_autoformalization,
    extract_smtlib_from_generation,
    get_openai_client,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def remove_reasoning(completion: str, reasoning_delimiters: list[str] = None) -> str:
    """Strip reasoning content before the final delimiter (e.g. </think>)."""
    if not reasoning_delimiters:
        return completion
    for delim in reasoning_delimiters:
        if delim in completion:
            completion = completion.split(delim)[-1]
            return completion.strip()
    return ""


class Metrics(BaseMetrics):
    penalty: float
    quality_score: float = 0.0
    z3_correct: bool = False
    progress_ratio: float = 0.0
    commands_total: int = 0
    commands_ok: int = 0


class RewardTable(BaseModel):
    wrong_answer_not_finished: float
    wrong_answer_finished: float
    no_answer_not_finished: float
    no_answer_finished: float
    unparsable_not_finished: float
    unparsable_finished: float
    correct_answer_not_finished: float
    correct_answer_finished: float
    buffer_tokens: int = 0


def length_penalty(max_length: int, sequence_length: int, buffer_tokens: int) -> float:
    """Compute the overlong penalty."""
    if sequence_length > (max_length - buffer_tokens) and sequence_length <= max_length:
        return ((max_length - buffer_tokens) - sequence_length) / buffer_tokens
    return 0.0


def _z3_reward_from_status(answer_status: str, finished: bool, rewards: RewardTable) -> float:
    """Map answer_status + finished to a reward value from the table."""
    match (answer_status, finished):
        case ("wrong", False):
            return rewards.wrong_answer_not_finished
        case ("wrong", True):
            return rewards.wrong_answer_finished
        case ("no_answer", False):
            return rewards.no_answer_not_finished
        case ("no_answer", True):
            return rewards.no_answer_finished
        case ("unparsable", False):
            return rewards.unparsable_not_finished
        case ("unparsable", True):
            return rewards.unparsable_finished
        case ("correct", False):
            return rewards.correct_answer_not_finished
        case ("correct", True):
            return rewards.correct_answer_finished
        case _:
            raise ValueError(f"Invalid answer_status/finished: {answer_status}/{finished}")


async def generate_smtlib_rollout(
    cfg: DictConfig,
    llm: TrainableLLM,
    problem: dict,
    session: aiohttp.ClientSession,
) -> RolloutResult:
    """Generate a rollout for SMT-LIB program generation.

    If cfg.llm_grader.name is set (non-null), uses combined Z3 + LLM
    grading via SmtlibGraderEnvironment's /verify_combined endpoint.
    The reward combines both signals:
      reward = z3_weight * z3_reward + quality_weight * (quality_score / 7)

    If cfg.llm_grader.name is null, uses Z3-only verification via
    SmtlibEnvironment's /verify_answer endpoint. Reward is purely
    from the Z3 binary result.

    Reward weights are configured via:
      cfg.actor.z3_reward_weight (default 0.5)
      cfg.actor.quality_reward_weight (default 0.5)
    """
    # ── Build prompt ────────────────────────────────────────────────
    messages = []
    if cfg.actor.system_prompt is not None:
        messages.append({"role": "system", "content": cfg.actor.system_prompt})
    messages.append(
        {"role": "user", "content": cfg.actor.task_template.format(task=problem["task"])}
    )
    prompt = Prompt(messages=messages)

    # ── Generate ────────────────────────────────────────────────────
    time_start = time.time()
    llm_call = await llm_async_generate(llm, prompt, session)
    latency = time.time() - time_start

    assert llm_call.output.content is not None

    rewards = RewardTable(**dict(cfg.rewards))
    discount_factor = cfg.actor.discount_factor
    trace = make_training_text(llm, llm_call)

    # ── Select environment job ──────────────────────────────────────
    env_jobs = [Job(**job) for job in cfg.jobs if job["kind"] == "environment"]
    env_job = random.choice(env_jobs)
    assert env_job.port is not None

    # ── Determine grading mode ──────────────────────────────────────
    llm_grader_cfg = cfg.get("llm_grader", None)
    use_llm_grading = (
        llm_grader_cfg is not None
        and getattr(llm_grader_cfg, "name", None) is not None
        and str(getattr(llm_grader_cfg, "name", "")).strip() not in ("", "null", "None")
    )

    verifier_metrics: dict[str, float | int] = {}
    verifier_table_entry: dict[str, str | int] | None = None

    if use_llm_grading:
        # ── Combined mode: Z3 + LLM grading ────────────────────────
        combined_result = await verify_combined_rpc(
            session=session,
            host=env_job.hostname,
            port=env_job.port,
            prediction=llm_call.output.content,
            gold=problem["answer"],
            problem=problem["task"],
        )

        answer_status = combined_result["answer_status"]
        z3_result = combined_result.get("z3_result")
        quality_score = combined_result.get("quality_score", 0)

        # Compute combined reward
        z3_weight = cfg.actor.get("z3_reward_weight", 0.5)
        quality_weight = cfg.actor.get("quality_reward_weight", 0.5)

        z3_reward = _z3_reward_from_status(answer_status, trace.finished, rewards)
        quality_reward = quality_score / 7.0

        reward = z3_weight * z3_reward + quality_weight * quality_reward

        # Also run LLM grading inline for detailed metrics + WandB table
        wandb_table_cfg = llm_grader_cfg.get("wandb_table", None) if llm_grader_cfg else None
        wandb_table_enabled = True
        if wandb_table_cfg is not None:
            wandb_table_enabled = bool(wandb_table_cfg.get("enabled", True))

        smtlib_code = extract_smtlib_from_generation(llm_call.output.content)
        if smtlib_code and bool(cfg.wandb.use_wandb and wandb_table_enabled):
            # Strip answer_type prefix for display
            display_answer = problem["answer"]
            if ":" in display_answer and display_answer.split(":")[0] in ("entailment", "binary", "boolean", "assignment"):
                display_answer = display_answer.split(":", 1)[1]

            try:
                grading_detail = await verify_autoformalization(
                    problem=problem["task"],
                    expected_answer=display_answer,
                    z3_result=z3_result or "N/A",
                    smtlib_program=smtlib_code,
                    full_output=llm_call.output.content,
                    prompt_name=getattr(llm_grader_cfg, "prompt_name", "smtlib_v1"),
                    model=(
                        getattr(llm_grader_cfg, "name", None)
                        if "/" in getattr(llm_grader_cfg, "name", "")
                        else os.getenv("HF_ENDPOINT_REPO")
                    ),
                    sampling_kwargs=getattr(llm_grader_cfg, "sampling_kwargs", None),
                    log_wandb_metrics=cfg.wandb.use_wandb,
                    collect_table_entry=bool(cfg.wandb.use_wandb and wandb_table_enabled),
                )
                verifier_metrics = grading_detail.metrics
                verifier_table_entry = grading_detail.table_entry
            except Exception as e:
                logger.error(f"LLM grading for WandB failed: {e}")

        # Apply discount and overlong penalty
        reward *= discount_factor ** llm_call.output_length_tokens

        overlong_penalty = 0.0
        if rewards.buffer_tokens > 0:
            overlong_penalty = length_penalty(
                llm.parameters["max_tokens"],
                llm_call.output_length_tokens,
                rewards.buffer_tokens,
            )
        reward += overlong_penalty
        trace.reward = reward

        metrics = Metrics(
            reward=reward,
            success=answer_status == "correct" and quality_score >= 5,
            no_error=answer_status != "unparsable",
            no_answer=answer_status == "no_answer",
            penalty=overlong_penalty,
            quality_score=quality_score,
            z3_correct=answer_status == "correct",
        )

    else:
        # ── Determine if incremental verification is enabled ────────
        use_incremental = bool(cfg.actor.get("incremental_verification", False))

        if use_incremental:
            # ── Incremental mode: for long SMT-LIB programs ────────
            incr_result = await verify_incremental_rpc(
                session=session,
                host=env_job.hostname,
                port=env_job.port,
                prediction=llm_call.output.content,
                gold=problem["answer"],
            )

            answer_status = incr_result["answer_status"]
            progress_ratio = incr_result.get("progress_ratio", 0.0)
            commands_total = incr_result.get("commands_total", 0)
            commands_ok = incr_result.get("commands_ok", 0)

            # Blend correctness reward with progress reward
            correctness_weight = cfg.actor.get("correctness_reward_weight", 0.5)
            progress_weight = cfg.actor.get("progress_reward_weight", 0.5)

            z3_reward = _z3_reward_from_status(answer_status, trace.finished, rewards)
            reward = correctness_weight * z3_reward + progress_weight * progress_ratio

            reward *= discount_factor ** llm_call.output_length_tokens

            overlong_penalty = 0.0
            if rewards.buffer_tokens > 0:
                overlong_penalty = length_penalty(
                    llm.parameters["max_tokens"],
                    llm_call.output_length_tokens,
                    rewards.buffer_tokens,
                )
            reward += overlong_penalty
            trace.reward = reward

            metrics = Metrics(
                reward=reward,
                success=answer_status == "correct",
                no_error=answer_status != "unparsable",
                no_answer=answer_status == "no_answer",
                penalty=overlong_penalty,
                quality_score=0.0,
                z3_correct=answer_status == "correct",
                progress_ratio=progress_ratio,
                commands_total=commands_total,
                commands_ok=commands_ok,
            )

        else:
            # ── Standard Z3-only mode ──────────────────────────────
            answer_status = await verify_answer_rpc(
                session=session,
                host=env_job.hostname,
                port=env_job.port,
                prediction=llm_call.output.content,
                gold=problem["answer"],
                strict=True,
            )

            reward = _z3_reward_from_status(answer_status, trace.finished, rewards)
            reward *= discount_factor ** llm_call.output_length_tokens

            overlong_penalty = 0.0
            if rewards.buffer_tokens > 0:
                overlong_penalty = length_penalty(
                    llm.parameters["max_tokens"],
                    llm_call.output_length_tokens,
                    rewards.buffer_tokens,
                )
            reward += overlong_penalty
            trace.reward = reward

            metrics = Metrics(
                reward=reward,
                success=answer_status == "correct",
                no_error=answer_status != "unparsable",
                no_answer=answer_status == "no_answer",
                penalty=overlong_penalty,
                quality_score=0.0,
                z3_correct=answer_status == "correct",
            )

    # ── Return ──────────────────────────────────────────────────────
    return RolloutResult(
        training_texts=[trace],
        metrics=metrics,
        latency=latency,
        dataset_name=problem.get("dataset"),
        verifier_metrics=verifier_metrics,
        verifier_table_entry=verifier_table_entry,
    )
