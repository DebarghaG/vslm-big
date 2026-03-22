"""
SMT-LIB verification environment for PipelineRL.

Provides two environment classes:

1. SmtlibEnvironment  — Z3-only verification (binary correct/wrong).
   Same API contract as MathEnvironment.

2. SmtlibGraderEnvironment — Combined Z3 verification + LLM-based
   autoformalization quality grading (0–7 score).
   Same API contract as MathProofEnvironment but returns both
   answer_status and autoformalization quality score.
"""

import asyncio
import logging
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

import aiohttp
import openai
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# SMT-LIB extraction
# ─────────────────────────────────────────────────────────────────────

def extract_smtlib_from_generation(generation: str) -> Optional[str]:
    """Extract SMT-LIB code from model generation text."""
    if not generation:
        return None

    # Try fenced code blocks: ```smtlib, ```smt2, ```smt-lib, ```smt, ```lisp
    match = re.search(
        r"```(?:smtlib|smt2|smt-lib|smt|lisp)\s*\n(.*?)```",
        generation,
        re.DOTALL,
    )
    if match:
        return match.group(1).strip()

    # Fallback: generic code block containing SMT-LIB keywords
    match = re.search(r"```\s*\n(.*?)```", generation, re.DOTALL)
    if match:
        code = match.group(1).strip()
        if any(kw in code for kw in ["(set-logic", "(declare-", "(assert", "(check-sat"]):
            return code

    # Unfenced (set-logic ...) ... (check-sat)
    match = re.search(
        r"(\(set-logic\s+\S+\).*?\(check-sat\))",
        generation,
        re.DOTALL,
    )
    if match:
        return match.group(1).strip()

    # Line-by-line paren scanning: collect consecutive lines starting with '(' or ';'
    # (from VLSM's extract_smt_code fallback)
    lines = generation.split("\n")
    smt_lines: list[str] = []
    in_smt = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("("):
            in_smt = True
        if in_smt:
            smt_lines.append(line)
            # Stop at non-SMT content after we've started collecting
            if stripped and not stripped.startswith("(") and not stripped.startswith(";"):
                if not any(smt_lines[-1].strip().endswith(c) for c in ["(", " "]):
                    break
    if smt_lines:
        return "\n".join(smt_lines).strip()

    return None


# ─────────────────────────────────────────────────────────────────────
# Z3 verification (runs in subprocess via ProcessPoolExecutor)
# ─────────────────────────────────────────────────────────────────────

def _normalize_answer(answer: str) -> str:
    """Normalize an answer string for comparison."""
    s = answer.strip().lower()
    if s in ("yes", "true", "1", "entailed", "valid"):
        return "true"
    if s in ("no", "false", "0", "not entailed", "invalid"):
        return "false"
    if s in ("unknown", "uncertain", "neither", "undetermined"):
        return "unknown"
    return s


def verify_smtlib_z3(
    smtlib_code: str,
    expected_answer: str,
    answer_type: str = "entailment",
    timeout_ms: int = 30000,
) -> Dict[str, Any]:
    """Run SMT-LIB through Z3 and check correctness.

    Must be called in a separate process (Z3 is not async-safe).
    """
    try:
        import z3
    except ImportError:
        raise ImportError(
            "Z3 theorem prover not found. Install with: pip install z3-solver\n"
            "WARNING: 'pip install z3' installs an unrelated AWS package."
        )

    if not smtlib_code or not smtlib_code.strip():
        return {"status": "no_program", "z3_result": None, "correct": False, "error": "Empty program"}

    try:
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        solver.from_string(smtlib_code)
    except Exception as exc:
        return {"status": "parse_error", "z3_result": None, "correct": False, "error": str(exc)}

    try:
        result = solver.check()
    except Exception as exc:
        return {"status": "solver_error", "z3_result": None, "correct": False, "error": str(exc)}

    z3_result_str = str(result)  # "sat", "unsat", "unknown"
    expected_norm = _normalize_answer(expected_answer)

    if answer_type in ("entailment", "binary"):
        predicted = "true" if z3_result_str == "unsat" else ("false" if z3_result_str == "sat" else "unknown")
        correct = predicted == expected_norm
    elif answer_type == "boolean":
        predicted = "true" if z3_result_str == "unsat" else ("false" if z3_result_str == "sat" else "unknown")
        correct = predicted == expected_norm
    elif answer_type == "assignment":
        if z3_result_str == "sat":
            try:
                model = solver.model()
                predicted = str(model)
                correct = _compare_assignment(predicted, expected_answer)
            except Exception:
                predicted = None
                correct = False
        else:
            predicted = None
            correct = False
    else:
        predicted = z3_result_str
        correct = False

    return {"status": "success", "z3_result": z3_result_str, "correct": correct, "error": None}


def _compare_assignment(model_str: Optional[str], expected_json: str) -> bool:
    """Heuristic comparison of Z3 model output against expected assignment."""
    if model_str is None:
        return False
    import json as json_mod
    try:
        expected = json_mod.loads(expected_json)
        if isinstance(expected, dict):
            for key, val in expected.items():
                pattern = rf"{re.escape(str(key))}\s*=\s*{re.escape(str(val))}"
                if not re.search(pattern, model_str):
                    return False
            return True
    except (json_mod.JSONDecodeError, TypeError):
        pass
    return False


# ─────────────────────────────────────────────────────────────────────
# Incremental Z3 verification (for long SMT-LIB programs)
# ─────────────────────────────────────────────────────────────────────

def _split_smtlib_commands(smtlib_code: str) -> list[str]:
    """Split SMT-LIB code into individual top-level commands.

    Handles nested parentheses correctly so that commands like
    (assert (forall ((x Int)) (> x 0))) are kept as one unit.
    """
    commands: list[str] = []
    current: list[str] = []
    depth = 0

    for line in smtlib_code.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            # Preserve comments inside a command, skip standalone ones
            if depth > 0:
                current.append(line)
            continue

        current.append(line)
        depth += stripped.count("(") - stripped.count(")")

        if depth <= 0:
            cmd = "\n".join(current).strip()
            if cmd:
                commands.append(cmd)
            current = []
            depth = 0

    # Leftover (unclosed parens)
    if current:
        cmd = "\n".join(current).strip()
        if cmd:
            commands.append(cmd)

    return commands


def verify_smtlib_incremental(
    smtlib_code: str,
    expected_answer: str,
    answer_type: str = "entailment",
    timeout_ms: int = 120000,
) -> Dict[str, Any]:
    """Incrementally verify a long SMT-LIB program command-by-command.

    Instead of feeding the entire program to Z3 at once (where a single
    syntax error yields zero reward), this function:
      1. Splits the program into individual SMT-LIB commands.
      2. Feeds them to Z3 one by one, tracking how many succeed.
      3. Returns a progress_ratio (0.0–1.0) indicating the fraction of
         commands that parsed and executed successfully.
      4. If all commands succeed and check-sat is reached, also evaluates
         correctness against expected_answer.

    This gives a smooth reward signal for very long programs: even if the
    model makes an error partway through, it gets credit for the valid
    prefix.

    Returns dict with:
      - status: "success", "partial", "parse_error", "no_program"
      - z3_result: "sat"/"unsat"/"unknown"/None
      - correct: bool
      - progress_ratio: float 0.0–1.0
      - commands_total: int
      - commands_ok: int
      - first_error_command: int or None
      - first_error_message: str or None
      - error: str or None
    """
    try:
        import z3
    except ImportError:
        raise ImportError(
            "Z3 theorem prover not found. Install with: pip install z3-solver\n"
            "WARNING: 'pip install z3' installs an unrelated AWS package."
        )

    if not smtlib_code or not smtlib_code.strip():
        return {
            "status": "no_program", "z3_result": None, "correct": False,
            "progress_ratio": 0.0, "commands_total": 0, "commands_ok": 0,
            "first_error_command": None, "first_error_message": None,
            "error": "Empty program",
        }

    commands = _split_smtlib_commands(smtlib_code)
    if not commands:
        return {
            "status": "no_program", "z3_result": None, "correct": False,
            "progress_ratio": 0.0, "commands_total": 0, "commands_ok": 0,
            "first_error_command": None, "first_error_message": None,
            "error": "No commands found",
        }

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)

    commands_ok = 0
    first_error_command = None
    first_error_message = None
    z3_result_str = None
    check_sat_reached = False

    for i, cmd in enumerate(commands):
        cmd_stripped = cmd.strip()

        # Handle check-sat specially
        if cmd_stripped == "(check-sat)":
            try:
                result = solver.check()
                z3_result_str = str(result)
                check_sat_reached = True
                commands_ok += 1
            except Exception as exc:
                first_error_command = i
                first_error_message = f"check-sat failed: {exc}"
                break
            continue

        # Handle get-model (skip, doesn't affect solver state)
        if cmd_stripped == "(get-model)":
            commands_ok += 1
            continue

        # Handle set-logic
        if cmd_stripped.startswith("(set-logic"):
            # Z3's from_string handles set-logic, but we add it individually
            try:
                solver.from_string(cmd_stripped)
                commands_ok += 1
            except Exception as exc:
                first_error_command = i
                first_error_message = f"set-logic failed: {exc}"
                break
            continue

        # All other commands (declare-sort, declare-fun, declare-const, assert, etc.)
        try:
            solver.from_string(cmd_stripped)
            commands_ok += 1
        except Exception as exc:
            first_error_command = i
            first_error_message = str(exc)
            break

    total = len(commands)
    progress_ratio = commands_ok / total if total > 0 else 0.0

    # Determine correctness
    correct = False
    if check_sat_reached and z3_result_str:
        expected_norm = _normalize_answer(expected_answer)
        if answer_type in ("entailment", "binary", "boolean"):
            predicted = "true" if z3_result_str == "unsat" else ("false" if z3_result_str == "sat" else "unknown")
            correct = predicted == expected_norm
        elif answer_type == "assignment":
            if z3_result_str == "sat":
                try:
                    model = solver.model()
                    correct = _compare_assignment(str(model), expected_answer)
                except Exception:
                    correct = False

    if first_error_command is not None:
        status = "partial"
    elif check_sat_reached:
        status = "success"
    else:
        # All commands parsed but no check-sat found
        status = "partial"

    return {
        "status": status,
        "z3_result": z3_result_str,
        "correct": correct,
        "progress_ratio": progress_ratio,
        "commands_total": total,
        "commands_ok": commands_ok,
        "first_error_command": first_error_command,
        "first_error_message": first_error_message,
        "error": first_error_message,
    }


# ─────────────────────────────────────────────────────────────────────
# Standalone verify_answer (Z3 only, same signature as math/verifier_api.py)
# ─────────────────────────────────────────────────────────────────────

def verify_answer(prediction: str, gold: str, strict: bool = True, max_prediction_length: int = 1000) -> str:
    """Verify a prediction against gold by extracting SMT-LIB and running Z3.

    Returns one of: "correct", "wrong", "no_answer", "unparsable"
    """
    smtlib_code = extract_smtlib_from_generation(prediction)

    if smtlib_code is None:
        return "no_answer"

    answer_type = "entailment"
    expected = gold
    if ":" in gold and gold.split(":")[0] in ("entailment", "binary", "boolean", "assignment"):
        answer_type, expected = gold.split(":", 1)

    result = verify_smtlib_z3(smtlib_code, expected, answer_type, timeout_ms=30000)

    if result["status"] == "parse_error":
        return "unparsable"
    elif result["status"] == "no_program":
        return "no_answer"
    elif result["status"] == "solver_error":
        return "unparsable"
    elif result["correct"]:
        return "correct"
    elif result["z3_result"] == "unknown":
        return "unparsable"
    else:
        return "wrong"


# ─────────────────────────────────────────────────────────────────────
# LLM-based autoformalization quality grading
# ─────────────────────────────────────────────────────────────────────

def _timestamp() -> str:
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S,") + f"{now.microsecond // 1000:03d}"


def _infer_repo_root() -> Path:
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / "prompts").is_dir():
            return parent
    return module_path.parent


_REPO_ROOT = _infer_repo_root()
_EVALUATOR_PROMPT_DIR = (_REPO_ROOT / "prompts" / "evaluator_prompts").resolve()


def load_evaluator_prompt(prompt_name: str) -> str:
    """Load an evaluator prompt file from prompts/evaluator_prompts."""
    if prompt_name is None:
        raise ValueError("prompt_name must name a Markdown file in prompts/evaluator_prompts")

    prompt_str = str(prompt_name).strip()
    if not prompt_str:
        raise ValueError("prompt_name cannot be empty")

    filename = Path(prompt_str).name
    if not filename.endswith(".md"):
        filename = f"{filename}.md"

    prompt_path = (_EVALUATOR_PROMPT_DIR / filename).resolve()
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Evaluator prompt '{filename}' not found in {_EVALUATOR_PROMPT_DIR}")
    return prompt_path.read_text(encoding="utf-8")


@dataclass
class AutoformalizationResult:
    """Result of combined Z3 + LLM autoformalization grading."""
    answer_status: str          # "correct", "wrong", "no_answer", "unparsable"
    z3_result: Optional[str]    # "sat", "unsat", "unknown", or None
    quality_score: int          # 0–7 from LLM grader
    metrics: dict[str, float | int] = field(default_factory=dict)
    table_entry: dict[str, str | int] | None = None


_openai_client = None


def get_openai_client():
    """Lazily initialize and cache an OpenAI API client."""
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        if not api_key or not base_url:
            raise RuntimeError("Missing OPENAI_API_KEY or OPENAI_BASE_URL environment variable")
        _openai_client = openai.OpenAI(api_key=api_key, base_url=base_url)
    return _openai_client


def _extract_reasoning_from_response(response: Any) -> str:
    """Extract reasoning content from an OpenAI Responses API Response object."""
    reasoning_chunks: list[str] = []
    for item in response.output or []:
        if getattr(item, "type", None) == "reasoning":
            for content_item in getattr(item, "content", []) or []:
                text = getattr(content_item, "text", None)
                if text:
                    reasoning_chunks.append(text)
    return "\n\n".join(reasoning_chunks)


async def verify_autoformalization(
    problem: str,
    expected_answer: str,
    z3_result: str,
    smtlib_program: str,
    full_output: str,
    prompt_name: str = "smtlib_v1",
    model: str | None = None,
    sampling_kwargs: dict[str, Any] | None = None,
    client=None,
    timeout_seconds: int = 900,
    max_retries: int = 3,
    retry_backoff: list[int] = [15, 30, 60, 90, 120],
    log_wandb_metrics: bool | None = None,
    collect_table_entry: bool | None = None,
) -> AutoformalizationResult:
    """Evaluate autoformalization quality via LLM grading.

    Sends the problem, expected answer, Z3 result, SMT-LIB program, and
    full model output to an LLM grader which scores the autoformalization
    on a 0–7 scale across three levels of granularity.

    Returns an AutoformalizationResult with the quality score and metrics.
    """
    collect_metrics = log_wandb_metrics if log_wandb_metrics is not None else True
    should_collect_table_entry = collect_table_entry if collect_table_entry is not None else collect_metrics

    if not smtlib_program or not smtlib_program.strip():
        return AutoformalizationResult(
            answer_status="no_answer",
            z3_result=z3_result,
            quality_score=0,
            metrics={"verifier/rollouts/failure": 1, "verifier/failures/no_input": 1},
        )

    client = client or get_openai_client()

    prompt_template = load_evaluator_prompt(prompt_name)
    prompt_text = prompt_template.format(
        problem=problem,
        expected_answer=expected_answer,
        z3_result=z3_result or "N/A",
        smtlib_program=smtlib_program,
        full_output=full_output,
    )

    if not model:
        raise RuntimeError("verify_autoformalization requires a grader model name")

    api_kwargs = dict(sampling_kwargs) if sampling_kwargs else {}
    loop = asyncio.get_event_loop()

    async def _call_openai():
        return await loop.run_in_executor(
            None,
            lambda: client.responses.create(
                model=model,
                input=prompt_text,
                **api_kwargs,
            ),
        )

    attempt_failure_causes: list[str] = []
    num_retries = 0
    runtime_metrics: dict[str, float | int] = {}

    for attempt in range(1, max_retries + 1):
        attempt_start = time.perf_counter()
        try:
            response = await asyncio.wait_for(_call_openai(), timeout=timeout_seconds)
            latency_seconds = time.perf_counter() - attempt_start

            usage = getattr(response, "usage", None)
            if collect_metrics and usage is not None:
                output_tokens = getattr(usage, "output_tokens", None)
                input_tokens = getattr(usage, "input_tokens", None)
                if output_tokens is None and isinstance(usage, dict):
                    output_tokens = usage.get("output_tokens")
                if input_tokens is None and isinstance(usage, dict):
                    input_tokens = usage.get("input_tokens")
                runtime_metrics = {"verifier/runtime/latency_per_request": latency_seconds}
                if output_tokens is not None:
                    runtime_metrics["verifier/runtime/output_tokens"] = output_tokens
                if input_tokens is not None:
                    runtime_metrics["verifier/runtime/input_tokens"] = input_tokens

            output_text = getattr(response, "output_text", None) or ""
            score_match = re.search(r"<score>(\d+)</score>", output_text)

            if score_match:
                score = min(int(score_match.group(1)), 7)

                # Parse level scores if available
                level_match = re.search(r"<level_scores>(.*?)</level_scores>", output_text)
                if level_match and collect_metrics:
                    level_text = level_match.group(1)
                    for part in level_text.split(","):
                        part = part.strip()
                        if "=" in part:
                            key, val = part.split("=", 1)
                            try:
                                runtime_metrics[f"verifier/level_scores/{key.strip()}"] = int(val.strip())
                            except ValueError:
                                pass

                table_entry = None
                if should_collect_table_entry:
                    reasoning_text = _extract_reasoning_from_response(response)
                    table_entry = {
                        "prompt": prompt_text,
                        "reasoning": reasoning_text,
                        "output_text": output_text,
                        "score": score,
                    }

                runtime_metrics["verifier/rollouts/success"] = 1
                if num_retries > 0:
                    runtime_metrics["verifier/failures/num_retries"] = num_retries

                return AutoformalizationResult(
                    answer_status="graded",
                    z3_result=z3_result,
                    quality_score=score,
                    metrics=runtime_metrics,
                    table_entry=table_entry,
                )
            else:
                # No score tag found
                table_entry = None
                if should_collect_table_entry:
                    reasoning_text = _extract_reasoning_from_response(response)
                    table_entry = {
                        "prompt": prompt_text,
                        "reasoning": reasoning_text,
                        "output_text": output_text,
                        "score": 0,
                    }
                runtime_metrics["verifier/rollouts/failure"] = 1
                runtime_metrics["verifier/failures/no_score_tag"] = 1
                print(f"[verify_autoformalization]: {_timestamp()} - No <score> tag (attempt {attempt}) — returning 0")
                return AutoformalizationResult(
                    answer_status="graded",
                    z3_result=z3_result,
                    quality_score=0,
                    metrics=runtime_metrics,
                    table_entry=table_entry,
                )

        except openai.RateLimitError as e:
            wait_time = retry_backoff[min(attempt - 1, len(retry_backoff) - 1)]
            attempt_failure_causes.append("rate_limit")
            if attempt < max_retries:
                num_retries += 1
            print(f"[verify_autoformalization]: {_timestamp()} - Rate limit (attempt {attempt}/{max_retries}), sleeping {wait_time}s: {e}")
            await asyncio.sleep(wait_time)

        except (asyncio.TimeoutError, TimeoutError):
            wait_time = retry_backoff[min(attempt - 1, len(retry_backoff) - 1)]
            attempt_failure_causes.append("timeout")
            if attempt < max_retries:
                num_retries += 1
            print(f"[verify_autoformalization]: {_timestamp()} - Timeout after {timeout_seconds}s (attempt {attempt}/{max_retries})")
            await asyncio.sleep(wait_time)

        except Exception as e:
            wait_time = retry_backoff[min(attempt - 1, len(retry_backoff) - 1)]
            attempt_failure_causes.append("other")
            if attempt < max_retries:
                num_retries += 1
            print(f"[verify_autoformalization]: {_timestamp()} - Error (attempt {attempt}/{max_retries}): {e}")
            await asyncio.sleep(wait_time)

    print(f"[verify_autoformalization]: {_timestamp()} - All {max_retries} attempts failed — returning score=0")
    return AutoformalizationResult(
        answer_status="graded",
        z3_result=z3_result,
        quality_score=0,
        metrics={"verifier/rollouts/failure": 1, "verifier/failures/all_attempts_failed": 1},
    )


# ─────────────────────────────────────────────────────────────────────
# RPC clients
# ─────────────────────────────────────────────────────────────────────

async def verify_answer_rpc(
    session: aiohttp.ClientSession,
    host: str,
    port: int,
    prediction: str,
    gold: str,
    strict: bool = True,
    max_prediction_length: int = 1000,
) -> str:
    """Call the SmtlibEnvironment's /verify_answer endpoint (Z3 only).

    Returns: answer_status string ("correct", "wrong", "no_answer", "unparsable")
    """
    json_payload = {
        "prediction": prediction,
        "gold": gold,
        "strict": strict,
        "max_prediction_length": max_prediction_length,
    }
    async with session.post(
        f"http://{host}:{port}/verify_answer",
        json=json_payload,
    ) as response:
        if response.status == 200:
            data = await response.json()
            return data["answer_status"]
        else:
            logger.error(f"Error verifying answer: {response.status}")
            logger.error(f"Response: {await response.text()}")
            raise ValueError("Error verifying answer")


async def verify_incremental_rpc(
    session: aiohttp.ClientSession,
    host: str,
    port: int,
    prediction: str,
    gold: str,
) -> Dict[str, Any]:
    """Call /verify_incremental endpoint for long SMT-LIB programs.

    Returns dict with:
      - answer_status: "correct"|"wrong"|"no_answer"|"unparsable"
      - z3_result: "sat"|"unsat"|"unknown"|None
      - progress_ratio: float 0.0–1.0
      - commands_total: int
      - commands_ok: int
    """
    json_payload = {"prediction": prediction, "gold": gold}
    async with session.post(
        f"http://{host}:{port}/verify_incremental",
        json=json_payload,
    ) as response:
        if response.status == 200:
            return await response.json()
        else:
            logger.error(f"Error in incremental verification: {response.status}")
            logger.error(f"Response: {await response.text()}")
            raise ValueError("Error in incremental verification")


async def verify_combined_rpc(
    session: aiohttp.ClientSession,
    host: str,
    port: int,
    prediction: str,
    gold: str,
    problem: str,
) -> Dict[str, Any]:
    """Call SmtlibGraderEnvironment's /verify_combined endpoint.

    Returns dict with:
      - answer_status: "correct"|"wrong"|"no_answer"|"unparsable"
      - z3_result: "sat"|"unsat"|"unknown"|None
      - quality_score: int 0–7
    """
    json_payload = {
        "prediction": prediction,
        "gold": gold,
        "problem": problem,
    }
    async with session.post(
        f"http://{host}:{port}/verify_combined",
        json=json_payload,
    ) as response:
        if response.status == 200:
            return await response.json()
        else:
            logger.error(f"Error in combined verification: {response.status}")
            logger.error(f"Response: {await response.text()}")
            raise ValueError("Error in combined verification")


# ─────────────────────────────────────────────────────────────────────
# FastAPI Environment Servers
# ─────────────────────────────────────────────────────────────────────

class SmtlibEnvironment:
    """Z3-only verification environment for PipelineRL.

    Drop-in replacement for MathEnvironment. Same /verify_answer contract.
    Also provides /verify_incremental for long SMT-LIB programs that
    gives partial credit based on how much of the program is valid.
    """

    def __init__(self, timeout_ms: int = 30000):
        self.timeout_ms = timeout_ms

    def launch(self, port: int):
        app = FastAPI()
        timeout_ms = self.timeout_ms

        with ProcessPoolExecutor(max_workers=4) as process_pool:

            @app.post("/verify_answer")
            async def verify(request: dict):
                prediction = request["prediction"]
                gold = request["gold"]

                loop = asyncio.get_event_loop()
                answer_status = await loop.run_in_executor(
                    process_pool,
                    partial(verify_answer, prediction, gold),
                )
                return JSONResponse(content={"answer_status": answer_status})

            @app.post("/verify_incremental")
            async def verify_incremental_endpoint(request: dict):
                """Incremental Z3 verification for long SMT-LIB programs.

                Verifies command-by-command and returns progress_ratio (0–1)
                indicating the fraction of commands that parsed successfully.
                """
                prediction = request["prediction"]
                gold = request["gold"]

                smtlib_code = extract_smtlib_from_generation(prediction)
                if smtlib_code is None:
                    return JSONResponse(content={
                        "answer_status": "no_answer",
                        "z3_result": None,
                        "progress_ratio": 0.0,
                        "commands_total": 0,
                        "commands_ok": 0,
                    })

                answer_type = "entailment"
                expected = gold
                if ":" in gold and gold.split(":")[0] in ("entailment", "binary", "boolean", "assignment"):
                    answer_type, expected = gold.split(":", 1)

                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    process_pool,
                    partial(verify_smtlib_incremental, smtlib_code, expected, answer_type, timeout_ms),
                )

                # Map to standard answer_status
                if result["status"] == "no_program":
                    answer_status = "no_answer"
                elif result["correct"]:
                    answer_status = "correct"
                elif result["status"] == "partial":
                    answer_status = "unparsable" if result["progress_ratio"] < 0.5 else "wrong"
                elif result["z3_result"] == "unknown":
                    answer_status = "unparsable"
                else:
                    answer_status = "wrong"

                return JSONResponse(content={
                    "answer_status": answer_status,
                    "z3_result": result["z3_result"],
                    "progress_ratio": result["progress_ratio"],
                    "commands_total": result["commands_total"],
                    "commands_ok": result["commands_ok"],
                })

            @app.get("/health")
            async def health():
                return JSONResponse(content={"status": "ok"})

            uvicorn.run(app, host="0.0.0.0", port=port, timeout_keep_alive=60)


class SmtlibGraderEnvironment:
    """Combined Z3 + LLM grading environment for PipelineRL.

    Provides two endpoints:
      - POST /verify_answer  (Z3 only, same contract as SmtlibEnvironment)
      - POST /verify_combined (Z3 + LLM autoformalization grading)

    The /verify_combined endpoint:
      1. Extracts the SMT-LIB program from the model output
      2. Runs it through Z3 for symbolic verification
      3. Sends the problem + SMT-LIB + Z3 result to an LLM grader
         for autoformalization quality scoring (0–7)
      4. Returns both answer_status and quality_score
    """

    def __init__(
        self,
        model_name: str | None = None,
        sampling_kwargs: dict[str, Any] | None = None,
        prompt_name: str = "smtlib_v1",
        timeout_ms: int = 30000,
    ):
        self.model_name = model_name
        self.sampling_kwargs = sampling_kwargs
        self.prompt_name = prompt_name
        self.timeout_ms = timeout_ms

    def launch(self, port: int):
        app = FastAPI()
        process_pool = ProcessPoolExecutor(max_workers=4)
        model_name = self.model_name
        sampling_kwargs = self.sampling_kwargs
        prompt_name = self.prompt_name

        @app.post("/verify_answer")
        async def verify_z3_only(request: dict):
            """Z3-only verification (same contract as SmtlibEnvironment)."""
            prediction = request["prediction"]
            gold = request["gold"]

            loop = asyncio.get_event_loop()
            answer_status = await loop.run_in_executor(
                process_pool,
                partial(verify_answer, prediction, gold),
            )
            return JSONResponse(content={"answer_status": answer_status})

        @app.post("/verify_combined")
        async def verify_combined(request: dict):
            """Combined Z3 + LLM autoformalization grading.

            Expected JSON:
            {
                "prediction": "<full model generation>",
                "gold": "<expected answer, possibly with type prefix>",
                "problem": "<original problem text>"
            }

            Returns:
            {
                "answer_status": "correct"|"wrong"|"no_answer"|"unparsable",
                "z3_result": "sat"|"unsat"|"unknown"|null,
                "quality_score": 0-7
            }
            """
            prediction = request["prediction"]
            gold = request["gold"]
            problem = request.get("problem", "")

            # Step 1: Extract SMT-LIB and run Z3
            loop = asyncio.get_event_loop()
            answer_status = await loop.run_in_executor(
                process_pool,
                partial(verify_answer, prediction, gold),
            )

            # Also get the raw Z3 result for the LLM grader
            smtlib_code = extract_smtlib_from_generation(prediction)
            z3_result = None
            if smtlib_code:
                answer_type = "entailment"
                expected = gold
                if ":" in gold and gold.split(":")[0] in ("entailment", "binary", "boolean", "assignment"):
                    answer_type, expected = gold.split(":", 1)
                z3_detail = await loop.run_in_executor(
                    process_pool,
                    partial(verify_smtlib_z3, smtlib_code, expected, answer_type),
                )
                z3_result = z3_detail.get("z3_result")

            # Step 2: LLM grading of autoformalization quality
            quality_score = 0
            if smtlib_code and model_name:
                # Strip answer_type prefix from gold for display
                display_answer = gold
                if ":" in gold and gold.split(":")[0] in ("entailment", "binary", "boolean", "assignment"):
                    display_answer = gold.split(":", 1)[1]

                try:
                    client = get_openai_client()
                    grading_result = await verify_autoformalization(
                        problem=problem,
                        expected_answer=display_answer,
                        z3_result=z3_result or "N/A",
                        smtlib_program=smtlib_code,
                        full_output=prediction,
                        prompt_name=prompt_name,
                        model=model_name,
                        sampling_kwargs=sampling_kwargs,
                        client=client,
                        log_wandb_metrics=False,
                        collect_table_entry=False,
                    )
                    quality_score = grading_result.quality_score
                except Exception as e:
                    logger.error(f"LLM grading failed: {e}")
                    quality_score = 0

            return JSONResponse(content={
                "answer_status": answer_status,
                "z3_result": z3_result,
                "quality_score": quality_score,
            })

        @app.get("/health")
        async def health():
            return JSONResponse(content={"status": "ok"})

        uvicorn.run(app, host="0.0.0.0", port=port, timeout_keep_alive=60)
