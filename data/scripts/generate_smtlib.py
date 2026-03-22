#!/usr/bin/env python3
"""
Generate SMT-LIB programs for formal reasoning benchmarks using an
OpenAI-compatible chat endpoint.

Loads benchmark datasets (FOLIO, ProofWriter, ZebraLogic, AR-LSAT, BBEH,
HLE, StrategyQA, ProntoQA), prompts a served LLM to encode each problem
as an SMT-LIB 2.6 program, and writes the results to JSONL + optionally
pushes to HuggingFace Hub.

Example:
    python scripts/generate_smtlib.py \
        --benchmark folio \
        --model Qwen/Qwen3-32B \
        --base-url http://localhost:39877/v1 \
        --max-tokens 4096 \
        --outfile-json-filename outputs/folio_gen.jsonl \
        --extract-smtlib

    python scripts/generate_smtlib.py \
        --benchmark all \
        --model Qwen/Qwen3-32B \
        --base-url http://localhost:39877/v1 \
        --max-tokens 4096 \
        --outfile-json-filename outputs/all_gen.jsonl \
        --output-dataset-name myorg/smtlib-generations
"""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from datasets import Dataset, load_dataset
from openai import AsyncOpenAI, OpenAIError


# ─────────────────────────────────────────────────────────────────────
# Benchmark registry
# ─────────────────────────────────────────────────────────────────────

BENCHMARK_REGISTRY: Dict[str, Dict[str, Any]] = {
    "folio": {
        "hub_id": "yale-nlp/FOLIO",
        "split": "validation",
        "answer_type": "entailment",
    },
    "proofwriter": {
        "hub_id": "allenai/proofwriter-dataset-V2020.12.3",
        "config": "depth-5",
        "split": "test",
        "answer_type": "binary",
    },
    "zebralogic": {
        "hub_id": "yuchenlin/ZebraLogic",
        "split": "test",
        "answer_type": "assignment",
    },
    "ar_lsat": {
        "hub_id": "dmayhem93/agieval-lsat-ar",
        "split": "test",
        "answer_type": "multiple_choice",
    },
    "bbeh": {
        "hub_id": "google/bbeh",
        "config": "logical_deduction",
        "split": "test",
        "answer_type": "string",
    },
    "hle": {
        "hub_id": "cais/hle",
        "split": "test",
        "answer_type": "string",
    },
    "strategyqa": {
        "hub_id": "ChilleD/StrategyQA",
        "split": "test",
        "answer_type": "boolean",
    },
    "prontoqa": {
        "hub_id": "renma/ProntoQA",
        "split": "test",
        "answer_type": "binary",
    },
}


# ─────────────────────────────────────────────────────────────────────
# Benchmark formatters
# ─────────────────────────────────────────────────────────────────────

def format_folio(sample: Dict[str, Any]) -> Dict[str, str]:
    premises = sample.get("premises") or sample.get("premise", "")
    conclusion = sample.get("conclusion", "")
    label = sample.get("label", "")
    task = (
        f"Premises:\n{premises}\n\n"
        f"Conclusion: {conclusion}\n\n"
        f"Does the conclusion logically follow from the premises? "
        f"Encode this as an SMT-LIB program to check entailment."
    )
    return {"task": task, "expected_answer": str(label), "answer_type": "entailment"}


def format_proofwriter(sample: Dict[str, Any]) -> Dict[str, str]:
    theory = sample.get("theory", "") or sample.get("context", "")
    question = sample.get("question", "") or sample.get("hypothesis", "")
    answer = sample.get("answer", "") or sample.get("label", "")
    task = (
        f"Theory (facts and rules):\n{theory}\n\n"
        f"Question: {question}\n\n"
        f"Based on the theory, is the question statement true or false? "
        f"Encode the theory and query as an SMT-LIB program."
    )
    return {"task": task, "expected_answer": str(answer), "answer_type": "binary"}


def format_zebralogic(sample: Dict[str, Any]) -> Dict[str, str]:
    puzzle = sample.get("puzzle", "") or sample.get("input", "")
    solution = sample.get("solution", "") or sample.get("target", "")
    if isinstance(solution, dict):
        solution = json.dumps(solution)
    task = (
        f"Logic Puzzle:\n{puzzle}\n\n"
        f"Find the assignment that satisfies all constraints. "
        f"Encode the puzzle constraints as an SMT-LIB program and use "
        f"(check-sat) followed by (get-model) to find the solution."
    )
    return {"task": task, "expected_answer": str(solution), "answer_type": "assignment"}


def format_ar_lsat(sample: Dict[str, Any]) -> Dict[str, str]:
    passage = sample.get("passage", "") or sample.get("context", "")
    question = sample.get("question", "")
    options = sample.get("options", []) or sample.get("choices", [])
    answer = sample.get("answer", "") or sample.get("label", "")

    options_text = ""
    if isinstance(options, list):
        for i, opt in enumerate(options):
            letter = chr(ord("A") + i)
            if isinstance(opt, dict):
                opt = opt.get("text", str(opt))
            options_text += f"  ({letter}) {opt}\n"

    task = (
        f"Passage:\n{passage}\n\n"
        f"Question: {question}\n"
    )
    if options_text:
        task += f"\nOptions:\n{options_text}\n"
    task += (
        f"Encode the constraints from the passage as an SMT-LIB program. "
        f"For each answer option, check which one is consistent with "
        f"all constraints."
    )
    return {"task": task, "expected_answer": str(answer), "answer_type": "multiple_choice"}


def format_bbeh(sample: Dict[str, Any]) -> Dict[str, str]:
    input_text = sample.get("input", "") or sample.get("question", "")
    target = sample.get("target", "") or sample.get("answer", "")
    task = (
        f"Problem:\n{input_text}\n\n"
        f"Encode this logical reasoning problem as an SMT-LIB program "
        f"to determine the answer."
    )
    return {"task": task, "expected_answer": str(target), "answer_type": "string"}


def format_hle(sample: Dict[str, Any]) -> Dict[str, str]:
    question = sample.get("question", "") or sample.get("input", "")
    answer = sample.get("answer", "") or sample.get("target", "")
    task = (
        f"Question:\n{question}\n\n"
        f"If this question involves logical or mathematical reasoning, "
        f"encode it as an SMT-LIB program. Otherwise, decompose it into "
        f"logical premises and encode the reasoning as SMT-LIB."
    )
    return {"task": task, "expected_answer": str(answer), "answer_type": "string"}


def format_strategyqa(sample: Dict[str, Any]) -> Dict[str, str]:
    question = sample.get("question", "")
    answer = sample.get("answer", "")
    task = (
        f"Question: {question}\n\n"
        f"Decompose this yes/no question into explicit logical premises "
        f"and encode the reasoning chain as an SMT-LIB program to "
        f"determine the answer."
    )
    return {"task": task, "expected_answer": str(answer), "answer_type": "boolean"}


def format_prontoqa(sample: Dict[str, Any]) -> Dict[str, str]:
    context = sample.get("context", "") or sample.get("theory", "")
    question = sample.get("question", "") or sample.get("hypothesis", "")
    answer = sample.get("answer", "") or sample.get("label", "")
    task = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Encode the context as first-order logic assertions and check "
        f"whether the question statement is entailed. Use an SMT-LIB program."
    )
    return {"task": task, "expected_answer": str(answer), "answer_type": "binary"}


FORMATTERS = {
    "folio": format_folio,
    "proofwriter": format_proofwriter,
    "zebralogic": format_zebralogic,
    "ar_lsat": format_ar_lsat,
    "bbeh": format_bbeh,
    "hle": format_hle,
    "strategyqa": format_strategyqa,
    "prontoqa": format_prontoqa,
}


# ─────────────────────────────────────────────────────────────────────
# SMT-LIB extraction
# ─────────────────────────────────────────────────────────────────────

def extract_smtlib(completion: str) -> Optional[str]:
    """Extract SMT-LIB code from a model completion."""
    if not completion:
        return None

    # Try fenced code blocks: ```smtlib, ```smt2, ```smt-lib, ```smt, ```lisp
    match = re.search(
        r"```(?:smtlib|smt2|smt-lib|smt|lisp)\s*\n(.*?)```",
        completion,
        re.DOTALL,
    )
    if match:
        return match.group(1).strip()

    # Fallback: generic code block containing SMT-LIB keywords
    match = re.search(r"```\s*\n(.*?)```", completion, re.DOTALL)
    if match:
        code = match.group(1).strip()
        if any(kw in code for kw in ["(set-logic", "(declare-", "(assert", "(check-sat"]):
            return code

    # Unfenced (set-logic ...) ... (check-sat)
    match = re.search(
        r"(\(set-logic\s+\S+\).*?\(check-sat\))",
        completion,
        re.DOTALL,
    )
    if match:
        return match.group(1).strip()

    # Line-by-line paren scanning: collect consecutive lines starting with '(' or ';'
    # (from VLSM's extract_smt_code fallback)
    lines = completion.split("\n")
    smt_lines: list[str] = []
    in_smt = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("("):
            in_smt = True
        if in_smt:
            smt_lines.append(line)
            if stripped and not stripped.startswith("(") and not stripped.startswith(";"):
                if not any(smt_lines[-1].strip().endswith(c) for c in ["(", " "]):
                    break
    if smt_lines:
        return "\n".join(smt_lines).strip()

    return None


# ─────────────────────────────────────────────────────────────────────
# Writers (reused from generate_sglang.py)
# ─────────────────────────────────────────────────────────────────────

class StreamingJSONLWriter:
    """Append objects into a JSONL file safely with an async lock."""

    def __init__(self, path: str):
        self.path = path
        self.lock = asyncio.Lock()
        self._file = open(self.path, "w", encoding="utf-8")

    async def write(self, obj: Dict[str, Any]) -> None:
        async with self.lock:
            json.dump(obj, self._file, ensure_ascii=False)
            self._file.write("\n")
            self._file.flush()

    async def close(self) -> None:
        async with self.lock:
            self._file.close()


class StreamingHFDatasetWriter:
    """Push generated samples to a HuggingFace dataset repository incrementally."""

    def __init__(self, dataset_id: str, split: str, push_every: int):
        self.dataset_id = dataset_id
        self.config_name = "default"
        self.split = split
        self.private = True
        self.push_every = max(push_every, 1)
        self.lock = asyncio.Lock()
        self.push_lock = asyncio.Lock()
        self.rows: List[Dict[str, Any]] = []
        self._pending_since_push = 0
        self._last_pushed_len = 0

    async def write(self, obj: Dict[str, Any]) -> None:
        snapshot: Optional[List[Dict[str, Any]]] = None
        async with self.lock:
            self.rows.append(obj)
            self._pending_since_push += 1
            if self._pending_since_push >= self.push_every:
                snapshot = list(self.rows)
                self._pending_since_push = 0

        if snapshot is not None:
            await self._push_snapshot(snapshot)

    async def _push_snapshot(self, snapshot: List[Dict[str, Any]]) -> None:
        async with self.push_lock:
            try:
                dataset = Dataset.from_list(snapshot)
                commit_message = f"Update {self.split} with {len(snapshot)} samples"
                await asyncio.to_thread(
                    dataset.push_to_hub,
                    self.dataset_id,
                    config_name=self.config_name,
                    split=self.split,
                    private=self.private,
                    commit_message=commit_message,
                )
                self._last_pushed_len = len(snapshot)
                print(f"Pushed {len(snapshot)} samples to {self.dataset_id}:{self.split}")
            except Exception as exc:
                print(f"Failed to push to {self.dataset_id}:{self.split}: {exc}")

    async def close(self) -> None:
        snapshot: Optional[List[Dict[str, Any]]] = None
        async with self.lock:
            if len(self.rows) > self._last_pushed_len:
                snapshot = list(self.rows)
                self._pending_since_push = 0

        if snapshot is not None:
            await self._push_snapshot(snapshot)


class CompositeWriter:
    """Fan out writes to multiple writers."""

    def __init__(self, writers: List[Any]):
        self.writers = writers

    async def write(self, obj: Dict[str, Any]) -> None:
        await asyncio.gather(*(w.write(obj) for w in self.writers))

    async def close(self) -> None:
        await asyncio.gather(*(w.close() for w in self.writers))


# ─────────────────────────────────────────────────────────────────────
# Chat with retry
# ─────────────────────────────────────────────────────────────────────

async def chat_with_retry(
    client: AsyncOpenAI,
    messages: List[Dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    max_retries: int,
    initial_backoff: float,
    backoff_multiplier: float,
    extra_body: Optional[Dict[str, Any]],
) -> Any:
    def _is_retryable(exc: Exception) -> bool:
        name = exc.__class__.__name__
        text = str(exc)
        retryable_names = {
            "APITimeoutError", "APIConnectionError", "InternalServerError",
            "ServiceUnavailableError", "RateLimitError",
        }
        retryable_phrases = [
            "timed out", "No available workers", "all circuits open",
            "temporarily overloaded",
        ]
        if name in retryable_names:
            return True
        return any(phrase.lower() in text.lower() for phrase in retryable_phrases)

    backoff = max(initial_backoff, 0.0)
    for attempt in range(max_retries):
        try:
            return await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                extra_body=extra_body,
            )
        except Exception as exc:
            if attempt == max_retries - 1 or not _is_retryable(exc):
                raise exc
            await asyncio.sleep(backoff)
            backoff = max(backoff * backoff_multiplier, 0.0)


# ─────────────────────────────────────────────────────────────────────
# Dataset loading
# ─────────────────────────────────────────────────────────────────────

def load_benchmark(benchmark_name: str) -> List[Dict[str, Any]]:
    """Load and format a benchmark dataset."""
    if benchmark_name not in BENCHMARK_REGISTRY:
        raise ValueError(
            f"Unknown benchmark '{benchmark_name}'. "
            f"Available: {list(BENCHMARK_REGISTRY.keys())}"
        )

    cfg = BENCHMARK_REGISTRY[benchmark_name]
    formatter = FORMATTERS[benchmark_name]

    load_kwargs: Dict[str, Any] = {"path": cfg["hub_id"], "split": cfg["split"]}
    if "config" in cfg:
        load_kwargs["name"] = cfg["config"]

    print(f"Loading benchmark '{benchmark_name}' from {cfg['hub_id']}...")
    dataset = load_dataset(**load_kwargs)

    samples = []
    for idx, row in enumerate(dataset):
        try:
            formatted = formatter(row)
            formatted["benchmark"] = benchmark_name
            formatted["index"] = idx
            samples.append(formatted)
        except Exception as exc:
            print(f"Warning: skipping {benchmark_name} sample {idx}: {exc}")

    print(f"  Loaded {len(samples)} samples from '{benchmark_name}'")
    return samples


# ─────────────────────────────────────────────────────────────────────
# Sample processing
# ─────────────────────────────────────────────────────────────────────

async def process_sample(
    semaphore: asyncio.Semaphore,
    client: AsyncOpenAI,
    sample: Dict[str, Any],
    request_idx: int,
    args: argparse.Namespace,
    system_prompt: str,
    writer: Any,
    extra_body: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": sample["task"]})

    async with semaphore:
        try:
            response = await chat_with_retry(
                client=client,
                messages=messages,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.request_timeout,
                max_retries=args.max_retries,
                initial_backoff=args.retry_initial_backoff,
                backoff_multiplier=args.retry_backoff_multiplier,
                extra_body=extra_body,
            )
            choice = response.choices[0].message
            completion = choice.content or ""

            result: Dict[str, Any] = {
                "index": sample["index"],
                "request_idx": request_idx,
                "benchmark": sample["benchmark"],
                "prompt": sample["task"],
                "messages": messages,
                "completion": completion,
                "expected_answer": sample["expected_answer"],
                "answer_type": sample["answer_type"],
                "finish_reason": response.choices[0].finish_reason,
                "usage": response.usage.model_dump() if response.usage else None,
            }

            if args.extract_smtlib:
                result["smtlib_program"] = extract_smtlib(completion)

            await writer.write(result)
            return result

        except OpenAIError as exc:
            result = {
                "index": sample["index"],
                "request_idx": request_idx,
                "benchmark": sample["benchmark"],
                "prompt": sample["task"],
                "messages": messages,
                "expected_answer": sample["expected_answer"],
                "answer_type": sample["answer_type"],
                "error": f"{exc.__class__.__name__}: {exc}",
            }
            await writer.write(result)
            return result

        except Exception as exc:
            result = {
                "index": sample["index"],
                "request_idx": request_idx,
                "benchmark": sample["benchmark"],
                "prompt": sample["task"],
                "messages": messages,
                "expected_answer": sample["expected_answer"],
                "answer_type": sample["answer_type"],
                "error": f"UnexpectedError: {exc}",
            }
            await writer.write(result)
            return result


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SMT-LIB programs for formal reasoning benchmarks."
    )
    # Benchmark selection
    parser.add_argument(
        "--benchmark",
        required=True,
        help=(
            "Benchmark name or 'all'. "
            f"Available: {', '.join(BENCHMARK_REGISTRY.keys())}"
        ),
    )
    # Model / endpoint
    parser.add_argument("--model", required=True, help="Model name for the chat endpoint.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL.")
    parser.add_argument("--api-key", default=None, help="API key (defaults to OPENAI_API_KEY).")
    # Generation parameters
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-initial-backoff", type=float, default=1.0)
    parser.add_argument("--retry-backoff-multiplier", type=float, default=2.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--requests-per-prompt", type=int, default=1)
    # Prompt
    parser.add_argument(
        "--smtlib-system-prompt",
        default=None,
        help="Path to system prompt file. Defaults to data/prompts/smtlib_system_prompt.txt.",
    )
    # Output
    parser.add_argument("--outfile-json-filename", required=True, help="Output JSONL path.")
    parser.add_argument("--output-dataset-name", default=None, help="HF dataset repo to push to.")
    parser.add_argument("--push-every", type=int, default=50)
    # Processing
    parser.add_argument("--extract-smtlib", action="store_true", help="Extract SMT-LIB from completions.")
    parser.add_argument("--offset", type=int, default=0, help="Start index within the benchmark.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of samples to process.")

    return parser.parse_args()


def _load_system_prompt(path: Optional[str]) -> str:
    """Load the system prompt from file."""
    if path is None:
        # Default path relative to script location
        script_dir = Path(__file__).resolve().parent.parent
        path = str(script_dir / "prompts" / "smtlib_system_prompt.txt")

    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


async def run(args: argparse.Namespace) -> None:
    system_prompt = _load_system_prompt(args.smtlib_system_prompt)

    # Load benchmark(s)
    if args.benchmark.lower() == "all":
        all_samples: List[Dict[str, Any]] = []
        for name in BENCHMARK_REGISTRY:
            try:
                all_samples.extend(load_benchmark(name))
            except Exception as exc:
                print(f"Warning: failed to load benchmark '{name}': {exc}")
        samples = all_samples
    else:
        samples = load_benchmark(args.benchmark)

    # Apply offset/limit
    start = max(args.offset, 0)
    end = len(samples) if args.limit is None else min(len(samples), start + args.limit)
    samples = samples[start:end]

    if not samples:
        print("No samples to process.")
        return

    # Setup client and writers
    client = AsyncOpenAI(
        api_key=args.api_key or os.environ.get("OPENAI_API_KEY"),
        base_url=args.base_url,
    )
    semaphore = asyncio.Semaphore(max(args.concurrency, 1))
    writers: List[Any] = [StreamingJSONLWriter(args.outfile_json_filename)]
    if args.output_dataset_name:
        writers.append(StreamingHFDatasetWriter(
            dataset_id=args.output_dataset_name,
            split="train",
            push_every=args.push_every,
        ))

    writer = CompositeWriter(writers) if len(writers) > 1 else writers[0]
    extra_body = (
        {"chat_template_kwargs": {"enable_thinking": True}}
        if args.enable_thinking
        else None
    )

    per_prompt = max(args.requests_per_prompt, 1)
    tasks = [
        process_sample(
            semaphore, client, sample, request_idx,
            args, system_prompt, writer, extra_body,
        )
        for sample in samples
        for request_idx in range(per_prompt)
    ]

    print(f"Dispatching {len(tasks)} requests ({len(samples)} samples x {per_prompt} per prompt)...")
    try:
        await asyncio.gather(*tasks)
    finally:
        await writer.close()

    print(f"Wrote {len(tasks)} records to {args.outfile_json_filename}")


def main() -> None:
    args = parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
