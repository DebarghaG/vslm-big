#!/usr/bin/env python3
"""
Standalone evaluation script for SMT-LIB program generation.

Uses vLLM for batch inference and Z3 for verification. Adapted from
the VLSM eval.py, but reuses QED-Nano's verification functions.

Example:
    python -m pipelinerl.domains.smtlib.eval \
        --model-path Qwen/Qwen3-4B \
        --test-datasets folio proofwriter \
        --max-samples 100 \
        --output-file eval_results.json
"""

import argparse
import json
import os
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from .verifier_api import extract_smtlib_from_generation, verify_smtlib_z3
from .load_datasets import load_datasets


def create_prompt(task: str, system_prompt: Optional[str] = None) -> str:
    """Create an evaluation prompt for SMT-LIB generation."""
    prompt = ""
    if system_prompt:
        prompt += system_prompt + "\n\n"
    prompt += (
        "Encode the following reasoning problem as an SMT-LIB program:\n\n"
        f"{task}\n"
    )
    return prompt


def verify_single(
    smt_code: str,
    gold: str,
    timeout_ms: int = 30000,
) -> Dict[str, Any]:
    """Verify a single SMT-LIB program against a gold answer.

    Handles the answer_type prefix convention (e.g., 'entailment:True').
    """
    answer_type = "entailment"
    expected = gold
    if ":" in gold and gold.split(":")[0] in (
        "entailment", "binary", "boolean", "assignment",
    ):
        answer_type, expected = gold.split(":", 1)

    return verify_smtlib_z3(smt_code, expected, answer_type, timeout_ms)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SMT-LIB generation with vLLM + Z3"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path or HF model ID for the model to evaluate",
    )
    parser.add_argument(
        "--test-datasets",
        nargs="+",
        default=["folio", "proofwriter"],
        help="Benchmark names or hub_ids to evaluate on",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="Max samples per dataset (-1 = all)",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="smtlib_eval_results.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Max generation tokens",
    )
    parser.add_argument(
        "--z3-timeout-ms",
        type=int,
        default=60000,
        help="Z3 solver timeout in milliseconds",
    )
    parser.add_argument(
        "--z3-workers",
        type=int,
        default=8,
        help="Number of parallel Z3 worker processes",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="vLLM GPU memory utilization",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=str,
        default=None,
        help="Path to system prompt file (optional)",
    )
    args = parser.parse_args()

    # Lazy import vLLM (only needed at eval time)
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        raise ImportError("vLLM is required for evaluation. Install with: pip install vllm")

    # Load system prompt
    system_prompt = None
    if args.system_prompt_file and os.path.isfile(args.system_prompt_file):
        with open(args.system_prompt_file) as f:
            system_prompt = f.read().strip()

    # Load test data
    print("=" * 80)
    print("Loading test datasets...")
    print("=" * 80)

    dataset_specs = []
    for name in args.test_datasets:
        if "/" in name:
            dataset_specs.append({"hub_id": name, "split": "test"})
        else:
            dataset_specs.append({"hub_id": name, "split": "test"})

    # Use load_datasets with string names directly
    test_data = load_datasets(args.test_datasets, seed=42)

    if args.max_samples > 0:
        test_data = test_data[: args.max_samples]

    print(f"Total test samples: {len(test_data)}")
    if not test_data:
        print("No test data loaded. Check dataset names.")
        return

    # Prepare prompts
    prompts = [create_prompt(sample["task"], system_prompt) for sample in test_data]

    # Load model
    print(f"\nLoading model: {args.model_path}")
    model = LLM(
        model=args.model_path,
        trust_remote_code=True,
        max_model_len=8192,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_tokens,
        stop=["```\n\n"],
    )

    # Generate
    print(f"\nGenerating SMT-LIB programs for {len(prompts)} problems...")
    t0 = time.time()
    outputs = model.generate(prompts, sampling_params)
    gen_time = time.time() - t0
    print(f"Generation complete in {gen_time:.1f}s ({len(prompts)/gen_time:.1f} samples/s)")

    # Verify with Z3
    print(f"\nVerifying with Z3 ({args.z3_workers} workers, {args.z3_timeout_ms}ms timeout)...")
    results = []
    stats = {
        "total": len(outputs),
        "extracted": 0,
        "z3_decided": 0,
        "correct": 0,
        "wrong": 0,
        "parse_error": 0,
        "no_program": 0,
        "by_dataset": {},
    }

    with ProcessPoolExecutor(max_workers=args.z3_workers) as pool:
        futures = []
        for idx, (output, sample) in enumerate(zip(outputs, test_data)):
            generated = output.outputs[0].text
            smt_code = extract_smtlib_from_generation(generated)
            gold = sample["answer"]
            dataset_name = sample.get("dataset", "unknown")

            if smt_code:
                stats["extracted"] += 1
                future = pool.submit(verify_single, smt_code, gold, args.z3_timeout_ms)
                futures.append((idx, future, generated, smt_code, gold, dataset_name, sample))
            else:
                results.append({
                    "index": idx,
                    "dataset": dataset_name,
                    "task": sample["task"][:200],
                    "gold": gold,
                    "generated": generated[:500],
                    "smt_code": None,
                    "z3_result": None,
                    "correct": False,
                    "status": "no_program",
                })
                stats["no_program"] += 1
                ds_stats = stats["by_dataset"].setdefault(dataset_name, {"total": 0, "correct": 0, "extracted": 0})
                ds_stats["total"] += 1

        for idx, future, generated, smt_code, gold, dataset_name, sample in futures:
            try:
                z3_result = future.result(timeout=120)
            except Exception as e:
                z3_result = {"status": "error", "z3_result": None, "correct": False, "error": str(e)}

            is_correct = z3_result.get("correct", False)
            z3_status = z3_result.get("status", "error")

            if z3_status == "success":
                stats["z3_decided"] += 1
                if is_correct:
                    stats["correct"] += 1
                else:
                    stats["wrong"] += 1
            elif z3_status == "parse_error":
                stats["parse_error"] += 1

            ds_stats = stats["by_dataset"].setdefault(dataset_name, {"total": 0, "correct": 0, "extracted": 0})
            ds_stats["total"] += 1
            ds_stats["extracted"] += 1
            if is_correct:
                ds_stats["correct"] += 1

            results.append({
                "index": idx,
                "dataset": dataset_name,
                "task": sample["task"][:200],
                "gold": gold,
                "generated": generated[:500],
                "smt_code": smt_code[:500] if smt_code else None,
                "z3_result": z3_result.get("z3_result"),
                "correct": is_correct,
                "status": z3_status,
            })

    # Sort results by index
    results.sort(key=lambda r: r["index"])

    # Print summary
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    total = stats["total"]
    print(f"Total samples:     {total}")
    print(f"SMT extracted:     {stats['extracted']}/{total} ({100*stats['extracted']/total:.1f}%)")
    print(f"Z3 decided:        {stats['z3_decided']}/{total} ({100*stats['z3_decided']/total:.1f}%)")
    print(f"Correct:           {stats['correct']}/{total} ({100*stats['correct']/total:.1f}%)")
    print(f"Wrong:             {stats['wrong']}/{total}")
    print(f"Parse errors:      {stats['parse_error']}/{total}")
    print(f"No program:        {stats['no_program']}/{total}")

    if stats["by_dataset"]:
        print(f"\n{'Dataset':<20} {'Accuracy':>10} {'Extracted':>12} {'Total':>8}")
        print("-" * 52)
        for ds, ds_stats in sorted(stats["by_dataset"].items()):
            acc = 100 * ds_stats["correct"] / ds_stats["total"] if ds_stats["total"] > 0 else 0
            ext = 100 * ds_stats["extracted"] / ds_stats["total"] if ds_stats["total"] > 0 else 0
            print(f"{ds:<20} {acc:>9.1f}% {ext:>10.1f}%  {ds_stats['total']:>6}")

    # Save results
    output = {
        "model": args.model_path,
        "stats": stats,
        "generation_time_seconds": gen_time,
        "z3_timeout_ms": args.z3_timeout_ms,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "results": results,
    }

    with open(args.output_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()
