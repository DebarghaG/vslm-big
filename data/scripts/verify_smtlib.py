#!/usr/bin/env python3
"""
Verify generated SMT-LIB programs using Z3.

Reads a JSONL file of generated completions, extracts SMT-LIB programs,
runs them through Z3, checks correctness against expected answers,
and writes an augmented JSONL file with verification results.

Example:
    python scripts/verify_smtlib.py \
        --input-file outputs/folio_gen.jsonl \
        --output-file outputs/folio_verified.jsonl \
        --timeout-ms 30000 \
        --num-workers 16
"""

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional


def extract_smtlib(completion: str) -> Optional[str]:
    """Extract SMT-LIB code from a model completion.

    Tries fenced code blocks first (```smtlib, ```smt2, ```smt-lib),
    then generic code blocks containing SMT-LIB keywords,
    then unfenced SMT-LIB content.
    """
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
        smt_keywords = ["(set-logic", "(declare-", "(assert", "(check-sat"]
        if any(kw in code for kw in smt_keywords):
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


def extract_answer_tag(completion: str) -> Optional[str]:
    """Extract answer from <answer>...</answer> tag."""
    if not completion:
        return None
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", completion, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def _normalize_answer(answer: str) -> str:
    """Normalize an answer string for comparison."""
    s = answer.strip().lower()
    # Map common synonyms
    if s in ("yes", "true", "1", "entailed", "valid"):
        return "true"
    if s in ("no", "false", "0", "not entailed", "invalid"):
        return "false"
    if s in ("unknown", "uncertain", "neither", "undetermined"):
        return "unknown"
    return s


def verify_smtlib_program(
    smtlib_code: str,
    expected_answer: str,
    answer_type: str = "entailment",
    timeout_ms: int = 30000,
) -> Dict[str, Any]:
    """Run an SMT-LIB program through Z3 and check against expected answer.

    Args:
        smtlib_code: The SMT-LIB 2.6 program text.
        expected_answer: The expected answer string.
        answer_type: One of "entailment", "binary", "boolean", "assignment",
                     "multiple_choice", "string".
        timeout_ms: Z3 solver timeout in milliseconds.

    Returns:
        Dict with keys: status, z3_result, predicted_answer, correct, error, elapsed_ms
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
            "status": "no_program",
            "z3_result": None,
            "predicted_answer": None,
            "correct": False,
            "error": "Empty SMT-LIB program",
            "elapsed_ms": 0,
        }

    t0 = time.monotonic()

    # Parse
    try:
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        solver.from_string(smtlib_code)
    except z3.Z3Exception as exc:
        return {
            "status": "parse_error",
            "z3_result": None,
            "predicted_answer": None,
            "correct": False,
            "error": str(exc),
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }
    except Exception as exc:
        return {
            "status": "parse_error",
            "z3_result": None,
            "predicted_answer": None,
            "correct": False,
            "error": f"Unexpected parse error: {exc}",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    # Solve
    try:
        result = solver.check()
    except z3.Z3Exception as exc:
        return {
            "status": "solver_error",
            "z3_result": None,
            "predicted_answer": None,
            "correct": False,
            "error": str(exc),
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    z3_result_str = str(result)  # "sat", "unsat", or "unknown"
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    expected_norm = _normalize_answer(expected_answer)

    # --- Interpret result based on answer_type ---

    if answer_type in ("entailment", "binary"):
        # Negation-based encoding: unsat = conclusion entailed (True)
        if z3_result_str == "unsat":
            predicted = "true"
        elif z3_result_str == "sat":
            predicted = "false"
        else:
            predicted = "unknown"
        correct = predicted == expected_norm

    elif answer_type == "boolean":
        # Same logic but expected may be yes/no
        if z3_result_str == "unsat":
            predicted = "true"
        elif z3_result_str == "sat":
            predicted = "false"
        else:
            predicted = "unknown"
        correct = predicted == expected_norm

    elif answer_type == "assignment":
        # Constraint satisfaction: sat means we found a solution
        if z3_result_str == "sat":
            try:
                model = solver.model()
                predicted = str(model)
            except Exception:
                predicted = None
            correct = _compare_assignment(predicted, expected_answer)
        else:
            predicted = None
            correct = False

    elif answer_type == "multiple_choice":
        # For multiple choice: the model should encode each option and check
        # The SMT-LIB result alone can't determine the letter answer;
        # rely on the <answer> tag from the model's generation instead
        predicted = z3_result_str
        correct = False  # Must be checked externally via answer tag

    else:
        predicted = z3_result_str
        correct = False

    return {
        "status": "success",
        "z3_result": z3_result_str,
        "predicted_answer": predicted,
        "correct": correct,
        "error": None,
        "elapsed_ms": elapsed_ms,
    }


def _compare_assignment(model_str: Optional[str], expected_json: str) -> bool:
    """Compare Z3 model output against expected assignment.

    This is a heuristic comparison. For ZebraLogic-style puzzles, the expected
    answer is typically a JSON object mapping variables to values. We check
    if the Z3 model output contains the expected assignments.
    """
    if model_str is None:
        return False
    try:
        expected = json.loads(expected_json)
        if isinstance(expected, dict):
            # Check if each expected key=value appears in model output
            for key, val in expected.items():
                # Z3 model output looks like: [var1 = val1, var2 = val2, ...]
                pattern = rf"{re.escape(str(key))}\s*=\s*{re.escape(str(val))}"
                if not re.search(pattern, model_str):
                    return False
            return True
    except (json.JSONDecodeError, TypeError):
        pass
    return False


def process_record(
    record: Dict[str, Any],
    timeout_ms: int,
) -> Dict[str, Any]:
    """Process a single JSONL record: extract SMT-LIB, verify, augment."""
    smtlib_code = record.get("smtlib_program")
    if smtlib_code is None:
        # Try extracting from completion
        smtlib_code = extract_smtlib(record.get("completion", ""))

    expected_answer = record.get("expected_answer", "")
    answer_type = record.get("answer_type", "entailment")

    if smtlib_code is None:
        verification = {
            "status": "no_program",
            "z3_result": None,
            "predicted_answer": None,
            "correct": False,
            "error": "No SMT-LIB program found in completion",
            "elapsed_ms": 0,
        }
    else:
        verification = verify_smtlib_program(
            smtlib_code, expected_answer, answer_type, timeout_ms
        )

    # Also check the <answer> tag as a fallback
    answer_tag = extract_answer_tag(record.get("completion", ""))

    result = dict(record)
    result["smtlib_program"] = smtlib_code
    result["verification"] = verification
    result["answer_tag"] = answer_tag
    # If Z3 verification is "correct" OR the answer tag matches, count as correct
    if answer_tag and not verification["correct"]:
        tag_norm = _normalize_answer(answer_tag)
        expected_norm = _normalize_answer(expected_answer)
        result["answer_tag_correct"] = tag_norm == expected_norm
    else:
        result["answer_tag_correct"] = False

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify SMT-LIB programs with Z3."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Input JSONL file with generated completions.",
    )
    parser.add_argument(
        "--output-file",
        required=True,
        help="Output JSONL file with verification results.",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=30000,
        help="Z3 solver timeout in milliseconds (default: 30000).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=16,
        help="Number of parallel verification workers (default: 16).",
    )
    args = parser.parse_args()

    # Read input
    records: List[Dict[str, Any]] = []
    with open(args.input_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(
                    f"Warning: skipping malformed JSON on line {line_num}: {exc}",
                    file=sys.stderr,
                )

    print(f"Loaded {len(records)} records from {args.input_file}")

    # Verify in parallel using ProcessPoolExecutor
    results: List[Optional[Dict[str, Any]]] = [None] * len(records)
    t0 = time.monotonic()

    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        future_to_idx = {}
        for idx, record in enumerate(records):
            future = pool.submit(process_record, record, args.timeout_ms)
            future_to_idx[future] = idx

        completed = 0
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as exc:
                results[idx] = dict(records[idx])
                results[idx]["verification"] = {
                    "status": "worker_error",
                    "z3_result": None,
                    "predicted_answer": None,
                    "correct": False,
                    "error": str(exc),
                    "elapsed_ms": 0,
                }
            completed += 1
            if completed % 100 == 0:
                elapsed = time.monotonic() - t0
                print(f"  Verified {completed}/{len(records)} ({elapsed:.1f}s)")

    elapsed_total = time.monotonic() - t0

    # Write output
    with open(args.output_file, "w", encoding="utf-8") as f:
        for result in results:
            if result is not None:
                json.dump(result, f, ensure_ascii=False)
                f.write("\n")

    # Print summary statistics
    stats = {
        "total": len(records),
        "no_program": 0,
        "parse_error": 0,
        "solver_error": 0,
        "success_sat": 0,
        "success_unsat": 0,
        "success_unknown": 0,
        "correct": 0,
        "answer_tag_correct": 0,
    }
    for result in results:
        if result is None:
            continue
        v = result.get("verification", {})
        status = v.get("status", "unknown")
        if status == "no_program":
            stats["no_program"] += 1
        elif status == "parse_error":
            stats["parse_error"] += 1
        elif status == "solver_error":
            stats["solver_error"] += 1
        elif status == "success":
            z3r = v.get("z3_result", "")
            if z3r == "sat":
                stats["success_sat"] += 1
            elif z3r == "unsat":
                stats["success_unsat"] += 1
            else:
                stats["success_unknown"] += 1
        if v.get("correct"):
            stats["correct"] += 1
        if result.get("answer_tag_correct"):
            stats["answer_tag_correct"] += 1

    print(f"\n{'='*60}")
    print(f"Verification Summary ({elapsed_total:.1f}s total)")
    print(f"{'='*60}")
    print(f"  Total records:         {stats['total']}")
    print(f"  No SMT-LIB program:    {stats['no_program']}")
    print(f"  Parse errors:          {stats['parse_error']}")
    print(f"  Solver errors:         {stats['solver_error']}")
    print(f"  Z3 sat:                {stats['success_sat']}")
    print(f"  Z3 unsat:              {stats['success_unsat']}")
    print(f"  Z3 unknown:            {stats['success_unknown']}")
    print(f"  Correct (Z3):          {stats['correct']}")
    print(f"  Correct (answer tag):  {stats['answer_tag_correct']}")
    valid = stats["total"] - stats["no_program"]
    if valid > 0:
        print(f"  Extraction rate:       {valid}/{stats['total']} ({100*valid/stats['total']:.1f}%)")
        z3_decided = stats["success_sat"] + stats["success_unsat"]
        print(f"  Z3 decided rate:       {z3_decided}/{valid} ({100*z3_decided/valid:.1f}%)")
    if stats["total"] > 0:
        print(f"  Accuracy (Z3):         {stats['correct']}/{stats['total']} ({100*stats['correct']/stats['total']:.1f}%)")
    print(f"{'='*60}")
    print(f"Wrote {sum(1 for r in results if r)} records to {args.output_file}")


if __name__ == "__main__":
    main()
