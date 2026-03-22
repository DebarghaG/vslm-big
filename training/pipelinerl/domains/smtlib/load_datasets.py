"""
Dataset loaders for SMT-LIB formal reasoning benchmarks.

Follows the same interface as pipelinerl.domains.math.load_datasets:
  load_datasets(dataset_names, seed) -> List[dict]

Each sample has:
  - "dataset": benchmark name
  - "task": formatted problem text
  - "answer": expected answer string (prefixed with answer_type for RPC)
  - "id": integer index
"""

import json
import logging
import random
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset
from omegaconf import DictConfig, ListConfig, OmegaConf

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Benchmark processors
# ─────────────────────────────────────────────────────────────────────

def process_folio(dataset, dataset_name: str):
    for row in dataset:
        premises = row.get("premises") or row.get("premise", "")
        conclusion = row.get("conclusion", "")
        label = row.get("label", "")
        task = (
            f"Premises:\n{premises}\n\n"
            f"Conclusion: {conclusion}\n\n"
            f"Does the conclusion logically follow from the premises? "
            f"Encode this as an SMT-LIB program to check entailment."
        )
        yield {
            "dataset": dataset_name,
            "task": task,
            "answer": f"entailment:{label}",
        }


def process_proofwriter(dataset, dataset_name: str):
    for row in dataset:
        theory = row.get("theory", "") or row.get("context", "")
        question = row.get("question", "") or row.get("hypothesis", "")
        answer = row.get("answer", "") or row.get("label", "")
        task = (
            f"Theory (facts and rules):\n{theory}\n\n"
            f"Question: {question}\n\n"
            f"Based on the theory, is the question statement true or false? "
            f"Encode the theory and query as an SMT-LIB program."
        )
        yield {
            "dataset": dataset_name,
            "task": task,
            "answer": f"binary:{answer}",
        }


def process_zebralogic(dataset, dataset_name: str):
    for row in dataset:
        puzzle = row.get("puzzle", "") or row.get("input", "")
        solution = row.get("solution", "") or row.get("target", "")
        if isinstance(solution, dict):
            solution = json.dumps(solution)
        task = (
            f"Logic Puzzle:\n{puzzle}\n\n"
            f"Find the assignment that satisfies all constraints. "
            f"Encode the puzzle constraints as an SMT-LIB program and use "
            f"(check-sat) followed by (get-model) to find the solution."
        )
        yield {
            "dataset": dataset_name,
            "task": task,
            "answer": f"assignment:{solution}",
        }


def process_ar_lsat(dataset, dataset_name: str):
    for row in dataset:
        passage = row.get("passage", "") or row.get("context", "")
        question = row.get("question", "")
        options = row.get("options", []) or row.get("choices", [])
        answer = row.get("answer", "") or row.get("label", "")

        options_text = ""
        if isinstance(options, list):
            for i, opt in enumerate(options):
                letter = chr(ord("A") + i)
                if isinstance(opt, dict):
                    opt = opt.get("text", str(opt))
                options_text += f"  ({letter}) {opt}\n"

        task = f"Passage:\n{passage}\n\nQuestion: {question}\n"
        if options_text:
            task += f"\nOptions:\n{options_text}\n"
        task += (
            "Encode the constraints from the passage as an SMT-LIB program. "
            "For each answer option, check which one is consistent with all constraints."
        )
        yield {
            "dataset": dataset_name,
            "task": task,
            "answer": str(answer),
        }


def process_bbeh(dataset, dataset_name: str):
    for row in dataset:
        input_text = row.get("input", "") or row.get("question", "")
        target = row.get("target", "") or row.get("answer", "")
        task = (
            f"Problem:\n{input_text}\n\n"
            f"Encode this logical reasoning problem as an SMT-LIB program "
            f"to determine the answer."
        )
        yield {
            "dataset": dataset_name,
            "task": task,
            "answer": str(target),
        }


def process_hle(dataset, dataset_name: str):
    for row in dataset:
        question = row.get("question", "") or row.get("input", "")
        answer = row.get("answer", "") or row.get("target", "")
        task = (
            f"Question:\n{question}\n\n"
            f"If this question involves logical or mathematical reasoning, "
            f"encode it as an SMT-LIB program. Otherwise, decompose it into "
            f"logical premises and encode the reasoning as SMT-LIB."
        )
        yield {
            "dataset": dataset_name,
            "task": task,
            "answer": str(answer),
        }


def process_strategyqa(dataset, dataset_name: str):
    for row in dataset:
        question = row.get("question", "")
        answer = row.get("answer", "")
        task = (
            f"Question: {question}\n\n"
            f"Decompose this yes/no question into explicit logical premises "
            f"and encode the reasoning chain as an SMT-LIB program to "
            f"determine the answer."
        )
        yield {
            "dataset": dataset_name,
            "task": task,
            "answer": f"boolean:{answer}",
        }


def process_prontoqa(dataset, dataset_name: str):
    for row in dataset:
        context = row.get("context", "") or row.get("theory", "")
        question = row.get("question", "") or row.get("hypothesis", "")
        answer = row.get("answer", "") or row.get("label", "")
        task = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Encode the context as first-order logic assertions and check "
            f"whether the question statement is entailed. Use an SMT-LIB program."
        )
        yield {
            "dataset": dataset_name,
            "task": task,
            "answer": f"binary:{answer}",
        }


# ─────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────

BENCHMARK_PROCESSORS = {
    "folio": {
        "hub_id": "yale-nlp/FOLIO",
        "processor": process_folio,
    },
    "proofwriter": {
        "hub_id": "allenai/proofwriter-dataset-V2020.12.3",
        "config": "depth-5",
        "processor": process_proofwriter,
    },
    "zebralogic": {
        "hub_id": "yuchenlin/ZebraLogic",
        "processor": process_zebralogic,
    },
    "ar_lsat": {
        "hub_id": "dmayhem93/agieval-lsat-ar",
        "processor": process_ar_lsat,
    },
    "bbeh": {
        "hub_id": "google/bbeh",
        "config": "logical_deduction",
        "processor": process_bbeh,
    },
    "hle": {
        "hub_id": "cais/hle",
        "processor": process_hle,
    },
    "strategyqa": {
        "hub_id": "ChilleD/StrategyQA",
        "processor": process_strategyqa,
    },
    "prontoqa": {
        "hub_id": "renma/ProntoQA",
        "processor": process_prontoqa,
    },
}


def add_ids(dataset: list[dict]) -> list[dict]:
    for i, entry in enumerate(dataset):
        entry["id"] = i
    return dataset


# ─────────────────────────────────────────────────────────────────────
# VLSM SFT data (106K context/problem/ground_truth/smt examples)
# ─────────────────────────────────────────────────────────────────────

VLSM_DATA_DIR = "/fs/ess/PAS2271/debargha/VLSM/data"


def load_vlsm_sft_data(
    split: str = "train",
    data_dir: str = VLSM_DATA_DIR,
) -> list[dict]:
    """Load VLSM's synthetic SMT-LIB SFT dataset.

    Maps VLSM format {context, problem, ground_truth, smt} to our
    standard format {dataset, task, answer, id}.

    Falls back gracefully if the data directory doesn't exist.
    """
    import os
    split_file = os.path.join(data_dir, f"{split}.json")
    if not os.path.isfile(split_file):
        logger.warning(f"VLSM data not found at {split_file}, skipping")
        return []

    with open(split_file, "r") as f:
        data = json.load(f)

    samples = []
    for row in data:
        context = row.get("context", "")
        problem = row.get("problem", "")
        ground_truth = row.get("ground_truth", "")
        task = (
            f"Context:\n{context}\n\n"
            f"Problem: {problem}\n\n"
            f"Encode this as an SMT-LIB program to verify the claim."
        )
        # VLSM uses sat=True, unsat=False convention
        samples.append({
            "dataset": "vlsm",
            "task": task,
            "answer": f"entailment:{ground_truth}",
        })

    logger.info(f"Loaded VLSM SFT data ({split}): {len(samples)} samples")
    return add_ids(samples)


def _load_benchmark(name: str, split: str = "train", upsample_factor: int = 0) -> list[dict]:
    """Load a single benchmark by name."""
    if name not in BENCHMARK_PROCESSORS:
        raise ValueError(
            f"Unknown benchmark '{name}'. Available: {list(BENCHMARK_PROCESSORS.keys())}"
        )

    cfg = BENCHMARK_PROCESSORS[name]
    hub_id = cfg["hub_id"]
    processor = cfg["processor"]
    config = cfg.get("config")

    load_args = (hub_id,)
    if config is not None:
        load_args += (config,)

    dataset = load_dataset(*load_args, split=split, trust_remote_code=True)
    samples = [s for s in processor(dataset, name) if s is not None]

    original_size = len(samples)
    if upsample_factor > 1:
        samples *= upsample_factor

    logger.info(
        f"Loading {name} dataset ({hub_id}, split={split}): {len(samples)} samples"
        + (f" (upsampled from {original_size})" if upsample_factor > 1 else "")
    )
    return add_ids(samples)


# ─────────────────────────────────────────────────────────────────────
# Main loader (same interface as math/load_datasets.py)
# ─────────────────────────────────────────────────────────────────────

def load_datasets(
    dataset_names: List[str | Dict[str, Any]] | Dict[str, Any] | str | None,
    seed: int | None = None,
) -> list[dict]:
    """Load SMT-LIB benchmark datasets.

    Accepts the same input format as pipelinerl.domains.math.load_datasets:
      - List of hub_id dicts: [{"hub_id": "yale-nlp/FOLIO", "split": "validation"}]
      - List of string names: ["folio", "proofwriter"]
      - Single string: "folio"

    For hub_id dicts, the hub_id is matched against BENCHMARK_PROCESSORS.
    For string names, they're matched directly against benchmark names.
    """
    if dataset_names is None:
        return []

    if isinstance(dataset_names, (DictConfig, ListConfig)):
        dataset_names = OmegaConf.to_container(dataset_names, resolve=True)

    if isinstance(dataset_names, dict):
        dataset_names = [dataset_names]
    if isinstance(dataset_names, str):
        dataset_names = [dataset_names]
    elif not isinstance(dataset_names, list):
        dataset_names = list(dataset_names)

    all_samples: list[dict] = []

    for dataset_spec in dataset_names:
        if isinstance(dataset_spec, dict):
            hub_id = dataset_spec.get("hub_id", "")
            split = dataset_spec.get("split", "train")
            config = dataset_spec.get("config")
            upsample = dataset_spec.get("upsample_factor", 0)

            # Match hub_id to a known benchmark
            matched_name = None
            for name, cfg in BENCHMARK_PROCESSORS.items():
                if cfg["hub_id"] == hub_id:
                    matched_name = name
                    break

            if matched_name:
                samples = _load_benchmark(matched_name, split=split, upsample_factor=upsample)
                all_samples += samples
            else:
                # Generic hub dataset — load raw and wrap
                load_args = (hub_id,)
                if config is not None:
                    load_args += (config,)
                dataset = load_dataset(*load_args, split=split, trust_remote_code=True)
                samples = [dict(row) for row in dataset]
                for s in samples:
                    s.setdefault("dataset", hub_id)
                logger.info(f"Loading hub dataset {hub_id} split={split}: {len(samples)} samples")
                all_samples += add_ids(samples)

        elif isinstance(dataset_spec, str):
            name = dataset_spec.strip().lower()
            if name == "vlsm":
                samples = load_vlsm_sft_data(split="train")
                all_samples += samples
            elif name in BENCHMARK_PROCESSORS:
                # Known benchmark name
                default_split = "train"
                samples = _load_benchmark(name, split=default_split)
                all_samples += samples
            elif "/" in name:
                # Treat as hub_id
                dataset = load_dataset(name, split="train", trust_remote_code=True)
                samples = [dict(row) for row in dataset]
                for s in samples:
                    s.setdefault("dataset", name)
                logger.info(f"Loading hub dataset {name}: {len(samples)} samples")
                all_samples += add_ids(samples)
            else:
                logger.warning(f"Unknown dataset spec: '{dataset_spec}', skipping.")

    if len(all_samples) == 0:
        raise ValueError("No datasets loaded")

    if seed is not None:
        random.seed(seed)
    random.shuffle(all_samples)

    return all_samples
