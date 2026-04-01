#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download math benchmarks and save them as:
  ./math500/test.jsonl
  ./aime25/test.jsonl

Each jsonl line contains only:
  {"problem": ..., "answer": ...}

Verified sources:
- math500: HuggingFaceH4/MATH-500
- aime25 : MathArena/aime_2025

Usage:
  python download_math_benches.py

Dependencies:
  pip install datasets
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Dict, Any, Optional

from datasets import load_dataset


def ensure_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def write_jsonl(records: Iterable[Dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    print(f"[saved] {out_path} ({count} samples)")


def normalize_record(problem: Any, answer: Any) -> Dict[str, str]:
    p = ensure_str(problem)
    a = ensure_str(answer)

    if not p:
        raise ValueError("Empty problem encountered.")
    if not a:
        raise ValueError(f"Empty answer encountered for problem: {p[:120]}")

    return {
        "problem": p,
        "answer": a,
    }


def try_load_split(dataset_name: str, preferred_splits: list[str]) -> tuple[Any, str]:
    """
    Try loading dataset with a preferred split order.
    Returns: (dataset_split, split_name)
    """
    last_err: Optional[Exception] = None

    for split in preferred_splits:
        try:
            ds = load_dataset(dataset_name, split=split)
            return ds, split
        except Exception as e:
            last_err = e

    # try to inspect available splits if direct split loading failed
    try:
        ds_dict = load_dataset(dataset_name)
        for split in preferred_splits:
            if split in ds_dict:
                return ds_dict[split], split
        # fallback to first available split
        first_split = next(iter(ds_dict.keys()))
        return ds_dict[first_split], first_split
    except Exception as e:
        last_err = e

    raise RuntimeError(f"Failed to load dataset {dataset_name}: {last_err}")


def export_math500() -> None:
    """
    Source:
      HuggingFaceH4/MATH-500

    Expected fields:
      problem, solution, answer, subject, level, unique_id
    We only keep problem and final answer.
    """
    dataset_name = "HuggingFaceH4/MATH-500"
    ds, used_split = try_load_split(dataset_name, ["test", "train", "validation"])

    print(f"[load] {dataset_name} split={used_split}, rows={len(ds)}")

    records = []
    for ex in ds:
        problem = ex.get("problem")
        answer = ex.get("answer")  # final answer, not solution
        records.append(normalize_record(problem, answer))

    out_path = Path("math500") / "test.jsonl"
    write_jsonl(records, out_path)


def export_aime25() -> None:
    """
    Source:
      MathArena/aime_2025

    Expected fields:
      problem_idx, problem, answer, ...
    We only keep problem and answer.
    """
    dataset_name = "MathArena/aime_2025"
    ds, used_split = try_load_split(dataset_name, ["train", "test", "validation"])

    print(f"[load] {dataset_name} split={used_split}, rows={len(ds)}")

    records = []
    for ex in ds:
        problem = ex.get("problem")
        answer = ex.get("answer")
        records.append(normalize_record(problem, answer))

    out_path = Path("aime25") / "test.jsonl"
    write_jsonl(records, out_path)


def main() -> None:
    export_math500()
    export_aime25()
    print("\nDone.")


if __name__ == "__main__":
    main()