#!/usr/bin/env python3
"""Prepare MATH/LIMO/AIME datasets into ShareGPT format and ConPress n=3 prompts."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:
    from datasets import Dataset, load_dataset
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: `datasets`. Please install with `pip install datasets`."
    ) from exc


DATASET_SPECS = {
    "math": {
        "candidates": [
            ("hendrycks/competition_math", "train"),
            ("math", "train"),
        ],
        "question_fields": ["problem", "question", "prompt"],
        "answer_fields": ["answer", "final_answer", "short_answer"],
        "solution_fields": ["solution"],
    },
    "limo": {
        "candidates": [
            ("GAIR/LIMO", "train"),
            ("limo", "train"),
        ],
        "question_fields": ["question", "problem", "instruction", "prompt"],
        "answer_fields": ["answer", "final_answer", "short_answer"],
        "solution_fields": ["solution", "response"],
    },
    "aime_1983_2024": {
        "candidates": [
            ("di-zhang-fdu/AIME_1983_2024", "train"),
        ],
        "question_fields": ["question", "problem", "prompt"],
        "answer_fields": ["answer", "final_answer", "short_answer"],
        "solution_fields": ["solution"],
    },
}


BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def load_with_fallback(candidates: List[tuple[str, str]]) -> Dataset:
    last_error: Optional[Exception] = None
    for dataset_name, split_name in candidates:
        try:
            return load_dataset(dataset_name, split=split_name)
        except Exception as exc:  # pragma: no cover
            last_error = exc
    raise RuntimeError(f"Failed to load dataset candidates: {candidates}. Last error: {last_error}")


def first_nonempty(example: Dict[str, Any], fields: Iterable[str]) -> Optional[str]:
    for field in fields:
        if field in example and example[field] is not None:
            value = str(example[field]).strip()
            if value:
                return value
    return None


def extract_final_answer_from_solution(solution: str) -> Optional[str]:
    matches = BOXED_RE.findall(solution)
    if matches:
        return matches[-1].strip()
    lines = [line.strip() for line in solution.splitlines() if line.strip()]
    if not lines:
        return None
    tail = lines[-1]
    tail = re.sub(r"^(therefore|thus|so|answer)[:\s]+", "", tail, flags=re.IGNORECASE)
    return tail.strip() or None


def to_sharegpt_rows(dataset_key: str, split: Dataset) -> List[Dict[str, Any]]:
    spec = DATASET_SPECS[dataset_key]
    rows: List[Dict[str, Any]] = []

    for idx, ex in enumerate(split):
        question = first_nonempty(ex, spec["question_fields"])
        answer = first_nonempty(ex, spec["answer_fields"])

        if answer is None:
            solution = first_nonempty(ex, spec["solution_fields"])
            if solution is not None:
                answer = extract_final_answer_from_solution(solution)

        if not question or not answer:
            continue

        rows.append(
            {
                "id": f"{dataset_key}_{idx}",
                "source_dataset": dataset_key,
                "conversations": [
                    {"from": "human", "value": question},
                    {"from": "gpt", "value": answer},
                ],
                "answer": answer,
            }
        )

    return rows


def save_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_conpress_n3(rows: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    shuffled = rows.copy()
    random.Random(seed).shuffle(shuffled)

    out: List[Dict[str, Any]] = []
    group_size = 3
    for i in range(0, len(shuffled) - group_size + 1, group_size):
        group = shuffled[i : i + group_size]
        questions = [item["conversations"][0]["value"] for item in group]
        prompt = "\n\n".join(
            [f"Question {j}: {q}" for j, q in enumerate(questions, start=1)]
        )

        out.append(
            {
                "id": f"conpress_n3_{i // group_size}",
                "prompt": prompt,
                "questions": questions,
                "answers": [item["answer"] for item in group],
                "sources": [item["source_dataset"] for item in group],
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    all_rows: List[Dict[str, Any]] = []

    for dataset_key in ["math", "limo", "aime_1983_2024"]:
        split = load_with_fallback(DATASET_SPECS[dataset_key]["candidates"])
        rows = to_sharegpt_rows(dataset_key, split)
        dataset_file = args.output_dir / f"{dataset_key}-sharegpt.jsonl"
        save_jsonl(dataset_file, rows)
        print(f"Saved {len(rows)} rows to {dataset_file}")
        all_rows.extend(rows)

    merged_path = args.output_dir / "all-sharegpt.jsonl"
    save_jsonl(merged_path, all_rows)
    print(f"Saved {len(all_rows)} rows to {merged_path}")

    conpress_rows = make_conpress_n3(all_rows, seed=args.seed)
    conpress_path = args.output_dir / "conpress-n3.jsonl"
    save_jsonl(conpress_path, conpress_rows)
    print(f"Saved {len(conpress_rows)} rows to {conpress_path}")


if __name__ == "__main__":
    main()
