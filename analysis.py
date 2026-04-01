#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze sampling metrics for packed multi-question outputs.

Assumptions:
- sample_output/*.jsonl contains rows like:
    {
      "messages": [
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
      ]
    }

- data/conpress-n3.jsonl contains rows like:
    {
      "messages": [...],
      "answer": ["ans1", "ans2", "ans3"]
    }

Logic:
1. Map user content -> answer list from data/conpress-n3.jsonl
2. For each sample:
   - if assistant content lacks </think>, reject from checking
   - take content after </think>
   - robustly extract all \\boxed{...}
   - only when number of boxed answers == number of gold answers, do checking
3. Metrics:
   - sample-level valid rate
   - sample-level boxed-count-match rate
   - per-question accept rate
   - per-question coverage over full reference set
   - per-question coverage over sampled valid groups
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Optional OpenCompass evaluator
try:
    from opencompass.datasets.math import MATHEvaluator
    HAS_MATH_EVALUATOR = True
except Exception:
    MATHEvaluator = None
    HAS_MATH_EVALUATOR = False


# =========================
# IO
# =========================
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                print(f"[WARN] Failed to parse {path} line {line_no}: {e}")
    return rows


def get_role_content(messages: Any, role: str) -> Optional[str]:
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == role:
            content = msg.get("content")
            if isinstance(content, str):
                return content
    return None


# =========================
# Robust boxed extraction
# =========================
def find_matching_brace(text: str, start_idx: int) -> int:
    """Return matching brace index for text[start_idx] == '{'."""
    if start_idx < 0 or start_idx >= len(text) or text[start_idx] != "{":
        return -1
    depth = 0
    for i in range(start_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_after_think(text: str) -> Optional[str]:
    if "</think>" not in text:
        return None
    return text.split("</think>", 1)[1]


def extract_boxed_contents(text: str) -> List[str]:
    results: List[str] = []
    pattern = r"\\boxed\s*\{"
    for m in re.finditer(pattern, text):
        open_idx = m.end() - 1
        close_idx = find_matching_brace(text, open_idx)
        if close_idx != -1:
            results.append(text[open_idx + 1 : close_idx].strip())
    return results


# =========================
# Normalization / equivalence
# =========================
def strip_outer_braces(s: str) -> str:
    s = s.strip()
    while len(s) >= 2 and s[0] == "{" and s[-1] == "}":
        end = find_matching_brace(s, 0)
        if end == len(s) - 1:
            s = s[1:-1].strip()
        else:
            break
    return s


def normalize_text(s: str) -> str:
    s = s.strip()
    s = strip_outer_braces(s)

    s = s.replace("\\left", "")
    s = s.replace("\\right", "")
    s = s.replace("\\!", "")
    s = s.replace("\\,", "")
    s = s.replace("\\:", "")
    s = s.replace("\\;", "")
    s = s.replace("\\quad", "")
    s = s.replace("\\qquad", "")
    s = s.replace("$", "")
    s = s.replace("\n", " ")

    s = re.sub(r"^\\text\{(.+)\}$", r"\1", s)
    s = re.sub(r"^\\mathrm\{(.+)\}$", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s


def latex_frac_to_plain(s: str) -> str:
    s = s.strip()
    while True:
        m = re.search(r"\\frac\s*\{", s)
        if not m:
            break

        frac_start = m.start()
        num_open = m.end() - 1
        num_close = find_matching_brace(s, num_open)
        if num_close == -1:
            break

        j = num_close + 1
        while j < len(s) and s[j].isspace():
            j += 1
        if j >= len(s) or s[j] != "{":
            break

        den_open = j
        den_close = find_matching_brace(s, den_open)
        if den_close == -1:
            break

        numerator = s[num_open + 1 : num_close]
        denominator = s[den_open + 1 : den_close]
        replacement = f"(({numerator})/({denominator}))"
        s = s[:frac_start] + replacement + s[den_close + 1 :]

    return s


def safe_eval_number(expr: str) -> Optional[float]:
    expr = normalize_text(expr)
    expr = latex_frac_to_plain(expr)
    expr = expr.replace("^", "**")
    expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"math.sqrt(\1)", expr)
    expr = re.sub(r"(?<=\d),(?=\d)", "", expr)

    allowed_names = {
        "pi": math.pi,
        "math": math,
        "sqrt": math.sqrt,
    }

    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return None

    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Num,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Load,
        ast.Call,
        ast.Name,
        ast.Attribute,
    )

    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            return None
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in {"sqrt"}:
                    return None
            elif isinstance(node.func, ast.Attribute):
                if not (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "math"
                    and node.func.attr == "sqrt"
                ):
                    return None
            else:
                return None
        if isinstance(node, ast.Name):
            if node.id not in allowed_names:
                return None

    try:
        value = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, allowed_names)
    except Exception:
        return None

    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def numeric_equal(pred: str, gold: str, tol: float = 1e-9) -> bool:
    p = safe_eval_number(pred)
    g = safe_eval_number(gold)
    if p is None or g is None:
        return False
    return abs(p - g) <= tol * max(1.0, abs(p), abs(g))


def is_correct(pred: str, gold: str, evaluator: Optional[Any]) -> bool:
    if normalize_text(pred) == normalize_text(gold):
        return True
    if numeric_equal(pred, gold):
        return True
    if evaluator is not None:
        try:
            return bool(evaluator.is_equiv(pred, gold))
        except Exception:
            return False
    return False


# =========================
# Reference loading
# =========================
def load_reference_map(ref_path: Path) -> Dict[str, List[str]]:
    ref_rows = read_jsonl(ref_path)
    ref_map: Dict[str, List[str]] = {}

    for i, row in enumerate(ref_rows):
        user = get_role_content(row.get("messages"), "user")
        answers = row.get("answer")

        if not isinstance(user, str):
            print(f"[WARN] reference row {i} missing user content, skipped.")
            continue
        if not isinstance(answers, list) or not all(isinstance(x, str) for x in answers):
            print(f"[WARN] reference row {i} invalid answer field, skipped.")
            continue

        ref_map[user] = answers

    return ref_map


# =========================
# Main
# =========================
def main() -> None:
    sample_dir = Path("sample_output")
    ref_path = Path("data/conpress-n3.jsonl")

    if not sample_dir.exists():
        raise FileNotFoundError(f"sample dir not found: {sample_dir}")
    if not ref_path.exists():
        raise FileNotFoundError(f"reference file not found: {ref_path}")

    evaluator = None
    if HAS_MATH_EVALUATOR:
        try:
            evaluator = MATHEvaluator()
            print("[INFO] OpenCompass MATHEvaluator loaded.")
        except Exception as e:
            print(f"[WARN] MATHEvaluator init failed: {e}")
            evaluator = None
    else:
        print("[INFO] OpenCompass MATHEvaluator not available. Using string/numeric check only.")

    ref_map = load_reference_map(ref_path)
    print(f"[INFO] Loaded {len(ref_map)} reference prompts from {ref_path}")

    sample_files = sorted(sample_dir.glob("*.jsonl"))
    print(f"[INFO] Found {len(sample_files)} jsonl files in {sample_dir}")

    # sample-level counters
    total_samples = 0
    user_found_samples = 0
    has_think_samples = 0
    boxed_count_match_samples = 0

    # sub-question accept counters
    total_checked_subquestions = 0
    accepted_subquestions = 0

    # group/user -> multiple trials -> per-position correctness
    group_position_results: Dict[str, List[List[bool]]] = defaultdict(list)

    for path in sample_files:
        rows = read_jsonl(path)
        print(f"[INFO] Reading {path.name}: {len(rows)} rows")

        for row in rows:
            total_samples += 1

            user = get_role_content(row.get("messages"), "user")
            assistant = get_role_content(row.get("messages"), "assistant")

            if not isinstance(user, str) or not isinstance(assistant, str):
                continue

            answers = ref_map.get(user)
            if answers is None:
                continue
            user_found_samples += 1

            post_think = extract_after_think(assistant)
            if post_think is None:
                continue
            has_think_samples += 1

            boxed = extract_boxed_contents(post_think)
            if len(boxed) != len(answers):
                continue
            boxed_count_match_samples += 1

            per_pos_correct = [is_correct(pred, gold, evaluator) for pred, gold in zip(boxed, answers)]
            group_position_results[user].append(per_pos_correct)

            total_checked_subquestions += len(per_pos_correct)
            accepted_subquestions += sum(per_pos_correct)

    # coverage
    # For each group/user, each position is covered if any trial got that position correct.
    total_valid_groups = len(group_position_results)
    sampled_total_subquestions = 0
    covered_subquestions = 0

    for user, all_trials in group_position_results.items():
        num_questions = len(ref_map[user])
        sampled_total_subquestions += num_questions

        for pos in range(num_questions):
            covered = any((len(trial) > pos and trial[pos]) for trial in all_trials)
            covered_subquestions += int(covered)

    total_ref_groups = len(ref_map)
    total_ref_subquestions = sum(len(v) for v in ref_map.values())

    # rates
    rate_user_found = user_found_samples / total_samples if total_samples else 0.0
    rate_has_think = has_think_samples / total_samples if total_samples else 0.0
    rate_boxed_match = boxed_count_match_samples / total_samples if total_samples else 0.0
    rate_subq_accept = accepted_subquestions / total_checked_subquestions if total_checked_subquestions else 0.0
    sampled_group_subq_coverage = covered_subquestions / sampled_total_subquestions if sampled_total_subquestions else 0.0
    global_subq_coverage = covered_subquestions / total_ref_subquestions if total_ref_subquestions else 0.0

    print("\n========== SAMPLE-LEVEL ==========")
    print(f"Total samples:                         {total_samples}")
    print(f"User found in reference:               {user_found_samples} ({rate_user_found:.4%})")
    print(f"Has </think>:                          {has_think_samples} ({rate_has_think:.4%})")
    print(f"Boxed count match:                     {boxed_count_match_samples} ({rate_boxed_match:.4%})")

    print("\n========== PER-QUESTION ACCEPTANCE ==========")
    print(f"Total checked subquestions:            {total_checked_subquestions}")
    print(f"Accepted subquestions:                 {accepted_subquestions} ({rate_subq_accept:.4%})")

    print("\n========== PER-QUESTION COVERAGE ==========")
    print(f"Valid sampled groups:                  {total_valid_groups}")
    print(f"Covered subquestions:                  {covered_subquestions}")
    print(f"Total subquestions in sampled groups:  {sampled_total_subquestions}")
    print(f"Coverage over sampled groups:          {sampled_group_subq_coverage:.4%}")

    print("\n========== GLOBAL COVERAGE ==========")
    print(f"Total reference groups:                {total_ref_groups}")
    print(f"Total reference subquestions:          {total_ref_subquestions}")
    print(f"Global coverage over full reference:   {global_subq_coverage:.4%}")


if __name__ == "__main__":
    main()