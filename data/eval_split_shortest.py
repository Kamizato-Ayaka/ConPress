#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Tuple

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
    rows = []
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


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
# Stats helpers
# =========================
def bump(stats: DefaultDict[str, int], key: str, inc: int = 1) -> None:
    stats[key] += inc


def print_stats_block(title: str, stats: Dict[str, int]) -> None:
    print(f"\n========== {title} ==========")
    for k in sorted(stats.keys()):
        print(f"{k:36s} {stats[k]}")


# =========================
# Reference map
# =========================
def load_reference_map(ref_path: Path) -> Dict[str, List[str]]:
    rows = read_jsonl(ref_path)
    ref_map: Dict[str, List[str]] = {}
    for i, row in enumerate(rows):
        user = get_role_content(row.get("messages"), "user")
        ans = row.get("answer")
        if not isinstance(user, str):
            print(f"[WARN] reference row {i} missing user content")
            continue
        if not isinstance(ans, list) or not all(isinstance(x, str) for x in ans):
            print(f"[WARN] reference row {i} invalid answer field")
            continue
        ref_map[user] = ans
    return ref_map


# =========================
# User packed question split
# =========================
QUESTION_BLOCK_RE = re.compile(
    r"Question\s+(\d+)\s*:\s*(.*?)(?=(?:\n\s*\n)?Question\s+\d+\s*:|\Z)",
    re.DOTALL | re.IGNORECASE,
)

def extract_user_questions(user_text: str) -> List[Tuple[int, str]]:
    blocks = []
    for m in QUESTION_BLOCK_RE.finditer(user_text):
        idx = int(m.group(1))
        content = m.group(2).strip()
        blocks.append((idx, content))
    blocks.sort(key=lambda x: x[0])
    return blocks


# =========================
# Assistant packed split
# =========================
def split_assistant_into_think_and_post(text: str) -> Optional[Tuple[str, str]]:
    m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
    if not m:
        return None
    return m.group(1), m.group(2)


def find_question_positions(text: str) -> Dict[int, int]:
    positions: Dict[int, int] = {}
    # 增加了 (?:\*\*|__|#+\s*)? 来捕获前面可能出现的加粗、斜体或标题井号
    for m in re.finditer(r"(?:\*\*|__|#+\s*)?Question\s+(\d+)\b", text, flags=re.IGNORECASE):
        idx = int(m.group(1))
        if idx not in positions:
            positions[idx] = m.start()  # 现在 start 会定位在 ** 的前面
    return positions


def get_tagged_segment(text: str, qid: int, next_qid: int) -> Optional[str]:
    """
    Strictly use Question i ... Question i+1 for segmentation.
    If either side is missing, return None.
    """
    pos = find_question_positions(text)
    if qid not in pos or next_qid not in pos:
        return None
    start = pos[qid]
    end = pos[next_qid]
    if end <= start:
        return None
    return text[start:end].strip()


# =========================
# Think split / anchor logic
# =========================
ANCHOR_RE = re.compile(r"\b(?:Hmm|Alright|Okay|hmm|alright|okay)\b", flags=re.IGNORECASE)

def split_into_sentences_light(text: str) -> List[Tuple[int, int]]:
    spans = []
    start = 0
    for m in re.finditer(r"[.!?]+", text):
        end = m.end()
        if end > start:
            spans.append((start, end))
        start = end
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def trim_cot_segment(segment: str) -> Optional[str]:
    """
    Keep the original hard constraint:
    - anchor must exist near the beginning
    - returned segment must start from the anchor
    """
    segment = segment.strip()
    if not segment:
        return None

    spans = split_into_sentences_light(segment)
    if not spans:
        return None

    first_two_end = spans[min(4, len(spans) - 1)][1]
    window = segment[:first_two_end]

    m = ANCHOR_RE.search(window)
    if not m:
        return None

    trimmed = segment[m.start():].strip()
    trimmed = re.sub(r"Question\s+\d+\b", "Question", trimmed, flags=re.IGNORECASE)

    # final hard check: anchor must be at the beginning after trim
    if not ANCHOR_RE.match(trimmed):
        return None

    return trimmed if trimmed else None


# =========================
# Boxed extraction
# =========================
def find_matching_brace(text: str, start_idx: int) -> int:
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


def extract_boxed_contents(text: str) -> List[str]:
    results = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        open_idx = m.end() - 1
        close_idx = find_matching_brace(text, open_idx)
        if close_idx != -1:
            results.append(text[open_idx + 1 : close_idx].strip())
    return results


# =========================
# Answer normalization / equivalence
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
# Helpers
# =========================
def build_single_example(user_question: str, cot_segment: str, answer_segment: str) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": user_question},
            {"role": "assistant", "content": f"<think>{cot_segment}</think>{answer_segment.strip()}"},
        ]
    }


def think_len_of_row(row: Dict[str, Any]) -> int:
    assistant = get_role_content(row.get("messages"), "assistant") or ""
    m = re.search(r"<think>(.*?)</think>", assistant, flags=re.DOTALL)
    return len(m.group(1).strip()) if m else 10**18

def uses_fallback_answer(row: Dict[str, Any]) -> bool:
    """判断该行的回答是否使用了 hardcode 的 'The answer is \boxed{...' 格式"""
    assistant = get_role_content(row.get("messages"), "assistant") or ""
    parts = assistant.split("</think>")
    if len(parts) < 2:
        return True  # 没找到 </think> 的当做最差情况处理
    
    post_text = parts[-1].strip()
    # 判断是否以你的 fallback 文本开头
    return post_text.startswith("The answer is \\boxed{")

def has_residual_question_tag(row: Dict[str, Any]) -> bool:
    """检查 </think> 之后的正文中是否还残留 'Question i' 字样"""
    assistant = get_role_content(row.get("messages"), "assistant") or ""
    parts = assistant.split("</think>")
    if len(parts) < 2:
        return False
    
    post_text = parts[-1]
    # 正则搜索是否存在类似 "Question 2" 或 "question 3" 的字眼
    return bool(re.search(r"\bQuestion\s+\d+\b", post_text, flags=re.IGNORECASE))

def choose_answer_segment_for_q(
    post_text: str,
    qid: int,
    next_qid: int,
    pred: str,
    stats: DefaultDict[str, int],
) -> Optional[str]:
    ans_block = get_tagged_segment(post_text, qid, next_qid)
    if ans_block is None:
        bump(stats, "answer_block_missing_use_fallback")
        return f"The answer is \\boxed{{{pred}}}."

    boxed = extract_boxed_contents(ans_block)
    
    if len(boxed) > 1:
        bump(stats, "drop_multiple_boxed_in_answer")
        return None

    if len(boxed) == 1:
        bump(stats, "answer_block_tagged_kept")
        
        # === 修复：更安全的逐行清理逻辑 ===
        lines = ans_block.strip().split('\n')
        if lines and re.search(r"^[\*\s_#]*Question\s+\d+", lines[0], flags=re.IGNORECASE):
            # 如果第一行里面就包含了答案 \boxed，只替换掉开头的标签，不删整行
            if r"\boxed" in lines[0]:
                lines[0] = re.sub(r"^[\*\s_#]*Question\s+\d+[\*\s_#:\.]*", "", lines[0], flags=re.IGNORECASE)
            else:
                # 否则说明这一行只是标题，直接整行删掉
                lines.pop(0)
                
        cleaned_ans = "\n".join(lines).strip()
        
        # 防御性编程：如果清理完空了，或者不小心把 boxed 弄丢了，就用备用方案
        if not cleaned_ans or r"\boxed" not in cleaned_ans:
            bump(stats, "answer_block_accidentally_emptied_use_fallback")
            return f"The answer is \\boxed{{{pred}}}."
            
        return cleaned_ans
        # ==================================

    # 如果 len(boxed) == 0
    bump(stats, "answer_block_no_boxed_use_fallback")
    return f"The answer is \\boxed{{{pred}}}."
    
# =========================
# Core split logic
# =========================
def process_one_packed_sample(
    packed_user: str,
    packed_assistant: str,
    gold_answers: List[str],
    evaluator: Optional[Any],
    stats: DefaultDict[str, int],
) -> List[Tuple[Dict[str, Any], bool]]:
    """
    Return list of (single_example, is_correct) for positions 1..n-1.
    Last position is ignored.
    """
    out: List[Tuple[Dict[str, Any], bool]] = []
    bump(stats, "process_entered")

    user_questions = extract_user_questions(packed_user)
    if not user_questions:
        bump(stats, "drop_no_user_questions")
        return out

    think_post = split_assistant_into_think_and_post(packed_assistant)
    if think_post is None:
        bump(stats, "drop_no_think_post")
        return out
    think_text, post_text = think_post

    all_boxed_post = extract_boxed_contents(post_text)
    if not all_boxed_post:
        bump(stats, "drop_no_boxed_post")
        return out

    bump(stats, "sum_user_questions", len(user_questions))
    bump(stats, "sum_gold_answers", len(gold_answers))
    bump(stats, "sum_post_boxed", len(all_boxed_post))

    n = min(len(user_questions), len(gold_answers), len(all_boxed_post))
    bump(stats, "sum_effective_n", n)

    if n < 2:
        bump(stats, "drop_n_lt_2")
        return out

    user_q_map = {idx: q for idx, q in user_questions}

    # only use first n-1 positions
    candidate_positions = max(0, n - 1)
    bump(stats, "sum_candidate_positions_before_filter", candidate_positions)

    for qid in range(1, n):
        next_qid = qid + 1
        bump(stats, "loop_positions_total")

        if qid not in user_q_map:
            bump(stats, "drop_qid_not_in_user_q_map")
            continue

        cot_block = get_tagged_segment(think_text, qid, next_qid)
        if cot_block is None:
            bump(stats, "drop_no_cot_block_by_qi_qi1")
            continue

        bump(stats, "pass_cot_block_by_qi_qi1")

        cot_trimmed = trim_cot_segment(cot_block)
        if cot_trimmed is None:
            bump(stats, "drop_trim_cot_no_anchor")
            continue

        bump(stats, "pass_trim_cot_anchor_ok")

        pred = all_boxed_post[qid - 1]
        gold = gold_answers[qid - 1]
        correct = is_correct(pred, gold, evaluator)

        answer_segment = choose_answer_segment_for_q(
            post_text=post_text,
            qid=qid,
            next_qid=next_qid,
            pred=pred,
            stats=stats,
        )

        # === 新增判断：如果返回 None，说明触发了多 boxed 过滤，直接丢弃该题 ===
        if answer_segment is None:
            continue
        # ======================================================================

        single_ex = build_single_example(
            user_question=user_q_map[qid],
            cot_segment=cot_trimmed,
            answer_segment=answer_segment,
        )
        out.append((single_ex, correct))
        bump(stats, "pass_split_candidates_final")

        if correct:
            bump(stats, "pass_correct_split")
        else:
            bump(stats, "pass_incorrect_split")

    return out


# =========================
# Main
# =========================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_dir", type=str, default="sample_output")
    parser.add_argument("--ref_path", type=str, default="data/conpress-n3.jsonl")
    parser.add_argument("--output_path", type=str, default="data/conpress_split_shortest.jsonl")
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    ref_path = Path(args.ref_path)
    output_path = Path(args.output_path)

    if not sample_dir.exists():
        raise FileNotFoundError(f"sample_dir not found: {sample_dir}")
    if not ref_path.exists():
        raise FileNotFoundError(f"ref_path not found: {ref_path}")

    evaluator = None
    if HAS_MATH_EVALUATOR:
        try:
            evaluator = MATHEvaluator()
            print("[INFO] OpenCompass MATHEvaluator loaded.")
        except Exception as e:
            print(f"[WARN] MATHEvaluator init failed: {e}")
            evaluator = None
    else:
        print("[INFO] MATHEvaluator unavailable. Using string/numeric check only.")

    ref_map = load_reference_map(ref_path)
    sample_files = sorted(sample_dir.glob("*.jsonl"))

    print(f"[INFO] loaded reference prompts: {len(ref_map)}")
    print(f"[INFO] found sample files: {len(sample_files)}")

    total_packed_samples = 0
    total_split_candidates = 0
    total_correct_splits = 0

    main_stats: DefaultDict[str, int] = defaultdict(int)
    process_stats: DefaultDict[str, int] = defaultdict(int)

    correct_single_rows: List[Dict[str, Any]] = []

    for fp in sample_files:
        rows = read_jsonl(fp)
        print(f"[INFO] reading {fp.name}: {len(rows)} rows")

        for row in rows:
            total_packed_samples += 1
            bump(main_stats, "rows_seen")

            packed_user = get_role_content(row.get("messages"), "user")
            packed_assistant = get_role_content(row.get("messages"), "assistant")
            if not isinstance(packed_user, str) or not isinstance(packed_assistant, str):
                bump(main_stats, "drop_bad_messages")
                continue

            bump(main_stats, "pass_has_user_and_assistant")

            gold_answers = ref_map.get(packed_user)
            if gold_answers is None:
                bump(main_stats, "drop_missing_ref_map")
                continue

            bump(main_stats, "pass_ref_map_hit")

            split_results = process_one_packed_sample(
                packed_user=packed_user,
                packed_assistant=packed_assistant,
                gold_answers=gold_answers,
                evaluator=evaluator,
                stats=process_stats,
            )

            total_split_candidates += len(split_results)
            bump(main_stats, "sum_split_results", len(split_results))

            for single_row, correct in split_results:
                if correct:
                    total_correct_splits += 1
                    correct_single_rows.append(single_row)

    # keep shortest think for each single-question user, prioritizing clean and natural answers
    dedup_stats: DefaultDict[str, int] = defaultdict(int)
    best_by_user: Dict[str, Dict[str, Any]] = {}
    
    for row in correct_single_rows:
        user = get_role_content(row.get("messages"), "user")
        if not isinstance(user, str):
            bump(dedup_stats, "drop_no_user_in_correct_rows")
            continue

        bump(dedup_stats, "correct_rows_seen")

        old = best_by_user.get(user)
        if old is None:
            best_by_user[user] = row
            bump(dedup_stats, "dedup_first_keep")
        else:
            # 提取各项特征
            row_is_dirty = has_residual_question_tag(row)
            old_is_dirty = has_residual_question_tag(old)

            row_is_fallback = uses_fallback_answer(row)
            old_is_fallback = uses_fallback_answer(old)

            # 优先级 1：纯净度 -> 干净的优先于有残留 "Question i" 的
            if old_is_dirty and not row_is_dirty:
                best_by_user[user] = row
                bump(dedup_stats, "dedup_replace_dirty_with_clean")
                continue
            elif not old_is_dirty and row_is_dirty:
                bump(dedup_stats, "dedup_drop_dirty_keep_clean")
                continue
            
            # 优先级 2：原生性 -> 原生回答优先于 Fallback 凑数的
            if old_is_fallback and not row_is_fallback:
                best_by_user[user] = row
                bump(dedup_stats, "dedup_replace_fallback_with_natural")
                continue
            elif not old_is_fallback and row_is_fallback:
                bump(dedup_stats, "dedup_drop_fallback_keep_natural")
                continue
            
            # 优先级 3：长度 -> 同等条件下，选 think 过程更短的
            if think_len_of_row(row) < think_len_of_row(old):
                best_by_user[user] = row
                bump(dedup_stats, "dedup_replace_with_shorter")
            else:
                bump(dedup_stats, "dedup_drop_longer_or_equal")

    final_rows = list(best_by_user.values())
    final_rows.sort(key=lambda x: get_role_content(x.get("messages"), "user") or "")

    # === 新增：终极大扫除，把所有残存的 Question i 变成 Question ===
    for row in final_rows:
        messages = row.get("messages", [])
        for msg in messages:
            if msg.get("role") == "assistant":
                content = msg.get("content", "")
                if content:
                    # 把类似 "Question 2" 替换为 "Question"
                    cleaned_content = re.sub(r"\bQuestion\s+\d+\b", "Question", content, flags=re.IGNORECASE)
                    msg["content"] = cleaned_content
    # =================================================================

    write_jsonl(output_path, final_rows)

    print("\n========== SUMMARY ==========")
    print(f"total packed samples:         {total_packed_samples}")
    print(f"total split candidates:       {total_split_candidates}")
    print(f"total correct single splits:  {total_correct_splits}")
    print(f"final shortest rows kept:     {len(final_rows)}")
    print(f"output:                       {output_path}")

    print_stats_block("MAIN STAGE", dict(main_stats))
    print_stats_block("PROCESS STAGE", dict(process_stats))
    print_stats_block("DEDUP STAGE", dict(dedup_stats))


if __name__ == "__main__":
    main()