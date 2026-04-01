import os
import json
import re
import glob
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from transformers import AutoTokenizer

# 禁用 Tokenizer 的多线程，防止与 Python 多进程死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

global_tokenizer = None

def init_worker():
    """子进程初始化：全局只加载一次 Tokenizer"""
    global global_tokenizer
    global_tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")

# ---------------------------------------------------------
# 1. 答案提取与校验工具
# ---------------------------------------------------------

def extract_all_boxed(text):
    """提取文本中所有的 \\boxed{} 里的内容，支持嵌套的 {}"""
    results = []
    idx = 0
    while True:
        idx = text.find("\\boxed{", idx)
        if idx == -1:
            break
        count = 0
        start = idx + 7
        found = False
        for i in range(start, len(text)):
            if text[i] == '{':
                count += 1
            elif text[i] == '}':
                if count == 0:
                    results.append(text[start:i])
                    idx = i + 1
                    found = True
                    break
                count -= 1
        if not found:
            break
    return results

def is_math_equiv(pred, gold):
    """校验答案：先数值等价，失败再尝试 opencompass 兜底"""
    if pred is None or gold is None: return False
    pred_str, gold_str = str(pred).strip(), str(gold).strip()
    if pred_str == gold_str: return True
    try:
        if abs(float(pred_str) - float(gold_str)) < 1e-5: return True
    except Exception: pass
    try:
        from opencompass.datasets.math import math_equal
        return math_equal(pred_str, gold_str)
    except ImportError: pass
    return False

# ---------------------------------------------------------
# 2. 核心工作函数 (在各个子进程中独立运行)
# ---------------------------------------------------------

def process_single_dataset(task_info):
    model_name = task_info['model_name']
    dataset_name = task_info['dataset_name']
    file_path = task_info['file_path']
    is_packed = task_info['is_packed']
    is_aux = task_info['is_aux']
    pack_n = task_info['pack_n']
    
    tokenizer = global_tokenizer
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = [json.loads(line) for line in f if line.strip()]
    except Exception as e:
        return {"error": f"读取失败: {str(e)}"}
            
    if not lines: return None

    # ------------- 标准数据集处理 -------------
    if not is_packed:
        pass1_list, avg_k_list, k_counts = [], [], []
        token_all, token_cor, token_incor = [], [], []
        
        for item in lines:
            responses = item.get("code", [])
            scores = item.get("score", [])
            if not responses or not scores: continue
            
            k_counts.append(len(responses))
            tokens_counts = [len(tokenizer.encode(r)) for r in responses]
            token_all.extend(tokens_counts)
            
            for t_count, is_correct in zip(tokens_counts, scores):
                if is_correct: token_cor.append(t_count)
                else: token_incor.append(t_count)
                    
            pass1_list.append(1 if scores[0] else 0)
            avg_k_list.append(sum(scores) / len(scores))
            
        has_multi = max(k_counts) > 1 if k_counts else False
        
        return {
            "Dataset": dataset_name, "Model": model_name, "Type": "Standard",
            "Pass@1": np.mean(pass1_list) * 100 if pass1_list else 0.0,
            "Avg@K": np.mean(avg_k_list) * 100 if has_multi else "--",
            "Avg Token": np.mean(token_all) if token_all else 0.0,
            "Avg Cor Token": np.mean(token_cor) if token_cor else 0.0,
            "Avg Incor Token": np.mean(token_incor) if token_incor else 0.0
        }
        
    # ------------- 打包数据集处理 (真实 / 辅助) -------------
    else:
        pass1_correct, pass1_total = 0, 0
        avgk_correct, avgk_total = 0, 0
        token_all_packed = []
        k_counts = []
        
        for item in lines:
            responses = item.get("code", [])
            gold_answers = item.get("answer", []) 
            if not responses: continue
            
            k_counts.append(len(responses))
            
            for idx, resp in enumerate(responses):
                t_count = len(tokenizer.encode(resp))
                pred_answers = extract_all_boxed(resp)
                
                # ---------------- 辅助逻辑 (Aux) ----------------
                if is_aux:
                    token_all_packed.append(t_count) # Token 不均摊
                    
                    correct = 0
                    # 仅检验第一个位置（真实问题）
                    if len(pred_answers) > 0 and len(gold_answers) > 0:
                        if is_math_equiv(pred_answers[0], gold_answers[0]):
                            correct = 1
                            
                    avgk_correct += correct
                    avgk_total += 1
                    
                    if idx == 0: # 仅第一次采样计入 Pass@1
                        pass1_correct += correct
                        pass1_total += 1
                        
                # ---------------- 真实打包 (Packed Real) ----------------
                else:
                    token_all_packed.append(t_count / pack_n) # Token 均摊
                    
                    eval_len = min(len(pred_answers), len(gold_answers), pack_n)
                    correct_in_resp = sum(1 for i in range(eval_len) if is_math_equiv(pred_answers[i], gold_answers[i]))
                    
                    avgk_correct += correct_in_resp
                    avgk_total += pack_n
                    
                    if idx == 0: # 仅第一次采样计入 Pass@1
                        pass1_correct += correct_in_resp
                        pass1_total += pack_n
                        
        has_multi = max(k_counts) > 1 if k_counts else False
        pass1_acc = (pass1_correct / pass1_total) * 100 if pass1_total > 0 else 0.0
        avgk_acc = (avgk_correct / avgk_total) * 100 if avgk_total > 0 else 0.0
        
        return {
            "Dataset": dataset_name, 
            "Model": model_name, 
            "Type": f"Aux-N{pack_n}" if is_aux else f"Packed-N{pack_n}",
            "Pass@1": pass1_acc, 
            "Avg@K": avgk_acc if has_multi else "--",  
            "Avg Token": np.mean(token_all_packed) if token_all_packed else 0.0,
            "Avg Cor Token": "-", 
            "Avg Incor Token": "-"
        }

# ---------------------------------------------------------
# 3. 主流程：任务分发与结果收集
# ---------------------------------------------------------

def main():
    base_dir = "."
    model_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(d) and not d.startswith('.')]
    tasks = []

    for model_name in model_dirs:
        model_path = os.path.join(base_dir, model_name)
        dataset_dirs = [d for d in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, d))]
        
        for dataset_name in dataset_dirs:
            dataset_path = os.path.join(model_path, dataset_name)
            # 穿透查找 jsonl
            jsonl_files = glob.glob(os.path.join(dataset_path, "**", "*.jsonl"), recursive=True)
            if not jsonl_files: continue
                
            match_n = re.search(r'-N(\d+)', dataset_name)
            is_packed = bool(match_n)
            is_aux = '-aux' in dataset_name
            
            tasks.append({
                'model_name': model_name, 'dataset_name': dataset_name,
                'file_path': jsonl_files[0], 'is_packed': is_packed,
                'is_aux': is_aux, 'pack_n': int(match_n.group(1)) if is_packed else 1
            })

    if not tasks:
        print("⚠️ 未找到任何有效的 .jsonl 数据文件，请检查目录结构。")
        return

    print(f"🚀 共扫描到 {len(tasks)} 个评测任务，开始多进程分析...")
    all_results = []
    max_workers = max(1, os.cpu_count() - 1) 
    
    with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker) as executor:
        future_to_task = {executor.submit(process_single_dataset, task): task for task in tasks}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                res = future.result()
                if res and "error" not in res:
                    all_results.append(res)
                    print(f"✅ 完成: {task['model_name']} -> {task['dataset_name']}")
                elif res and "error" in res:
                    print(f"❌ 错误 [{task['model_name']}/{task['dataset_name']}]: {res['error']}")
            except Exception as exc:
                print(f"⚠️ 崩溃 [{task['model_name']}/{task['dataset_name']}]: {exc}")

    # ---------------------------------------------------------
    # 4. 汇总、排序与分表显示
    # ---------------------------------------------------------
    if all_results:
        df = pd.DataFrame(all_results)
        
        # 🚀 核心排序逻辑：优先按 Dataset 分组，其次按 Model 排序
        df = df.sort_values(by=["Dataset", "Model"])
        
        # 格式化函数 (精度控制与整数化)
        def fmt_acc(val): return f"{val:.2f}" if isinstance(val, (int, float)) else val
        def fmt_tok(val): return str(int(round(val))) if isinstance(val, (int, float)) else val
            
        df["Pass@1"] = df["Pass@1"].apply(fmt_acc)
        df["Avg@K"] = df["Avg@K"].apply(fmt_acc)
        df["Avg Token"] = df["Avg Token"].apply(fmt_tok)
        df["Avg Cor Token"] = df["Avg Cor Token"].apply(fmt_tok)
        df["Avg Incor Token"] = df["Avg Incor Token"].apply(fmt_tok)
        
        # 拆分三个 DataFrame
        df_std = df[df["Type"] == "Standard"]
        df_real = df[df["Type"].str.startswith("Packed")]
        df_aux = df[df["Type"].str.startswith("Aux")]
        
        print("\n" + "="*90)
        print("🎉 全部任务分析完成！结果如下：")
        print("="*90)
        
        if not df_std.empty:
            print("\n📊 【表 1：标准数据集 (Standard)】")
            print(df_std.to_markdown(index=False))
            
        if not df_real.empty:
            print("\n📊 【表 2：真实问题打包 (Packed Real)】")
            print(df_real.to_markdown(index=False))
            
        if not df_aux.empty:
            print("\n📊 【表 3：辅助问题打包 (Packed Aux)】")
            print(df_aux.to_markdown(index=False))
            
        # 保存时同样保留排序
        df.to_csv("evaluation_summary_fast.csv", index=False)
        print("\n📝 完整且已排序的数据已保存至: evaluation_summary_fast.csv")

if __name__ == "__main__":
    main()