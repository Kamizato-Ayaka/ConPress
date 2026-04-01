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
    """子进程初始化：全局只加载一次 Tokenizer 用于统计生成长度"""
    global global_tokenizer
    # 使用基座模型的 tokenizer 即可准确统计 token 数量
    global_tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")

# ---------------------------------------------------------
# 核心工作函数 (在各个子进程中独立运行)
# ---------------------------------------------------------
def process_single_task(task_info):
    model_name = task_info['model_name']
    config_name = task_info['config_name']
    dataset_name = task_info['dataset_name']
    file_path = task_info['file_path']
    temp = task_info['temp']
    top_p = task_info['top_p']
    
    tokenizer = global_tokenizer
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = [json.loads(line) for line in f if line.strip()]
    except Exception as e:
        return {"error": f"读取失败: {str(e)}"}
            
    if not lines: 
        return None

    # ------------- 单问题标准评测逻辑 -------------
    correct_list = []
    token_counts = []
    
    for item in lines:
        responses = item.get("code", [])
        scores = item.get("score", [])
        
        # 确保有生成结果和评分
        if not responses or not scores: 
            continue
            
        # 单问题设置（n_sampling=1），只取第一个回答
        resp = responses[0]
        is_correct = scores[0]
        
        correct_list.append(1 if is_correct else 0)
        token_counts.append(len(tokenizer.encode(resp)))
        
    acc = np.mean(correct_list) * 100 if correct_list else 0.0
    avg_tokens = np.mean(token_counts) if token_counts else 0.0
    
    return {
        "Dataset": dataset_name,
        "Model": model_name,
        "Temperature": temp,
        "Top_p": top_p,
        "Accuracy (%)": acc,
        "Avg Tokens": avg_tokens,
        "Total Questions": len(correct_list)
    }

# ---------------------------------------------------------
# 主流程：目录解析、任务分发与结果收集
# ---------------------------------------------------------
def main():
    base_dir = "./eval_results"
    if not os.path.exists(base_dir):
        print(f"⚠️ 找不到结果目录: {base_dir}")
        return

    tasks = []
    
    # 第 1 层：模型层 (Model)
    model_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    for model_name in model_dirs:
        model_path = os.path.join(base_dir, model_name)
        
        # 第 2 层：参数配置层 (Config)
        config_dirs = [d for d in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, d))]
        for config_name in config_dirs:
            # 正则匹配 T0.6_P0.95 格式
            match = re.match(r'T([\d\.]+)_P([\d\.]+)', config_name)
            if not match:
                continue
            temp, top_p = float(match.group(1)), float(match.group(2))
            
            config_path = os.path.join(model_path, config_name)
            
            # 第 3 层：数据集层 (Dataset)
            dataset_dirs = [d for d in os.listdir(config_path) if os.path.isdir(os.path.join(config_path, d))]
            for dataset_name in dataset_dirs:
                dataset_path = os.path.join(config_path, dataset_name)
                
                # 寻找 jsonl 文件
                jsonl_files = glob.glob(os.path.join(dataset_path, "**", "*.jsonl"), recursive=True)
                if not jsonl_files: 
                    continue
                    
                tasks.append({
                    'model_name': model_name,
                    'config_name': config_name,
                    'dataset_name': dataset_name,
                    'file_path': jsonl_files[0],
                    'temp': temp,
                    'top_p': top_p
                })

    if not tasks:
        print("⚠️ 未找到任何有效的评测数据文件。请检查目录结构是否为 eval_results/Model/Config/Dataset/xxx.jsonl")
        return

    print(f"🚀 共扫描到 {len(tasks)} 个评测任务，开始分析...")
    all_results = []
    max_workers = max(1, os.cpu_count() - 1) 
    
    with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker) as executor:
        future_to_task = {executor.submit(process_single_task, task): task for task in tasks}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                res = future.result()
                if res and "error" not in res:
                    all_results.append(res)
                    print(f"✅ 完成解析: {task['model_name']} | {task['dataset_name']} | T={task['temp']}, P={task['top_p']}")
                elif res and "error" in res:
                    print(f"❌ 错误 [{task['model_name']}/{task['config_name']}]: {res['error']}")
            except Exception as exc:
                print(f"⚠️ 崩溃 [{task['model_name']}/{task['config_name']}]: {exc}")

    # ---------------------------------------------------------
    # 汇总与排版打印
    # ---------------------------------------------------------
    if all_results:
        df = pd.DataFrame(all_results)
        
        # 🚀 排序逻辑：优先按 Dataset 对比，然后看 Model，最后按 Temperature 和 Top_p 排序看消融变化
        df = df.sort_values(by=["Dataset", "Model", "Temperature", "Top_p"])
        
        # 格式化数值用于打印展示
        df_print = df.copy()
        df_print["Accuracy (%)"] = df_print["Accuracy (%)"].apply(lambda x: f"{x:.2f}")
        df_print["Avg Tokens"] = df_print["Avg Tokens"].apply(lambda x: f"{int(round(x))}")
        
        print("\n" + "="*90)
        print("🎉 采样参数消融实验分析完成！结果如下：")
        print("="*90)
        
        # 按照数据集分表打印，让 Reviewer 看起来更清晰
        for dataset in df_print["Dataset"].unique():
            print(f"\n📊 【数据集：{dataset}】")
            df_sub = df_print[df_print["Dataset"] == dataset].drop(columns=["Dataset"])
            print(df_sub.to_markdown(index=False))
            
        # 保存原始精度数据到 CSV
        df.to_csv("ablation_results_summary.csv", index=False)
        print("\n📝 完整数据已保存至: ablation_results_summary.csv")

if __name__ == "__main__":
    main()