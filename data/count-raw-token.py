import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from transformers import AutoTokenizer
from tqdm import tqdm

# ================= 配置区 =================
TARGET_DIR = "training-data"
TOKENIZER_PATH = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
# ==========================================

# 全局变量，用于在每个子进程中缓存 Tokenizer，避免重复加载
global_tokenizer = None

def init_worker(model_path):
    """
    子进程初始化函数：每个 CPU 核心对应的子进程只会执行一次此函数。
    """
    global global_tokenizer
    # 强制使用 Fast Tokenizer (Rust 实现)，速度更快
    global_tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

def process_single_file(file_path):
    """
    处理单个文件的函数，将在子进程中运行。
    """
    file_tokens = 0
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                try:
                    data = json.loads(line)
                    messages = data.get("messages", [])
                    
                    for msg in messages:
                        if msg.get("role") == "assistant":
                            content = msg.get("content", "")
                            if content:
                                # 使用进程内缓存的 tokenizer
                                tokens = global_tokenizer.encode(content, add_special_tokens=False)
                                file_tokens += len(tokens)
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"\n读取文件 {file_path} 时出错: {e}")
        
    return file_tokens

def main():
    print(f"开始查找目录: {TARGET_DIR} ...")
    jsonl_files = list(Path(TARGET_DIR).rglob("*.jsonl"))
    
    if not jsonl_files:
        print(f"在 {TARGET_DIR} 目录下没有找到任何 .jsonl 文件。")
        return

    print(f"共找到 {len(jsonl_files)} 个 JSONL 文件。")
    print(f"即将启动多进程处理 (使用的模型/Tokenizer: {TOKENIZER_PATH})...")

    total_tokens = 0
    # 自动获取当前机器的 CPU 核心数，留出一个核心给系统，防止机器卡死
    max_workers = max(1, (os.cpu_count() or 4) - 1) 
    
    # 启动多进程池
    with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker, initargs=(TOKENIZER_PATH,)) as executor:
        # 提交所有任务
        futures = {executor.submit(process_single_file, f): f for f in jsonl_files}
        
        # 使用 tqdm 显示进度条
        for future in tqdm(as_completed(futures), total=len(jsonl_files), desc="Tokenizing 进度"):
            total_tokens += future.result()

    print(f"\n=====================================")
    print(f"🚀 统计完成！")
    print(f"Assistant 采样的总 Raw-Token 数量: {total_tokens:,}") # 带千位分隔符显示
    print(f"=====================================")

if __name__ == "__main__":
    # 确保在 Windows 环境下多进程也能正常工作
    main()