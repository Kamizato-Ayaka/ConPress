import json
import os
import random

# 定义要处理的数据集目录
DATASET_DIRS = ['amc23', 'aime25', 'olympiadbench', 'math500', 'gsm8k']

def load_and_standardize_dataset(d_dir):
    """读取单个数据集并统一字段格式 (与之前逻辑一致)"""
    dataset_data = []
    file_path = os.path.join(d_dir, 'test.jsonl')
    
    if not os.path.exists(file_path):
        print(f"⚠️ 警告: 找不到 {file_path}，已跳过。")
        return dataset_data

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            item = json.loads(line)
            question = item.get('problem') or item.get('question')
            answer = item.get('final_answer') or item.get('answer')
            
            if d_dir == 'gsm8k' and answer and '####' in str(answer):
                answer = str(answer).split('####')[-1].strip()
            
            if question and answer is not None:
                dataset_data.append({
                    'question': str(question).strip(),
                    'answer': answer
                })
                
    return dataset_data

def pack_with_auxiliary_questions(data, dataset_name, n):
    """将单个真实问题与简单的辅助问题拼接在一起"""
    if not data:
        return

    # 生成与之前隔离的新目录名，例如: math500-N2-aux
    output_dir = f"{dataset_name}-N{n}-aux"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'test.jsonl')
    
    packed_data = []
    
    for item in data:
        # Question 1 永远是真实的原始问题
        combined_q = f"Question 1: {item['question']}\n\n"
        combined_a = [item['answer']]
        
        # 组装 N=2 的辅助问题
        if n >= 2:
            combined_q += "Question 2: 1+1=?\n\n"
            combined_a.append("2") # 辅助问题 1 的标准答案
            
        # 组装 N=3 的辅助问题
        if n >= 3:
            combined_q += "Question 3: 1*1=?\n\n"
            combined_a.append("1") # 辅助问题 2 的标准答案
            
        packed_data.append({
            'question': combined_q.strip(),
            'answer': combined_a
        })
        
    # 写入新的 jsonl 文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in packed_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"✅ [{dataset_name}] 成功生成 {len(packed_data)} 条辅助打包数据 (N={n}) 到: {output_file}")

if __name__ == '__main__':
    for d_dir in DATASET_DIRS:
        print(f"正在处理数据集: {d_dir}...")
        dataset_data = load_and_standardize_dataset(d_dir)
        
        if not dataset_data:
            continue
            
        print(f"[{d_dir}] 共加载了 {len(dataset_data)} 条原始数据。")
        
        # 生成 N=2 (真实+1辅助) 和 N=3 (真实+2辅助) 的设置
        pack_with_auxiliary_questions(dataset_data, dataset_name=d_dir, n=2)
        pack_with_auxiliary_questions(dataset_data, dataset_name=d_dir, n=3)
        print("-" * 40)