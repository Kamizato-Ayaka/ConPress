import os
import subprocess
import torch
import socket
import json
import random
import argparse
from typing import List

conda_prefix = ''

# 自动检测 GPU 数量（更安全）
GPUS_PER_NODE = torch.cuda.device_count()


def prepare_dataset_and_compute_batch_size(dataset_path: str, total_shards: int):
    with open(dataset_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    original_len = len(lines)
    target_len = ((original_len + total_shards - 1) // total_shards) * total_shards
    batch_size_per_gpu = target_len // total_shards

    if target_len > original_len:
        print(f'[Padding] 原始 {original_len} → 补齐到 {target_len}')
        while len(lines) < target_len:
            lines.append(random.choice(lines))

        padded_path = dataset_path.replace('.jsonl', '_padded.jsonl')
        with open(padded_path, 'w', encoding='utf-8') as f:
            for line in lines:
                f.write(line + '\n')
        return padded_path, batch_size_per_gpu
    else:
        print(f'[No Padding] 数据已整除')
        return dataset_path, batch_size_per_gpu


def do_sample(model: str,
              model_type: str,
              dataset_path: str,
              iteration: int,
              node_id: int,
              total_nodes: int,
              max_length: int = 4096,
              num_return_sequences: int = 16):

    total_shards = GPUS_PER_NODE * total_nodes

    print(f'\n[Info]')
    print(f'Node ID: {node_id}')
    print(f'Total Nodes: {total_nodes}')
    print(f'GPUs per node: {GPUS_PER_NODE}')
    print(f'Total shards: {total_shards}\n')

    padded_dataset, batch_size_per_gpu = prepare_dataset_and_compute_batch_size(
        dataset_path, total_shards)

    # 日志目录 ~/logs
    log_dir = os.path.join(os.path.expanduser("./"), "logs")
    os.makedirs(log_dir, exist_ok=True)

    os.makedirs('sample_output', exist_ok=True)

    handlers = []

    for local_rank in range(GPUS_PER_NODE):
        global_shard_id = node_id * GPUS_PER_NODE + local_rank

        output_file = os.path.join(
            'sample_output',
            f'iter_{iteration}_proc_{global_shard_id}.jsonl'
        )

        cmd = (
            f'{conda_prefix} '
            f'CUDA_VISIBLE_DEVICES={local_rank} swift sample '
            f'--model {model} '
            f'--model_type {model_type} '
            f'--use_hf true '
            f'--dataset {padded_dataset} '
            f'--data_range {global_shard_id} {total_shards} '
            f'--max_length {max_length} '
            f'--system "Please reason step by step, and put your final answer within \\boxed{{}}." '
            f'--load_args false '
            f'--sampler_engine vllm '
            f'--num_return_sequences {num_return_sequences} '
            f'--max_new_tokens {max_length} '
            f'--override_exist_file true '
            f'--num_sampling_per_gpu_batch_size {batch_size_per_gpu} '
            f'--top_p 0.95 '
            f'--temperature 0.6 '
            f'--resume false '
            f'--output_file {os.path.basename(output_file)} '
        )

        logfile = os.path.join(
            log_dir,
            f'node{node_id}_iter{iteration}_gpu{global_shard_id}.log'
        )

        print(f'[Launch] GPU {local_rank} → shard {global_shard_id}')

        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(local_rank)

        p = subprocess.Popen(
            cmd + f' > {logfile} 2>&1',
            shell=True,
            env=env,
            executable='/bin/bash'
        )
        handlers.append(p)

    for p in handlers:
        p.wait()

    print(f'\n[Done] Node-{node_id} finished.')
    return None


# =========================
# CLI 入口
# =========================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--node_id', type=int, required=True)
    parser.add_argument('--total_nodes', type=int, required=True)
    parser.add_argument('--dataset', type=str, required=True)

    parser.add_argument('--model',
                        default='deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B')
    parser.add_argument('--model_type',
                        default='deepseek_r1_distill')
    parser.add_argument('--iteration', type=int, default=0)
    parser.add_argument('--max_length', type=int, default=32768)
    parser.add_argument('--num_return_sequences', type=int, default=8)

    args = parser.parse_args()

    do_sample(
        model=args.model,
        model_type=args.model_type,
        dataset_path=args.dataset,
        iteration=args.iteration,
        node_id=args.node_id,
        total_nodes=args.total_nodes,
        max_length=args.max_length,
        num_return_sequences=args.num_return_sequences
    )
