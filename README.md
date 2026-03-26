# ConPress 数据准备

运行以下命令准备数据：

```bash
python scripts/prepare_conpress_data.py --output-dir data --seed 42
```

脚本会尝试下载并处理以下数据集：

- `math`（优先 `hendrycks/competition_math`，失败后回退到 `math`）
- `limo`（优先 `GAIR/LIMO`，失败后回退到 `limo`）
- `di-zhang-fdu/AIME_1983_2024`

输出文件：

- `data/math-sharegpt.jsonl`
- `data/limo-sharegpt.jsonl`
- `data/aime_1983_2024-sharegpt.jsonl`
- `data/all-sharegpt.jsonl`
- `data/conpress-n3.jsonl`

其中 ShareGPT 格式包含：

- `conversations[0].value`: 问题（user/human）
- `conversations[1].value`: 最终答案（assistant/gpt）
- `answer`: 与 assistant 一致的最终答案字段

`conpress-n3.jsonl` 会将随机采样得到的 3 个问题按如下格式拼接：

```text
Question 1: xxx

Question 2: xxx

Question 3: xxx
```
