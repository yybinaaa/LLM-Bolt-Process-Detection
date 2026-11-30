# 本地 LoRA 实验（第 4、5 组）

Qwen3-1.7B / Qwen3-4B-Instruct-2507 的 4-bit QLoRA 脚本。数据标签由规则程序生成，不调用远程大模型。
完整结果和逐条分析见 [Qwen3 QLoRA 第 4、5 组 10 条试看](../../docs/experiments/20261129-qwen3-qlora-judge.md)。

## 结果摘要

| 方案 | 判断 | 首违步（模型） | 坐标（模型） | 整矩阵 | 模型复原 + 程序判步 |
|---|---|---|---|---|---|
| 1.7B 第 4 组 · 过程监督 190 | 100% | 3/5 | 1/5 | — | — |
| 4B 第 4 组 · 过程监督 190 | 100% | 4/5 | 3/5 | — | — |
| 1.7B 第 5 组 · 复原 + 判断 | 100% | 2/5 | 1/5 | 100% | **10/10** |
| 4B 第 5 组 · 复原 + 判断 | 100% | 3/5 | 2/5 | 100% | **10/10** |

固定 10 条测试样本不参与训练；第 5 组的两阶段提示词与 `boltcheck` 的 `restore` / `judge` 一致。

## 环境

在仓库根目录建独立训练环境（不要用项目 `.venv`）：

```powershell
uv venv .venv-train --python 3.12
uv pip install --python .venv-train/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-train/Scripts/python.exe -r tools/lora/requirements.txt
```

开发和结果使用：Python 3.12、torch 2.9.1+cu128、transformers 5.24.1、peft 0.22.0、bitsandbytes 0.50.2、RTX 4070 Laptop 8 GB。
如果 HuggingFace 直连不稳定，可在下载/训练前设置：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

## 数据

数据准备用项目 `.venv`（需要 `pip install -e ".[dev]"`），输出写到 `runs/lora/`（已被 `.gitignore` 忽略）：

```bash
python tools/lora/build_judge_data.py       # 第 4 组普通目标：judge_train.jsonl / judge_test.jsonl
python tools/lora/build_judge_cot_data.py   # 第 4 组过程监督：judge_cot_train.jsonl
python tools/lora/build_pipeline_data.py    # 第 5 组：pipeline_train.jsonl（复原 + 判断）
python tools/lora/build_big_data.py         # 可选：2000 条合成样本，选 1190 条 judge_big_train.jsonl
```

## 训练

```bash
# 1.7B 第 4 组 · 过程监督
python tools/lora/train.py --data runs/lora/judge_cot_train.jsonl --out runs/lora/adapter_cot --epochs 8

# 4B 第 4 组 · 过程监督
python tools/lora/train.py --model Qwen/Qwen3-4B-Instruct-2507 \
  --data runs/lora/judge_cot_train.jsonl --out runs/lora/adapter_4b_cot --epochs 5 --max-len 1664

# 1.7B 第 5 组
python tools/lora/train.py --data runs/lora/pipeline_train.jsonl \
  --out runs/lora/adapter_pipeline_1.7b --epochs 5 --max-len 2304

# 4B 第 5 组
python tools/lora/train.py --model Qwen/Qwen3-4B-Instruct-2507 \
  --data runs/lora/pipeline_train.jsonl --out runs/lora/adapter_pipeline_4b --epochs 3 --max-len 2304
```

训练为 4-bit QLoRA（NF4、LoRA rank 16 / alpha 32），8 GB 显卡可跑 1.7B 和 4B。

## 评测

```bash
# 第 4 组（标准矩阵）
python tools/lora/eval_judge.py --out base
python tools/lora/eval_judge.py --adapter runs/lora/adapter_cot --out cot
python tools/lora/eval_judge.py --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter runs/lora/adapter_4b_cot --out 4b_cot

# 第 5 组（先复原再判断）
python tools/lora/eval_pipeline.py --adapter runs/lora/adapter_pipeline_1.7b --out 1.7b
python tools/lora/eval_pipeline.py --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter runs/lora/adapter_pipeline_4b --out 4b

# 模型判合规 + 程序算首次违规步
python tools/lora/hybrid_eval.py --eval runs/lora/eval_cot.json
```

### 独立评测集（方案 v1.17）

固定 10 条只有 5 条不合规，结论需要在未参与训练的 `data/v1.2-eval`（200 条）上确认。上面每条评测命令加 `--data data/v1.2-eval` 即可，输出文件名会带 `_v1.2-eval`，不会覆盖 10 条的结果：

```bash
python tools/lora/eval_judge.py --adapter runs/lora/adapter_cot --out cot --data data/v1.2-eval
python tools/lora/eval_judge.py --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter runs/lora/adapter_4b_cot --out 4b_cot --data data/v1.2-eval
python tools/lora/eval_pipeline.py --adapter runs/lora/adapter_pipeline_1.7b --out 1.7b --data data/v1.2-eval
python tools/lora/eval_pipeline.py --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter runs/lora/adapter_pipeline_4b --out 4b --data data/v1.2-eval
```

先用 `--limit 20` 试一下耗时再跑全量。评测文件的 `perf` 字段记录每次调用的平均/中位/最长耗时、平均生成 token 数和 PyTorch 显存峰值（只含本进程；整卡占用请另用 `nvidia-smi` 记录）。

结果写在 `runs/lora/eval_*.json`。适配器、模型缓存和训练输出都不进版本库；需要复现时按上面的命令重新生成。

## 注意

- 训练和评测脚本依赖 GPU 与 `transformers` / `torch`，不在项目 CI 中运行；CI 只跑 `boltcheck` 的测试（含评测集与选样检查，共 93 项）。
- 第 4 组给的是标准矩阵；第 5 组的矩阵由模型自己复原，`eval_pipeline.py` 同时统计“模型复原 + 程序判步”的结果。
- `v1.1-0006` 是当前主要失败样本：微调模型会把 `center2` 的 32 读错，导致首次违规步报成 8。
