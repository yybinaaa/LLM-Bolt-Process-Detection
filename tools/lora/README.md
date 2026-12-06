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
python tools/lora/build_boundary_cot_data.py  # 第 4 组边界过程监督：judge_boundary_cot_train.jsonl
```

边界过程监督集共有 406 条，包含原 190 条训练样本和 108 对合规及违规样本。新增样本均分在第 4/5、16/17、36/37 步的边界，覆盖对调、插入、整段提前。目标依次比较区块内最后一步和区块外最早一步，取最小的违规候选，再写出该步所在行列和坐标。文件哈希、源数据哈希和配额见 `runs/lora/judge_boundary_cot_manifest.json`。

训练新适配器时将 `--data` 指向 `runs/lora/judge_boundary_cot_train.jsonl`，用单独的输出目录保存。用同一份 `data/v1.2-eval` 对比现有适配器和新适配器，重点看 21 条边界难例的首违步及坐标，同时统计 200 条上的漏检和误报。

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

### 0.6B 第 5 组基础模型对照

复用第 5 组的坐标输入和评分规则。未提供 `--adapter` 时直接加载基础模型，默认用 BF16。下面先跑一条违规和一条合规，再跑独立评测集的全部 200 条。

```bash
python tools/lora/eval_pipeline.py --model Qwen/Qwen3-0.6B --data data/v1.2-eval --limit 2 --out 0.6b-base-smoke
python tools/lora/eval_pipeline.py --model Qwen/Qwen3-0.6B --data data/v1.2-eval --out 0.6b-base
```

`restore_metrics` 统计坐标复原，`metrics` 统计完整的模型两阶段结果，`hybrid_on_restored_exact_acc` 统计程序在复原矩阵上给出正确的合规结论、首违步和坐标的比例。结果同时记录基础权重精度、适配器、数据集哈希和提示词版本。已有 1.7B、4B 第 5 组归档使用 NF4 和 LoRA。

结果写在 `runs/lora/eval_*.json`。适配器、模型缓存和训练输出都不进版本库；需要复现时按上面的命令重新生成。

## 注意

- 训练和评测脚本依赖 GPU 与 `transformers` / `torch`，不在项目 CI 中运行；CI 只跑 `boltcheck` 的测试（含评测集与选样检查，共 93 项）。
- 第 4 组给的是标准矩阵；第 5 组的矩阵由模型自己复原，`eval_pipeline.py` 同时统计“模型复原 + 程序判步”的结果。
- `v1.1-0006` 是当前主要失败样本：微调模型会把 `center2` 的 32 读错，导致首次违规步报成 8。

## 复原稳健性（方案 v1.19，issue #35～#37）

数据：多种矩形布局（行列数不告诉模型）、坐标误差、漏检和重复操作，模型只做复原，判断由程序完成。说明见方案第五节。

```bash
# 不用模型的对照：按坐标聚类排表（几秒钟）
python -m boltcheck robust-baseline --data data/v2.0-robust-test
# 看一条提示词和标准答案
python -m boltcheck robust-prompt --id v2.0-robust-test-0001 --answer

# 生成训练集（2400 条，runs/robust/）和训练对 runs/lora/robust_restore_train.jsonl
python tools/lora/build_robust_restore_data.py

# ① 现有 1.7B 复原 LoRA 直接评测（先 --limit 30 看速度）
python tools/lora/eval_robust.py --adapter runs/lora/adapter_pipeline_1.7b --out 1.7b-v1 --limit 30
# ② 在稳健性训练集上重新微调 1.7B，再评测全部 420 条
python tools/lora/train.py --data runs/lora/robust_restore_train.jsonl \
  --out runs/lora/adapter_robust_1.7b --epochs 2 --max-len 2048
python tools/lora/eval_robust.py --adapter runs/lora/adapter_robust_1.7b --out 1.7b-robust
# 0.6B 稳健性补测（#37 先在 v1.2-eval 上做）
python tools/lora/eval_robust.py --model Qwen/Qwen3-0.6B --bf16 --out 0.6b-base --limit 10
```

评测结果 `runs/lora/eval_robust_<out>.json` 含逐条输出、按布局 / 误差 / 漏检 / 重复分组的指标、同一批样本上的聚类对照、耗时和显存。轮数、`--max-len` 是初值，按实际训练损失和截断情况调整。

