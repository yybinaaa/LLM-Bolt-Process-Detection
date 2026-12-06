# 螺栓初拧顺序判断 V2 方案

V2 面向现场视频或工具日志。参考图检测提供安装位候选，计划清单确认编号和施工组。程序把初拧事件匹配到安装位，再按时序和施工组判断。工具日志已有结构化字段时可直接输入，文字记录可以先交给小模型提取。现场适用性待验证。

| 流程版本 | 输入与处理方式 |
|---|---|
| V1 | 以 8×8 仿真节点的时序坐标为输入。先让模型复原步骤矩阵，再由模型或规则程序判断。 |
| V2 | 以计划安装位及施工组为依据，从视频或工具记录获取初拧事件，由程序按时间顺序判步。 |

V1 的实验方案修订记录和既有结果见原方案。 [V1 实验方案](experiment-plan.md) · [V1 微调评估](experiments/20261129-qwen3-qlora-judge.md)

## 建立安装位表

1. 选取能看到整块连接板的参考图。空板以螺栓孔为检测目标，已有螺栓的板可结合可见螺栓头和空孔识别安装位。
2. 记录每个安装位的中心坐标和编号。在同一板面坐标系下，根据布局确定层号或分区，并按该节点的作业规则标记施工组。相机视角变化时，先将事件坐标对齐到参考图。
3. 将各组的计划安装位清单或应拧数量交给判断环节。结合设计布局或人工标注核对漏检、遮挡位置，避免把尚未识别的安装位算作已完成。

坐标校正与行列提取见项目里的布局方案。 [视觉检测与布局说明](vision-layout-sequence-workflow.md)

## 记录事件并判断顺序

从视频或工具日志记录每次初拧完成的时间及位置。把操作位置匹配到安装位表，得到按时间排列的事件序列。每条记录包含时间、步号、螺栓编号、层号和施工组，位置匹配不明确的事件标记为待核对。

程序依次核对当前安装位所属施工组和前序组的剩余安装位。同组可任意交替。首次违规记录包含步号、螺栓编号、坐标和当时未完成的前序安装位。事件明细可供回放。

### 示例

假设连接板从上到下有 8 层，作业规则允许第 4、5 层交替初拧，并要求这两层都完成后才能进入第 3、6 层。位置表把第 4、5 层标为同一施工组。作业顺序 `第 4 层 → 第 5 层 → 第 4 层` 合规。如果中间组仍有待拧螺栓，此时先拧了第 3 层的螺栓，该步就是首次违规。

## 验证方式

- 将 V1 仿真坐标转换为已知安装位和事件，复核 V2 程序判断的结论、首违步和坐标。另用有人工事件标注的同一批文字记录比较 0.6B 和 1.7B，记录提取质量、违规检出率、首违步和位置联合正确率及耗时。
- 再用人工标注的现场图像和视频分别核对安装位识别、初拧事件的时间顺序及位置匹配。最后评估从现场输入到判断结果的准确率和总耗时。

## 代码入口和输入格式

`board.json` 定义一块板的完整计划。`group_order` 从最先施工的组排到最后一组。所有坐标、匹配半径以及最近和次近距离的最小差值使用同一坐标系和单位；`coordinate_system` 记录上游对齐后的坐标系名称。建议先按实测定位误差设定阈值。

```json
{
  "coordinate_system": "reference_px",
  "group_order": ["inner", "outer"],
  "match_radius": 8,
  "ambiguity_margin": 2,
  "sites": [
    {"id": "B01", "group": "inner", "position": [40, 50]},
    {"id": "B02", "group": "inner", "position": [60, 50]},
    {"id": "B03", "group": "outer", "position": [80, 50]}
  ]
}
```

`events.jsonl` 每行一条事件。`id` 是采集端稳定生成的事件编号，`time_ms` 是同一时钟下的非负整数毫秒。`initial_tightening` 表示已完成初拧，`other` 表示其他操作，`unknown` 表示待核对记录。用 `bolt_id` 或 `position` 定位，同时提供时程序核对一致性。

```jsonl
{"id":"e1","time_ms":100,"operation":"initial_tightening","bolt_id":"B01"}
{"id":"e2","time_ms":200,"operation":"initial_tightening","position":[81,50]}
{"id":"e3","time_ms":300,"operation":"initial_tightening","bolt_id":"B02"}
```

```powershell
python -m boltcheck v2-judge board.json events.jsonl --closed
```

例中的首违步是第 2 步的 `B03`，当时前序组还缺 `B02`。程序按时间排序，相同内容的同 ID 重发只处理一次，同 ID 内容冲突会返回错误。已完成螺栓的再次操作会留在事件明细中，但只有首次完成计入施工进度。步号按初拧和未知操作候选计数。缺失时间、并列时间和不能可靠匹配的位置会进入待核对，之后的首次违规须在这些记录核实后确认。无异常的未完工快照返回 `in_progress`，带 `--closed` 的缺位快照返回 `needs_review`，已有确证违规时保留 `noncompliant`。

流式接入时可以对累计快照反复判步。调用方须确认已接收该时间段里的记录，并把已知漏采段标为未知。程序无法从一条完全缺失的日志恢复真实的施工顺序。

### 小模型对照

`records.jsonl` 每行提供 `id` 和 `text`，每条文字只描述一次操作，未知字段可输出 `null`。例如 `{"id":"e1","text":"100 ms，B01 初拧完成。"}`。使用配置中的同精度、同采样设置，分别启动任一模型服务并运行对应命令。

```powershell
python -m boltcheck v2-extract records.jsonl --model qwen3-0.6b-bf16 --out events.jsonl
python -m boltcheck v2-benchmark board.json cases.jsonl --model qwen3-0.6b-bf16 --out result-0.6b.json
python -m boltcheck v2-benchmark board.json cases.jsonl --model qwen3-1.7b-bf16 --out result-1.7b.json
```

`cases.jsonl` 一行是一段施工序列。`records` 含原始文字，`truth` 按同一 `id` 提供人工标注的事件；`closed` 默认为 `true`。

```jsonl
{"id":"demo","closed":false,"records":[{"id":"e1","text":"100 ms，B03 初拧完成。"}],"truth":[{"id":"e1","time_ms":100,"operation":"initial_tightening","bolt_id":"B03"}]}
```

评测文件记录样本哈希、提示词版本、模型配置、逐条原始输出、提取准确率、判步准确率、漏检相关指标及每次提取和每个样本的 P50/P95。对照时核对两份报告的 `board_sha256` 和 `cases_sha256` 一致。

如需微调，从另行标注的 `train-cases.jsonl` 导出同一提示词的训练对，再交给现有 LoRA 脚本。用独立的 `cases.jsonl` 作评测。

```powershell
python -m boltcheck v2-export-sft train-cases.jsonl --out runs/v2-extract-sft.jsonl
python tools/lora/train.py --model Qwen/Qwen3-0.6B --data runs/v2-extract-sft.jsonl --out runs/lora/adapter_v2_extract_0.6b
```

### 参考图检测

在安装了 `ultralytics` 的环境中，用本地微调后的检测权重运行下列命令。坐标回传为原图像素。只有计划安装位与参考图在同一像素坐标系时才传 `--board`。程序会列出唯一匹配、重复候选、未匹配和漏检的计划位，供核对安装位表。

```powershell
python -m boltcheck v2-detect reference.jpg --weights bolt-yolo11n.pt --board board.json
```

参考图分支负责定位安装位。实际初拧完成事件仍由工具日志或视频时序模块提供。
