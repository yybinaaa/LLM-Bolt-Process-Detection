# 三阶段实验的独立分支与结果核对

首轮通过核对后，可按[三组补充实验执行单](pilot-followup.md)比较基础模型、带示例的分区与延长输出的标准表判步。

原工作目录负责跑完正在进行的实验。这个分支的工作树独立保存代码和产物。先核对评分的一致性，再决定是否要启动另一轮模型推理。对比工具没有合并、迁移和删除操作。

## 原实验结束后，先做只读对比

从新工作树的根目录执行。把第一行换成原项目所在目录。下面使用原项目已装好的 Python，脚本会优先导入新工作树里的源码。读取本地结果不依赖模型权重或 CUDA。

```powershell
$Old = 'D:\projects\llmluoshuan'
$Python = Join-Path $Old '.venv\Scripts\python.exe'
$Run = Join-Path $Old 'runs\three_stage\pilot-1.7b-pipeline-v1'
& $Python -B -X utf8 .\tools\compare_stages.py $Run
$LASTEXITCODE
```

|退出码|含义|检查项|
|---|---|---|
|0|对比一致|查看 `match`、`planned`、`calls` 和 `skipped`|
|1|检测到差异|`changed_answers` 是原回答重新解析的变化，`changed_rows` 是逐题分数或记录变化，`changed_metrics` 是汇总差异|
|2|输入尚未准备好或无法比较|查看原实验是否完成、报告和逐题记录是否齐全、数据与提示词是否一致|

工具读取 `manifest.json`、各阶段保存的原始回答、`details.jsonl` 与 `report.json`。它验证数据版本、提示词、逐题校验值和上下游依赖，再用新代码解析原始文本、逐题评分，并对照旧报告。只有失败题号列表允许排序变化，重复次数仍需一致。遇到旧的未完成报告时，在原工作目录等原程序结束并生成最终报告。请勿在旧实验目录里用新程序重写报告。

**比较结果相同只能证明这批已保存的回答在两版程序中计分一致。** 它不能证明一次新的模型推理会产生相同的文本，也不能衡量新模型的准确率。

## 本分支的试跑与复现

默认使用第 5 组 Qwen3-1.7B LoRA 和 NF4。试跑是 12 段完整 8×8 初拧坐标，每段换两条规则，正确结论相反。逐圈、逐行和逐列均为实验规则。模型输入不含组别或标签。

|动作|输入|计划题数|
|---|---|---:|
|`restore`|时序坐标与原复原模板|12|
|`zone`|尺寸与自然语言规则|3|
|`standard`|两张标准表|24|
|`pipeline`|模型生成的两张表|24|

每批内顺序不限。当前步若进入更晚批次，后面还有更早批次的事件，则当前步违规。首违步取最小步号，最早证据与任一有效后续证据分开计分。行列从 1 开始。对照组 `model_order` 与 `model_zone` 分别只替换一张表，各 24 题，单独计数。

以下命令分开执行。`check` 只预检，`prepare` 只生成或核验本分支的数据。`--weights-root` 只决定从哪里读取已有适配器，新结果写到当前分支的 `runs/three_stage/`。配置文件选择试验集、模型、权重类型与标签，显式命令行参数优先。

```powershell
$TrainPython = Join-Path $Old '.venv-train\Scripts\python.exe'
$Config = '.\configs\three-stage-pilot.toml'
& $TrainPython -B -X utf8 .\tools\three_stage.py check --config $Config --weights-root $Old
& $Python -B -X utf8 .\tools\three_stage.py prepare --config $Config
```

只有决定重新推理时才运行下面的命令。`all` 会重用已完成的 `smoke` 记录。运行时请避免多个进程写入同一结果目录或争用同一显卡。

```powershell
& $TrainPython -B -X utf8 -u .\tools\three_stage.py smoke --config $Config --weights-root $Old
& $TrainPython -B -X utf8 -u .\tools\three_stage.py all --config $Config --weights-root $Old
& $Python -B -X utf8 .\tools\three_stage.py report --config $Config
```

分支试跑配置使用 `refactor` 标签。结果在 `runs/three_stage/pilot-1.7b-pipeline-refactor/`。`report.md` 给出整表、成对结论、首违步、联合定位和证据计数。`diagnostics.json` 区分生成截断、旧版判步字段、额外文字、错误表格、上游无效及判步错误。格式诊断可单独检查附带文字的 JSON，严格评分和后续调用始终使用原来的解析结果。旧版没有证据步号，程序不会猜测补齐。无效和跳过的题保留在分母内。

## 模块边界

- `rectgrid.py` 维护从 1 开始的行列、坐标原点、间距、矩形分层和首次逆序。`grid.py` 保留 8×8 接口，`robust.py` 保留首次出现、缺失和重复事件的原有处理。坐标按 x、y 递增转换为列、行，接入相机数据前需统一轴方向。
- `stages/timeline.py` 接受 `v2.Event`，返回仅含坐标序列的复原提示与时间排序的事件列表，便于从步号查回事件 ID 和时间。需要已经定位的完整网格事件。时间并列、缺位置、重复或未知操作需要复核。该入口不执行检测、跟踪或从视频判定动作。
- `inference.py` 统一 Qwen 聊天模板、量化、模型与适配器加载、贪心生成和计时。旧版评测命令继续使用原有输出格式。`stages/local.py` 管理离线预检和按阶段切换权重。
- `stages/protocol.py` 提供输入、目标和严格解析。`sft` 用同一解析器逐条校验新训练和验证样本。训练仅含逐圈与逐行。`train --task joint` 和分开训练 `restore`、`zone`、`judge` 是显式操作，`all` 不会训练。
- `stages/runner.py` 负责依赖、断点续跑和逐题落盘。`stages/report.py` 负责计分。`stages/replay.py` 只读重放。新训练或换模型时另设 `--tag`，避免与基线记录混用。

## 本地回归

```powershell
& $Python -B -X utf8 -m pytest -q -p no:cacheprovider
```

回归冻结了原试跑数据、提示词、扩展测试题以及训练和验证样本的哈希。测试还覆盖了 63 题和 528 题的模拟推理、旧回答重放、无效表跳过、换序续跑及逐题得分差异。这些测试不产生模型实验成绩。
