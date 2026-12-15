# A 到 D 四项能力测试

已有 A 和 D 原始回答时，可以继续做[1.7B 基础模型与 LoRA 同题对照](base-ad.md)。

目标是找到模型在哪一步遇到困难。复用首轮 12 段 8×8 初拧坐标，每段配两条结论相反的规则。四项都用标准输入，每题单独调用原第 5 组 Qwen3-1.7B LoRA。程序只负责构造题目、核验和评分，不向模型提供题号、规则代号或答案。

|动作|给模型的输入|模型输出|题数|生成上限|
|---|---|---|---:|---:|
|`a` 单点定位|标准步骤表、一个步号|`rc`，从 1 开始的行列对|12|320|
|`b` 跨表查批次|标准步骤表、标准分区表、A 的步号|`batch`，1 至 4 的批次整数|24|512|
|`c` 重建批次序列|两张标准表|`batches`，按第 1 至 64 步排列的 64 个整数|24|640|
|`d` 纯时序判步|正确的 64 项批次序列|`first_step` 和 `evidence_step`，合规时均为 null|24|384|

## 设计与评分

- A 每段只问一个位置，覆盖全部行、列。查询步号事先固定在 `probes.py` 的 `STEPS_BY_CASE`。按时间顺序分为四段，各抽 3 个步号。
- B 与 A 查同一颗螺栓，每次换规则后正确批次都会变。4 种批次各 6 题，6 种不重复的批次组合各出现 2 对。记录全部 24 题的得分、12 对中两次都答对的对数，以及 A 定位正确时对应 B 题的得分。
- C 检查整条序列和逐步准确数。每张表的第一处差异和与 B 同步号的结果保存在 `details.jsonl`。即使 A 或 B 回答无效，C 也能独立运行。
- D 不需要读表。某一步后面仍有更小的批次时，该步违规。第一个这样的步号是首违，后续第一个较小批次为最早证据。合规性、首违、任一有效证据、最早证据分别统计。比如 `[1,1,1,1,1,2,2,2,2,1]` 的首违步为 6，证据步为 10。
- D 的 24 题共有 14 条不同的输入。每题独立运行，另按相同输入分组，组内所有回答均正确才计一组正确。判步没有空间坐标要求。
- 回答必须是单个 JSON 对象，允许完整代码围栏。字段重复、越界、数组长度错误、截断或多余的文字均不通过严格评分。若仅有额外前缀而末尾能提取出唯一合格对象，单独记录其内容与正确性，不加入严格得分。

## 运行

在重构分支根目录打开 PowerShell。把 `$Old` 改成原项目目录。已完成的首轮数据、模型权重和 Python 环境都留在原目录。若当前工作树已保留 `runs/three_stage/pilot-1.7b-pipeline-baseline`，可省略 `--baseline` 参数。

```powershell
$Old = 'D:\projects\llmluoshuan'
$Py = Join-Path $Old '.venv-train\Scripts\python.exe'
$Baseline = Join-Path $Old 'runs\three_stage\pilot-1.7b-pipeline-v1'
$Options = @('--weights-root', $Old, '--baseline', $Baseline)
& $Py -B -X utf8 -u .\tools\pilot_probes.py plan @Options
& $Py -B -X utf8 -u .\tools\pilot_probes.py check @Options
```

`plan` 只检查首轮记录和题量。`check` 还检查本地权重及环境。以下命令可按需逐行执行。

```powershell
& $Py -B -X utf8 -u .\tools\pilot_probes.py quick @Options
& $Py -B -X utf8 -u .\tools\pilot_probes.py all @Options
& $Py -B -X utf8 -u .\tools\pilot_probes.py report @Options
```

`quick` 使用 `pilot-0008`，分别跑 1、2、2、2 道题。`all` 自动复用这 7 条记录，补齐 84 题。可以直接执行 `all`，也可以分开运行任一项。

```powershell
& $Py -B -X utf8 -u .\tools\pilot_probes.py a @Options
& $Py -B -X utf8 -u .\tools\pilot_probes.py b @Options
& $Py -B -X utf8 -u .\tools\pilot_probes.py c @Options
& $Py -B -X utf8 -u .\tools\pilot_probes.py d @Options
```

同一标签按顺序运行，避免同时写入。中断后重复原命令即可。若要独立复测，可在所有命令中统一加上 `--tag v2`。旧目录不会重写。严格格式无效的题仍记作已答，不做选择性重试。

默认输出位于本工作树 `runs/three_stage/probes-1.7b-v1/`。`a/` 至 `d/` 保存原始提示词与回答。`report.md` 供阅读，`report.json` 提供统计和完成状态，`details.jsonl` 按题保存模型预测、标准答案、附加文字提取结果和错误位置。`report` 不执行推理。以 `complete=true`、`calls=84`、`pending=0` 共同确认整轮完成。
