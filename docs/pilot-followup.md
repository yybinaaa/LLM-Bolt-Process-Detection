# 1.7B 首轮后的三组补充实验

若要单独检查空间定位、跨表取值、批次重建与纯时序判步，可运行 [A 到 D 四项能力测试](pilot-probes.md)。

这三组实验只读首轮记录。无需重新复原坐标、执行全流程或训练模型。三组共新增 30 次独立调用。

|命令|样本|相对原第 5 组 LoRA 的变化|保持不变的条件|
|---|---|---|---|
|`base-zone`|逐圈、逐行、逐列各 1 题|去掉 LoRA|同一基础权重、相同 8×8 题目、512 token|
|`example-zone`|同样的 3 题|为每道题添加一个同规则的 4×4 已解示例|保留 LoRA、原 8×8 问题和 512 token|
|`long-judge`|原试跑的 24 道标准表题|上限从 384 增至 1536 token|保留 LoRA，逐题复用原始判步提示词与两张标准表|

每组均与首轮对应的结果比较。两组新分区实验同时存在权重和示例两方面的差异，不宜直接相减来判断某一个因素。输入中只演示小板的分区，模型需自行生成 8×8 表。

## 准备

从本工作树根目录执行。把 `$Old` 换成原项目根目录，它包含 `.venv-train`、`runs/lora/adapter_pipeline_1.7b` 和已经完成的 `runs/three_stage/pilot-1.7b-pipeline-v1`。如果使用迁移副本，可以省略 `--baseline` 参数，程序会读当前工作树的 `runs/three_stage/pilot-1.7b-pipeline-baseline`。

```powershell
$Old = 'D:\projects\llmluoshuan'
$Py = Join-Path $Old '.venv-train\Scripts\python.exe'
$Source = Join-Path $Old 'runs\three_stage\pilot-1.7b-pipeline-v1'
$Options = @('--weights-root', $Old, '--baseline', $Source)
& $Py -B -X utf8 -u .\tools\pilot_followup.py check @Options
```

预检会重放首轮记录，验证数据、原始输入、解析结果、计分、模型快照、适配器、解码和环境是否一致。预检不生成答案。如果原实验尚未完成、缺少逐题记录或配置不符，先保留文件并核查差异。

## 执行

```powershell
& $Py -B -X utf8 -u .\tools\pilot_followup.py quick @Options
& $Py -B -X utf8 -u .\tools\pilot_followup.py all @Options
& $Py -B -X utf8 -u .\tools\pilot_followup.py report @Options
```

`quick` 执行全部 6 道分区题和同一段操作的两条相反规则判步。`all` 单独执行即可完成三组试验，已完成 `quick` 后只补余下 22 道。`report` 只读取本轮和首轮的记录。各命令都可重入。进程异常中断后用相同命令续跑。模型输出无效也会保留，禁止人工补答。不要对同一标签并发运行多个进程。

也可以按需要单独运行一组。

```powershell
& $Py -B -X utf8 -u .\tools\pilot_followup.py base-zone @Options
& $Py -B -X utf8 -u .\tools\pilot_followup.py example-zone @Options
& $Py -B -X utf8 -u .\tools\pilot_followup.py long-judge @Options
```

## 查看结果

默认输出目录为当前工作树下的 `runs/three_stage/followup-1.7b-v1`。独立复测使用新的 `--tag`，所有后续命令须带同一标签。

- `report.md` 提供首轮与本轮的对照表。只有 `report.json` 中的 `complete` 为真且 `calls` 为 30，才算三组全部完成。
- `report.json` 保存各规则的预测表、逐格计数、截断、空输出等诊断和首违指标。额外文字包裹的 JSON 仍按原来的严格规则评分。
- `judge_pairs.jsonl` 每行对应同一道判步题目在 384 和 1536 上限下的答案、原坐标与指标。完整运行后共 24 行。每组子目录保留原始输出和提示词。
- 判步时应依次查看截断数、格式有效数、结论、首违步及有效证据。格式无效时无法评价该回答是否具备时序推理能力。正常停止也可能输出错误。分区每组仅三题，需逐张复核。
