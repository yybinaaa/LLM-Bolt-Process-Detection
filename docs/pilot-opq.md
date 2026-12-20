# O、P、Q 首违定位实验

主测 Qwen3-4B-Instruct-2507，对照 Qwen3-1.7B。两者均使用本地 NF4/BF16、关闭思考、贪心解码、无 LoRA，每次新对话最多生成 384 个 token。模型版本和聊天模板也有差异，分差无法单独归因于参数量。输入为已知的 64 步批次，螺栓行列由程序按操作步号映射。此轮不运行视频检测或训练。

## 交给执行者

在本机 Windows PowerShell 中执行下面整段。已有代码工作区和训练环境可直接使用。其他机器先检出分支 `codex/exp-opq`，将前两处路径换成仓库根目录和训练环境的 Python。无需历史结果目录。模型权重必须已缓存在本机。

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'C:\Users\16125\.codex\worktrees\bolt-opq\llmluoshuan'
$py = 'C:\Users\16125\Desktop\llmluoshuan\.venv-train\Scripts\python.exe'

function Invoke-BoltOpq {
    & $py -B -X utf8 -u tools/pilot_opq.py @args
    if ($LASTEXITCODE -ne 0) { throw "O/P/Q failed: $args" }
}

Invoke-BoltOpq plan
Invoke-BoltOpq check
Invoke-BoltOpq quick --size 4b
Invoke-BoltOpq all --size 4b
Invoke-BoltOpq all --size 1.7b
Invoke-BoltOpq report

$dir = 'runs\three_stage\base-opq-v1'
$r = Get-Content "$dir\report.json" -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $r.complete -or $r.pending -ne 0 -or $r.planned -ne 432 -or $r.done -ne 432 -or $r.paired -ne 216) {
    throw 'Incomplete O/P/Q results'
}
$r | Select-Object primary,complete,planned,done,pending,paired,calls
Get-Content "$dir\report.md" -Encoding UTF8
```

- `plan` 用 CPU 列出题量和进度。`check` 检查 CUDA、BF16、模型缓存、分词器及量化依赖，不做生成。
- `quick --size 4b` 先跑 pilot-0008、swap-10、nested-01 三对。预期完成 18 个方法结果。运行中断后同标签重跑上述命令，已保存的有效记录和无效回答都不会被重算。
- `all` 默认按 4B、1.7B 顺序执行，也可用 `o`、`p` 或 `q` 取代 `all`。例如 `Invoke-BoltOpq p --size 4b`。两模型共用同一个标签，勿并发写入。独立重复时给所有命令附加 `--tag v2`，并同步改结果目录。
- `report` 从每次调用的原始 JSON 复算统计，不加载模型。报告生成后请保留两份模型清单和全部原始记录。回传 `report.md`、`report.json`、`details.jsonl`、`pairs.jsonl` 即可分析。正式推理或归档另行执行。

## 如何理解题目

在该实验的四批规则中，同批操作不限先后。若后续某步批次更小，当前操作已提前。最早提前的操作为 i，后续第一次出现比它更小的批次为证据 j。例如 `pilot-0008-2` 的前十步为 `1 1 1 1 1 2 2 2 2 1`，i=6、j=10。应找第 6 步的第 3 行第 3 列螺栓。

|分组|合规 / 违规|检验内容|
|---|---|---|
|pilot|12 / 12|沿用 LMN 多处乱序原题|
|swap|12 / 12|沿用 LMN 单次对调题，覆盖中后段首违|
|nested|12 / 12|新增多次下降题。第一次下降先证明另一处违规，之后才出现首违的证据|

原 48 条序列不变。全部 72 条中有 62 种批次输入，统计单位为题号。新增合规题对同一块模拟板按批次稳定排序。违规题中嵌入连续的中批、高批、中批、低批区间。例如 `nested-01-1` 开头为 `1 1 2 3 2 1`，第 5 步证明第 4 步提前，第 6 步才证明第 3 步提前。生成时用两种算法核对标注。这些模拟分区只用于测试时序能力。

## 三种方法

**O 候选辨别。** 只在 36 条违规序列上进行，告知模型存在违规，每条分别提供两组二选一候选。第一组是 i 与 j，永远选较小步号就能全对。第二组是 i 与一个干扰项，18 道使用更早的正常步，18 道使用更晚的违规步且排除 j。各分组内正确选项 A/B 各半，两个模型顺序相同。优先看干扰组和同序列两问均对。这里提供了正确候选，不能与 P/Q 的独立定位命中率直接比较。

**P 先判合规再二分。** 每个模型独立复用 M 的首问模板。判合规就结束，判违规则从 [1,64] 开始。每次给出全部 64 步，问前 k 步中是否存在某一步，其后任意一步批次更小，证据允许出现在 k 之后。回答有则保留左半，否则保留右半。只用模型回答选择分支，错答也继续，格式无效立即停下并计入无效。正常路径恰好 6 问，例题的正确路径依次查 32、16、8、4、6、5。逐问保存并按回答回放，排查断链或不匹配的记录。

**Q 区间定位。** 仅合并相邻且同批的操作，保留原始闭区间及批次。模型一次返回最早违规区间起点或合规的 null。若报到区间内部，仍按实际返回步号评分，另记 `nonstart`，不自动纠正。

## 验收与分析

- 每模型 O 有 72 个二选一结果，P、Q 各 72 条序列，共 216 个结果。双模型 `planned=done=432`、`pending=0`、`paired=216`、`complete=true`。完成仅表示已回答，仍需检查无效数。实际调用为 432 加 P 的区间问答次数。若两模型各判 36 条违规且每条都走完 6 问，共 864 次。每模型 `calls_by_stage.p` 应等于六轮 `asked` 之和。
- 首看 `models.4b.methods.p` 和 `q` 的 `first_ok/36`、`compliant_ok/36`、误报、漏判、无效。比较上一轮用 `lmn.first_ok/24`，新增题用 `splits.nested.first_ok/12`。合规和违规均正确的题对数为 `pairs_ok`。O 单看 `groups.foil.correct/36` 与 `both_ok/36`。再用 `comparison` 和 `pairs.jsonl` 比较两模型同题差异。
- P 的 `gate_ok` 记录首问答对数，`rounds` 记录实际到达各轮的问答数、正确数和真实违规题首次出错数，首次无效也算出错。单题 `path` 保留实际中点、判断与对应标准，`first_wrong_round` 指首个错误轮次。程序回查 `rule_first_ok` 和首问加程序 `gate_rule_first_ok` 是单独的工程对照，使用与标注等价的已知批次规则，不计入大模型命中。
- `details.jsonl` 中 P/Q 的 `verified_witness` 是针对预测步号查出的最早后续证据，`mapped_rc` 和 `mapped_xy` 是该步的行列和模拟坐标。O 用 `trial` 对应原题，`steps` 按 A、B 排列。模型清单固定提示版本、题集与问题哈希、模型环境。原始调用按模型分为 `o/`、`gate/`、`p/`、`q/` 四个目录。
