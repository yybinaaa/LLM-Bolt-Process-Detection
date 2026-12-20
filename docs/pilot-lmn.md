# L、M、N 首次违规定位实验

主测 Qwen3-4B-Instruct-2507，对照 Qwen3-1.7B。两模型按顺序运行，使用相同的题目和评分，均不挂载 LoRA。版本与聊天模板也有差异，模型间的分差不能单独归因于参数量。

## 要找哪一步

给模型按步号排列的 64 条批次事件。沿用项目中的实验规则，同批顺序不限，较小批次必须先完成。若后面还有批次更小的操作，当前这一步已经提前。所有提前操作中步号最小的记为 i，能证明它提前的最早后续操作记为 j。

以 `pilot-0008-2` 为例，前十步批次是 `1 1 1 1 1 2 2 2 2 1`。第 6 步第一次提前进入第 2 批，第 10 步出现第 1 批，故 i=6、j=10。实际要定位的是第 6 步对应的螺栓，即第 3 行第 3 列。单看第 9、10 步的相邻下降会把首违步找晚。

|方法|给模型的任务|如何得到结果|
|---|---|---|
|L 单独定位|一次回答 `first_step`|合规填 null，违规填最早提前操作的步号|
|M 先判后找|第一问复用 J 的 `compliant`，当模型判违规时再问 `first_step`|首问合规就结束。无效首问记无效。追问用完整序列和该模型的判断，不给正确答案|
|N 联合定位|一次回答 `first_step` 和 `evidence_step`|复用 H 的问法。分别评分首违步和最早证据，合规时两项都填 null|

每次调用均为新对话，使用本地 NF4/BF16、贪心解码、关闭思考、384 个新 token 上限。M 的分支由各自模型真实输出决定。整组评分保留漏判和无效回答，分母不随追问题数改变。

## 固定题集

- 原题 24 道，来自 12 段 8×8 安装序列，每段按两条规则计算出相反结论。12 道违规题的首违在第 1 至 8 步。重新生成 J 和 H 的原始提示，独立调用，便于新检出项目直接运行。
- 新题 24 道，共 12 对。每对使用同一块模拟板和相同分区，一条按批次完成，另一条交换两颗不同批次螺栓的操作顺序。首违步为 8、11、14、16、21、27、32、38、42、48、55、63，证据相隔 1、2、5 或 8 步。案例 `swap-10-1` 的首违在第 48 步，证据在第 53 步。
- 共 24 道合规、24 道违规，38 种不同的批次输入。初始顺序、批次数量和交换位置在 `src/boltcheck/stages/location_cases.py` 固定。两种独立算法核验标注。新分区为合成测试条件，只用于验证流程。
- 模型接收标准批次输入。程序根据预测步号在事件表中查出行列与模拟坐标，另查后面是否真的存在更小批次。校验结果不回填预测。本轮没有运行视频检测，也不评测从图片或原始坐标推断批次的能力。

## 执行命令

在项目根目录使用本机已安装 PyTorch、Transformers、PEFT、bitsandbytes、Accelerate 的 Python，准备支持 BF16 的 CUDA 显卡和两个模型的本地 Hugging Face 缓存。项目不需要历史 `runs` 目录。先执行 `plan` 可仅用 CPU 核对题量。

```powershell
python -B -X utf8 -u tools/pilot_lmn.py plan
python -B -X utf8 -u tools/pilot_lmn.py check
python -B -X utf8 -u tools/pilot_lmn.py all
```

`check` 核验模型与软硬件环境，不生成回答。`all` 先完成 4B 再跑 1.7B，复用已保存回答。若需分模型或分方法运行，可从下面的命令中选择。

```powershell
python -B -X utf8 -u tools/pilot_lmn.py quick
python -B -X utf8 -u tools/pilot_lmn.py all --size 4b
python -B -X utf8 -u tools/pilot_lmn.py all --size 1.7b
python -B -X utf8 -u tools/pilot_lmn.py l
python -B -X utf8 -u tools/pilot_lmn.py m
python -B -X utf8 -u tools/pilot_lmn.py n
python -B -X utf8 -u tools/pilot_lmn.py report
```

`quick` 先跑 pilot-0008 和 swap-10 两对，共 4 条序列。中断后继续执行原标签的 `all` 即可补齐。`report` 从逐题记录重新汇总，不调用模型。新一轮独立重复可指定 `--tag v2`。请勿并发写同一输出目录。

## 结果检查

默认输出到 `runs/three_stage/base-lmn-v1/`。`report.md` 为逐题对照，`report.json` 为汇总。每模型一份清单，`l/`、`gate/`、`m/`、`n/` 分开记录原始调用，包含完整输入、生成结果、token ID、耗时和显存。

- 完整实验应有 `done=planned=288`、`paired=144`、`pending=0`、`complete=true`。`details.jsonl` 每模型每方法每题一行，`pairs.jsonl` 每方法每题一对。
- 实际调用量为 288 加两模型的 M 追问次数，范围 288 至 384。两个模型各判 24 道违规时，合计 336 次。每个模型的 `calls_by_stage.m` 应等于 `methods.m.routed`。
- 优先比较 4B 各方法的 `first_ok/24`，同时核对 24 道合规题的误报和无效回答，再与 1.7B 按题号比较。分别查看 `splits.pilot` 与 `splits.swap`，尤其是证据出现较晚的 `delayed_first_ok`。`pairs_ok` 要求同一对中合规题正确且违规题首违步正确。
- `mapped_rc` 与 `mapped_xy` 是按模型报出的步号查到的行列和模拟坐标。`model_witness` 仅来自 N 的模型输出。`verified_witness` 是程序针对模型报告的步号查到的最早后续证据。N 的 `earliest_ok` 要求首违和最早证据同时命中。
