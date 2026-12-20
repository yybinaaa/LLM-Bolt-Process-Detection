# R、S 首违定位

R 保留原始 64 步，询问前缀中的操作是否全部合规，允许使用前缀之后的证据。S 将前缀之后的批次排序，保留前缀不变，重新编号后复用 P 的整段合规模板。S 的每轮输入都从原始序列生成。在两种方法中，模型回答合规时搜索右半，回答违规时搜索左半。

本轮复用 O、P、Q 的 72 条序列。每款模型的 R、S 共用一次整段合规首问，随后独立二分。无效回答结束当前方法，已保存的分支可在同一标签下续跑。S 使用已知批次进行预处理，纯程序回查仅用于评分对照。

## 6001 执行

令 PY 指向现有推理环境的 Python，OPQ 指向已有的 base-opq-v1 目录。沿用预检通过的本地 Hugging Face 缓存。

~~~bash
PYTHONPATH=src "$PY" -B -m unittest discover -s tests -p test_rs.py -v
"$PY" -B -X utf8 -u tools/pilot_rs.py plan --baseline "$OPQ"
"$PY" -B -X utf8 -u tools/pilot_rs.py check --baseline "$OPQ"
"$PY" -B -X utf8 -u tools/pilot_rs.py quick --size 4b --baseline "$OPQ"
"$PY" -B -X utf8 -u tools/pilot_rs.py all --size 4b --baseline "$OPQ"
"$PY" -B -X utf8 -u tools/pilot_rs.py all --size 1.7b --baseline "$OPQ"
"$PY" -B -X utf8 -u tools/pilot_rs.py report --baseline "$OPQ"
~~~

正式结果保存在 runs/three_stage/base-rs-v1。完成状态为 288 条结果、144 对配对、待运行 0 条。真实调用数为 144 次共用首问加两个模型各自实际触发的 R、S 二分调用。原始记录保存每轮输入、输出与耗时，汇总数据记录中点、模型判断、标准判断及对应记录路径。P 的原始回答由上一轮结果提供。
