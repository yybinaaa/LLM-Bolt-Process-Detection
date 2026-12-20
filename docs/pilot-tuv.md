# T、U、V 同题首违定位

本实验针对已知批次的时序定位。T 监督最终合规与首违、证据字段。U 先监督三组阈值边界统计，再监督相同的最终字段。V 把每例的第三次曝光换成一项辅助题，评测时沿用 T 的直接答案提示。三组共享 5000 条底层训练序列。各组 15000 个样本次、1875 个优化步，625 步保存一次。

## 6001 上准备和试跑

在独立工作树运行，所用 Python 是现有训练环境。将 HF_HUB_CACHE 指向已核验的本地基础模型快照缓存。

~~~bash
export TOKENIZERS_PARALLELISM=false
PYTHONPATH=src "$TUV_PY" -B -m unittest discover -s tests -p 'test_tuv*.py' -v
"$TUV_PY" -B -X utf8 tools/build_tuv_data.py --derive-training
for size in 4b 1.7b; do
    "$TUV_PY" -B -X utf8 tools/tuv_fit.py audit --size "$size"
done
for size in 4b 1.7b; do
    "$TUV_PY" -B -X utf8 tools/tuv_fit.py smoke --size "$size" --group u
done
~~~

生成器按合规、单处扰动、多处扰动、远距离证据及易混淆各自产生数据。原始批次频数组表示板及家族，筛掉与 OPQ 相同的可见输入，并隔离各家族。两个标注算法逐题比较。检查数据、训练配额及 tokenizer 审计文件。

## 正式训练及验收

~~~bash
bash tools/run_tuv_6001.sh 4b
# 完成 4B 汇报后，使用同一块卡继续。
bash tools/run_tuv_6001.sh 1.7b
~~~

每组从相同基础模型独立开始。续训读取最近保存完整的检查点。选权只用冻结的 500 条验证集，按首违命中、较少误报、联合命中及较早检查点依次决胜。每个尺寸的 B0、B0-U、T、U、V 各评 1000 条独立测试和 72 条 OPQ 回归。逐题记录在同一配置下可续评。

保存检查点时核对适配器、优化器、调度器、随机数状态和 Trainer 步号，再写入文件哈希。续训前复核标记和哈希，保留未核验的目录供排查。Trainer 预先计算固定参数数量并沿用原 FLOP 公式，避免每个微批反复遍历模型。

结果目录为 runs/three_stage/tuv-v1。报告中的第 1～8 步与第 9～63 步均按真实首违步分组。原始生成、权重与检查点保存在 6001，公开分支可归档配置、校验值、测试日志、报告及结构化结果。
