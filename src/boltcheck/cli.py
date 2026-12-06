"""命令行入口：boltcheck <命令>（或 python -m boltcheck <命令>）。

  generate     按配置生成数据集
  verify-data  校验数据集可复现、标签正确、配额满足
  show-prompt  打印某条样本在某组下的提示词
  show-sample  在终端把某条样本展开成 8×8 表格
  view         生成网页查看器（数据集，或某次运行的标准答案与模型复原对比）
  run          调用模型跑一组对照，结束后自动评测
  evaluate     重新评测一个运行目录
  pilot        按 configs/pilot.toml 依次跑完自动试跑清单（本地定时任务用）
  v2-judge     匹配已标准化的初拧事件并判步
  v2-extract   从文字记录提取初拧事件
  v2-benchmark 评测文字提取与端到端判步
  v2-export-sft 导出标注训练记录给 LoRA 脚本
  v2-detect    检测参考图中的螺栓安装位候选
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from boltcheck import __version__


def _cmd_generate(a) -> int:
    from boltcheck.dataset import generate, load_config, summarize, write_dataset

    cfg = load_config(a.config)
    out = Path(a.out or f"data/{cfg['version']}")
    if (out / "dataset.jsonl").exists() and not a.force:
        print(f"{out}/dataset.jsonl 已存在。数据集一旦用于正式实验就不应覆盖；确需重建请加 --force。")
        return 1
    records = generate(cfg)
    manifest = write_dataset(records, cfg, out)
    print(f"已生成 {len(records)} 条样本 -> {out}")
    print(f"sha256: {manifest['sha256']}")
    print(json.dumps(summarize(records), ensure_ascii=False, indent=2))
    return 0


def _cmd_verify(a) -> int:
    from boltcheck.dataset import verify

    problems = verify(a.data)
    if problems:
        print("校验未通过：")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"{a.data} 校验通过：哈希一致、可按配置复现、标签与规则程序一致、配额满足。")
    return 0


def _cmd_show_prompt(a) -> int:
    from boltcheck.dataset import load_dataset
    from boltcheck.prompts import build_prompt

    samples = {s["id"]: s for s in load_dataset(a.data)}
    sample = samples.get(a.id) if a.id else next(iter(samples.values()))
    if sample is None:
        print(f"找不到样本 {a.id}")
        return 1
    if a.group == "pipeline":
        from boltcheck.prompts import build_judge_prompt

        print("【第一阶段：复原】\n" + build_prompt("restore", sample))
        print("\n【第二阶段：判断】矩阵为模型第一阶段复原的结果，下面用标准答案示意：\n" + build_judge_prompt(sample["order_matrix"]))
    else:
        print(build_prompt(a.group, sample))
    return 0


def _cmd_show_sample(a) -> int:
    from boltcheck.dataset import load_dataset
    from boltcheck.viewer import describe_sample

    samples = load_dataset(a.data)
    picked = [s for s in samples if s["id"] in a.ids] if a.ids else samples[:1]
    if not picked:
        print(f"找不到样本 {' '.join(a.ids)}")
        return 1
    print("\n\n".join(describe_sample(s) for s in picked))
    return 0


def _cmd_view(a) -> int:
    from boltcheck.viewer import dataset_view_data, run_view_data, write_view

    if a.run:
        out = write_view(run_view_data(a.run), a.out or Path(a.run) / "view.html")
    else:
        out = write_view(dataset_view_data(a.data, a.ids), a.out or Path(a.data) / "view.html")
    print(f"已生成 {out}，用浏览器打开即可（不需要联网）。")
    return 0


def _cmd_run(a) -> int:
    from boltcheck.evaluate import evaluate_run
    from boltcheck.runner import resolve_backend, run_experiment

    if a.resume:
        meta = json.loads((Path(a.resume) / "meta.json").read_text(encoding="utf-8"))
        backend, info = resolve_backend(
            meta["backend"], meta.get("models_config"), meta.get("model"), meta.get("profile"), a.noisy_seed
        )
        group, data, limit, repeats = meta["group"], meta["dataset"]["path"], meta.get("limit"), meta["repeats"]
        ids = meta.get("ids")
    else:
        if not a.group:
            print("需要 --group（joint / restore / judge / pipeline）")
            return 2
        backend, info = resolve_backend(a.backend, a.models_config, a.model, a.profile, a.noisy_seed)
        group, data, limit, repeats = a.group, a.data, a.limit, a.repeats
        ids = a.ids
    if hasattr(backend, "check") and not a.skip_check:
        backend.check()
    run_dir = run_experiment(
        data, group, backend, info,
        out_root=a.out, limit=limit, repeats=repeats, resume_dir=a.resume, ids=ids,
        gpu_monitor=a.gpu_monitor, workers=a.workers, note=a.note,
    )
    metrics = evaluate_run(run_dir)
    print((run_dir / "report.md").read_text(encoding="utf-8"))
    print("实验日志行（正式实验请粘贴到 docs/experiment-log.md）：")
    print((run_dir / "log_row.md").read_text(encoding="utf-8"))
    print(f"逐条查看标准答案与模型复原：用浏览器打开 {run_dir / 'view.html'}")
    return 0 if metrics["n_outputs_found"] else 1


def _cmd_evaluate(a) -> int:
    from boltcheck.evaluate import evaluate_run

    for d in a.run_dirs:
        evaluate_run(d)
        print(Path(d, "report.md").read_text(encoding="utf-8"))
        print(Path(d, "log_row.md").read_text(encoding="utf-8"))
    return 0


def _cmd_pilot(a) -> int:
    from boltcheck.runner import load_pilot, run_pilot

    if a.dry_run:
        cfg = load_pilot(a.config)
        print(f"样本：{', '.join(cfg.get('ids') or []) or '全部'}" + (f"（limit={cfg['limit']}）" if cfg.get("limit") else ""))
        for i, r in enumerate(cfg["runs"], start=1):
            print(f"{i}. --group {r['group']} --model {r.get('model', cfg.get('model'))} --profile {r.get('profile')}  # {r.get('purpose', '')}")
        return 0
    results = run_pilot(a.config, a.models_config, a.data, a.out, a.gpu_monitor, a.skip_check)
    print("\n本次自动试跑：")
    for res in results:
        if res.get("error"):
            print(f"- 第 {res['index']} 项（{res['group']} · {res['profile']}）失败：{res['error']}")
        else:
            print(f"- 第 {res['index']} 项：{res['run_dir']}")
    print("\n实验日志行：")
    for res in results:
        if res.get("log_row"):
            print(res["log_row"])
    return 1 if any(res.get("error") for res in results) else 0


def _cmd_robust_generate(a) -> int:
    from boltcheck import robust

    cfg = robust.load_config(a.config)
    out = Path(a.out or f"data/{cfg['version']}")
    if (out / "dataset.jsonl").exists() and not a.force:
        print(f"{out}/dataset.jsonl 已存在。已用于实验的数据集不应覆盖；确需重建请加 --force。")
        return 1
    manifest = robust.write_dataset(robust.generate(cfg), cfg, out)
    print(f"已生成 {manifest['n']} 条样本 -> {out}")
    print(f"sha256: {manifest['sha256']}")
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))
    return 0


def _cmd_robust_verify(a) -> int:
    from boltcheck import robust

    problems = robust.verify(a.data)
    if problems:
        print("校验未通过：")
        for p in problems[:50]:
            print(f"- {p}")
        return 1
    print(f"{a.data} 校验通过：哈希一致、可按配置复现、标签与判断程序一致、每种布局样本数满足。")
    return 0


def _cmd_robust_baseline(a) -> int:
    """不用模型的对照：按坐标聚类排表，再由程序判断。"""
    from boltcheck import robust

    samples = robust.load_dataset(a.data)
    if a.limit:
        samples = samples[: a.limit]
    rows = [robust.score(s, robust.cluster_restore(s["coords"], a.ratio)) for s in samples]
    agg = robust.aggregate(rows)
    report = robust.format_report(agg, f"聚类排表对照（ratio={a.ratio}，{a.data}）")
    print(report)
    if a.out:
        Path(a.out).write_text(json.dumps({"method": "cluster", "ratio": a.ratio, "data": a.data,
                                           "aggregate": agg, "rows": rows}, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        print(f"已写入 {a.out}")
    return 0


def _cmd_robust_prompt(a) -> int:
    from boltcheck import robust

    samples = {s["id"]: s for s in robust.load_dataset(a.data)}
    s = samples[a.id] if a.id else next(iter(samples.values()))
    print(robust.build_restore_prompt(s))
    if a.answer:
        print("\n--- 标准答案 ---")
        print(json.dumps({"rows": s["rows"], "cols": s["cols"], "grid": s["grid"]}, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="boltcheck", description="高强螺栓初拧顺序判断实验")
    p.add_argument("--version", action="version", version=f"boltcheck {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="按配置生成数据集")
    g.add_argument("--config", default="configs/dataset_v1.1.toml")
    g.add_argument("--out", help="输出目录，默认 data/<版本>")
    g.add_argument("--force", action="store_true", help="覆盖已有数据")
    g.set_defaults(func=_cmd_generate)

    v = sub.add_parser("verify-data", help="校验数据集")
    v.add_argument("data", nargs="?", default="data/v1.1")
    v.set_defaults(func=_cmd_verify)

    s = sub.add_parser("show-prompt", help="打印提示词")
    s.add_argument("--data", default="data/v1.1")
    s.add_argument("--group", default="joint", choices=["joint", "restore", "judge", "pipeline"])
    s.add_argument("--id", help="样本 ID，默认第一条")
    s.set_defaults(func=_cmd_show_prompt)

    ss = sub.add_parser("show-sample", help="在终端把样本展开成 8×8 表格")
    ss.add_argument("ids", nargs="*", help="样本 ID，可给多个；默认第一条")
    ss.add_argument("--data", default="data/v1.1")
    ss.set_defaults(func=_cmd_show_sample)

    vw = sub.add_parser("view", help="生成网页查看器")
    vw.add_argument("--data", default="data/v1.1", help="数据集目录")
    vw.add_argument("--run", help="运行目录；给出时生成标准答案与模型复原的对比视图")
    vw.add_argument("--ids", nargs="*", help="只包含这些样本")
    vw.add_argument("--out", help="输出文件，默认 <数据集或运行目录>/view.html")
    vw.set_defaults(func=_cmd_view)

    r = sub.add_parser("run", help="跑一组对照并评测")
    r.add_argument("--group", choices=["joint", "restore", "judge", "pipeline"], help="joint=第2组 restore=第3组 judge=第4组 pipeline=第5组（先复原再判断）")
    r.add_argument("--backend", default="openai", choices=["openai", "baseline", "noisy"],
                   help="baseline=第1组程序规则基线；noisy=模拟错误输出，用于检查评测")
    r.add_argument("--models-config", default="configs/models.toml")
    r.add_argument("--model", help="configs/models.toml 中的模型名")
    r.add_argument("--profile", help="configs/models.toml 中的采样配置名")
    r.add_argument("--data", default="data/v1.1")
    r.add_argument("--limit", type=int, help="只跑前 N 条（试跑用）")
    r.add_argument("--ids", nargs="+", help="只跑这些样本（保持数据集中的顺序），可与 --limit 同用")
    r.add_argument("--repeats", type=int, help="覆盖配置中的重复次数")
    r.add_argument("--workers", type=int, default=1, help="并发请求数，默认 1（便于逐条记录显存）")
    r.add_argument("--gpu-monitor", action="store_true", help="用 nvidia-smi 记录峰值显存")
    r.add_argument("--resume", help="续跑一个中断的运行目录（只补跑缺失和出错的调用）")
    r.add_argument("--out", default="runs")
    r.add_argument("--note", default="", help="备注，写入 meta.json 和实验日志行")
    r.add_argument("--noisy-seed", type=int, default=0)
    r.add_argument("--skip-check", action="store_true", help="跳过运行前的服务连通性检查")
    r.set_defaults(func=_cmd_run)

    pl = sub.add_parser("pilot", help="按清单依次运行自动试跑（本地定时任务用）")
    pl.add_argument("--config", default="configs/pilot.toml")
    pl.add_argument("--models-config", default="configs/models.toml")
    pl.add_argument("--data", default="data/v1.1")
    pl.add_argument("--out", default="runs")
    pl.add_argument("--gpu-monitor", action="store_true", help="用 nvidia-smi 记录峰值显存")
    pl.add_argument("--skip-check", action="store_true", help="跳过运行前的服务连通性检查")
    pl.add_argument("--dry-run", action="store_true", help="只列出将要运行的各项，不调用模型")
    pl.set_defaults(func=_cmd_pilot)

    rg = sub.add_parser("robust-generate", help="生成复原稳健性数据集（v2.0-robust）")
    rg.add_argument("--config", required=True)
    rg.add_argument("--out")
    rg.add_argument("--force", action="store_true")
    rg.set_defaults(func=_cmd_robust_generate)

    rv = sub.add_parser("robust-verify", help="校验复原稳健性数据集")
    rv.add_argument("data")
    rv.set_defaults(func=_cmd_robust_verify)

    rb = sub.add_parser("robust-baseline", help="不用模型的对照：按坐标聚类排表后由程序判断")
    rb.add_argument("--data", default="data/v2.0-robust-test")
    rb.add_argument("--ratio", type=float, default=0.5, help="相邻差值大于 ratio × 最大差值处切开")
    rb.add_argument("--limit", type=int)
    rb.add_argument("--out")
    rb.set_defaults(func=_cmd_robust_baseline)

    rp = sub.add_parser("robust-prompt", help="打印稳健性复原提示词")
    rp.add_argument("--data", default="data/v2.0-robust-test")
    rp.add_argument("--id")
    rp.add_argument("--answer", action="store_true", help="同时打印标准答案")
    rp.set_defaults(func=_cmd_robust_prompt)

    e = sub.add_parser("evaluate", help="重新评测运行目录")
    e.add_argument("run_dirs", nargs="+")
    e.set_defaults(func=_cmd_evaluate)

    from boltcheck.v2_cli import register_commands

    register_commands(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1
