"""Paired localization methods with a separate, model-controlled branch for M."""
from __future__ import annotations

import json
from pathlib import Path

from .cases import SEED
from .local import MODELS
from .location_cases import build_queries, build_trials
from .probes import LIMITS, QUICK_CASE, ProbeRun
from .runner import digest

SIZES = ("4b", "1.7b")
METHODS = ("l", "m", "n")
QUICK_PAIRS = (QUICK_CASE, "swap-10")


def _check_config(size, config):
    if (not isinstance(config, dict) or config.get("model") != MODELS[size]
            or config.get("profile") != "base" or config.get("adapters") != {}
            or config.get("thinking") is not False or config.get("do_sample") is not False
            or config.get("precision") != "nf4-bf16-double"
            or not config.get("snapshot") or not config.get("files")):
        raise ValueError(f"{size} 需要无适配器、关闭思考的本地 NF4 基础配置")


class PairedRun(ProbeRun):
    profile = "base"
    quick_pairs = QUICK_PAIRS

    def __init__(self, suite, size):
        self.size = size
        self.root = suite.root / size
        self.data = {"seed": SEED}
        self.queries = suite.queries
        self.selected = {s: list(pool) for s, pool in self.queries.items()}
        self.control = None
        manifest = self.root / "manifest.json"
        if manifest.is_file():
            self.control = json.loads(manifest.read_text(encoding="utf8"))["config"]
            _check_config(size, self.control)
        self.meta = dict(version=self.version, config=self.control, size=size,
                         cases_sha256=suite.cases_sha256, queries_sha256=suite.queries_sha256,
                         limits={s: LIMITS["d"] for s in self.tasks}, trace_tokens=True)
        self.load_answers()

    def verify_model(self, backend, profile):
        _check_config(self.size, backend.config)
        if self.control is None:
            self.control = dict(backend.config)
            self.meta["config"] = self.control
        super().verify_model(backend, profile)

    def quick_query(self, stage, key):
        return self.queries[stage][key].case_id in self.quick_pairs


class LocationRun(PairedRun):
    version = "pilot-lmn-v1"
    tasks = {"l": "l", "gate": "j", "m": "m", "n": "d"}

    def __init__(self, suite, size):
        super().__init__(suite, size)
        self._select_localizations()

    def _select_localizations(self):
        # Only use this model's strict gate output. Never branch on the expected answer.
        self.selected["m"] = [key for key in self.queries["m"]
                              if self.answers["gate"].get(key, {}).get("result", {}).get("parsed")
                              == {"compliant": False}]
        if set(self.answers["m"]) - set(self.selected["m"]):
            raise ValueError("发现没有对应违规判断的 M 定位回答")

    def run(self, stage, backend, *, quick=False):
        if stage not in METHODS:
            raise ValueError(f"未知实验 {stage}")
        if stage == "m":
            super().run("gate", backend, quick=quick)
            self._select_localizations()
        super().run(stage, backend, quick=quick)


class PairedSuite:
    def __init__(self, destination: Path, trials, queries, run_type):
        self.root = destination.resolve()
        self.trials = trials
        self.queries = queries
        self.cases_sha256 = digest({k: vars(t) for k, t in self.trials.items()})
        self.queries_sha256 = digest({s: {k: vars(q) for k, q in pool.items()} for s, pool in self.queries.items()})
        self.runs = {size: run_type(self, size) for size in SIZES}
        self.verify_pair()

    def verify_pair(self):
        a, b = (run.control for run in self.runs.values())
        if a and b:
            changed = [k for k in ("precision", "gpu", "packages", "thinking", "do_sample")
                       if a.get(k) != b.get(k)]
            if changed:
                raise ValueError("两模型运行环境不一致，请核对 " + ", ".join(changed))


class LocationSuite(PairedSuite):
    def __init__(self, destination: Path):
        trials = build_trials()
        super().__init__(destination, trials, build_queries(trials), LocationRun)
