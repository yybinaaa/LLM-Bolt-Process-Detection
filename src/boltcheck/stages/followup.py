"""Three paired checks against a completed 1.7B pilot, without rerunning restoration."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from boltcheck.rectgrid import Layout

from .cases import datasets, zones
from .local import MODELS
from .protocol import LIMITS, TEXT, compact, zone_prompt
from .replay import compare
from .runner import capture, digest, interpret, items, read_records, save


@dataclass(frozen=True)
class Trial:
    stage: str
    profile: str
    limit: int
    example: bool = False


TRIALS = {
    "base-zone": Trial("zone", "base", LIMITS["zone"]),
    "example-zone": Trial("zone", "pipeline", LIMITS["zone"], True),
    "long-judge": Trial("standard", "pipeline", 1536),
}


def with_example(z, original):
    """A rule-matched 4x4 example, never the 8x8 evaluation grid."""
    small = Layout(4, 4)
    description = TEXT[z["rule"]]["pilot"][z["wording"]]
    example = zone_prompt(small.name, description)
    answer = compact({"grid": zones(small, z["rule"])})
    return f"示例题\n{example}\n示例答案\n{answer}\n\n请回答下面的新题\n{original}"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class PilotControl:
    """Require the same validated pilot and model settings in subsequent experiments."""

    def __init__(self, source: Path, destination: Path):
        source = source.resolve()
        self.root = destination.resolve()
        if self.root.is_relative_to(source) or source.is_relative_to(self.root):
            raise ValueError("补充实验与首轮结果必须使用独立目录")
        replay = compare(source)
        if not replay["match"] or replay["split"] != "pilot":
            raise ValueError("首轮试跑未通过只读重放核验")
        self.data = datasets()["pilot"]
        self.baseline = read_records(self.data, source)
        meta = _json(source / "manifest.json")
        config = meta["config"]
        if (config.get("model") != MODELS["1.7b"] or config.get("profile") != "pipeline"
                or not config.get("adapters", {}).get("shared") or config.get("do_sample") is not False
                or config.get("thinking") is not False or meta["limits"]["judge"] != 384):
            raise ValueError("需要原第 5 组 Qwen3-1.7B、贪心解码且判步上限为 384 的试跑")
        self.control = config
        self.fingerprint = digest([meta, self.baseline["zone"], self.baseline["standard"]])

    def expected_config(self, profile):
        if profile == "base":
            return dict(self.control, profile="base", adapters={})
        return self.control

    def verify_model(self, backend, profile):
        expected = self.expected_config(profile)
        changed = sorted(k for k in set(expected) | set(backend.config) if expected.get(k) != backend.config.get(k))
        if changed:
            raise ValueError("运行环境或权重与首轮不一致，请核对 " + ", ".join(changed))


class FollowUp(PilotControl):
    """The original manifest and prompts are read-only controls for all three runs."""

    def __init__(self, source: Path, destination: Path):
        super().__init__(source, destination)
        self.answers = {}
        self.prompts = {}
        for name, trial in TRIALS.items():
            pool = items(self.data, trial.stage)
            keys = list(pool)
            random.Random(f"{self.data['seed']}-{trial.stage}").shuffle(keys)
            prompts = {}
            for key in keys:
                old = self.baseline[trial.stage][key]
                if not old["output"] or not old["prompt"]:
                    raise ValueError(f"首轮对照缺少原始调用 {key}")
                prompt = old["prompt"]
                prompts[key] = with_example(pool[key][0], prompt) if trial.example else prompt
            self.prompts[name] = prompts
            self.answers[name] = self._load(name)

    def _manifest(self, name):
        trial = TRIALS[name]
        return dict(version="pilot-followup-v1", trial=name, baseline_sha256=self.fingerprint,
                    stage=trial.stage, max_new_tokens=trial.limit, prompt_sha256=digest(self.prompts[name]),
                    config=self.expected_config(trial.profile))

    def _load(self, name):
        folder = self.root / name
        saved = {}
        if not folder.exists():
            return saved
        meta = folder / "manifest.json"
        if not meta.is_file() or _json(meta) != self._manifest(name):
            raise ValueError(f"已有配置与本次不符，请另选 --tag。{folder}")
        stage = TRIALS[name].stage
        for key, prompt in self.prompts[name].items():
            path = folder / (key + ".json")
            if not path.exists():
                continue
            rec = _json(path)
            signature = rec.pop("sha256", None)
            if (signature != digest(rec) or rec["id"] != key or rec["stage"] != stage or rec["blocked"]
                    or rec["prompt"] != prompt or not rec["output"]):
                raise ValueError(f"记录或输入不一致。{path}")
            parsed = interpret(rec["output"], stage, "8x8", True)
            if any(rec[k] != parsed[k] for k in ("status", "parsed")):
                raise ValueError(f"解析结果不一致。{path}")
            saved[key] = rec
        return saved

    def run(self, name, backend, *, quick=False):
        trial = TRIALS[name]
        self.verify_model(backend, trial.profile)
        folder = self.root / name
        save(folder / "manifest.json", compact(self._manifest(name)) + "\n", immutable=True)
        prompts = self.prompts[name]
        if quick and name == "long-judge":
            # The same sequence under two rules, with opposite ground truth.
            ids = {q["id"] for q in self.data["cases"][0]["tasks"]}
            prompts = {k: v for k, v in prompts.items() if k in ids}
        saved = self.answers[name]
        for key, prompt in prompts.items():
            if key in saved:
                continue
            rec = capture(folder / (key + ".json"), trial.stage, key, "8x8", prompt, [],
                          backend, trial.limit, pilot=True)
            saved[key] = rec
            print(f"{name}  {len(saved)}/{len(self.prompts[name])}  {key}  {rec['status']}  "
                  f"{rec['output']['completion_tokens']} tokens  {rec['error'] or ''}", flush=True)
