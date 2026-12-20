"""Compliance-driven R/S searches over the frozen O/P/Q sequences."""
from __future__ import annotations

from .location import PairedRun, PairedSuite
from .opq import OpqRun
from .opq_cases import opq_trials
from .probes import Query, timeline_input, timeline_prompt

METHODS = ("r", "s")
VERSION = "pilot-rs-v1"
LENGTH = 64


def sorted_suffix(seq, mid):
    return list(seq[:mid]) + sorted(seq[mid:])


def rs_queries(trials):
    groups = {stage: {} for stage in ("gate", *METHODS)}
    for key, trial in trials.items():
        seq = trial.seq
        groups["gate"][key] = Query(trial.pair, timeline_prompt(seq, indexed=True, verdict_only=True),
                                    {"compliant": trial.first is None}, trial.rule)
        body = timeline_input(seq, indexed=True)
        for mid in range(1, LENGTH):
            query_id = f"{key}-{mid:02d}"
            expected = {"compliant": trial.first is None or trial.first > mid}
            r_prompt = (body + f"第1至第{mid}步的操作是否全部合规？"
                        f"检查这些操作时，仍须比较直到第64步的所有后续操作，包括第{mid}步之后的证据。"
                        '只输出一个 JSON 对象，唯一字段 "compliant" 为布尔值，'
                        '全部合规填 true，否则填 false。不要抄序列或解释。')
            s_prompt = timeline_prompt(sorted_suffix(seq, mid), indexed=True, verdict_only=True)
            groups["r"][query_id] = Query(trial.pair, r_prompt, expected, trial.rule)
            groups["s"][query_id] = Query(trial.pair, s_prompt, expected, trial.rule)
    return groups


class RsRun(PairedRun):
    version = VERSION
    tasks = {stage: "j" for stage in ("gate", *METHODS)}
    quick_pairs = OpqRun.quick_pairs

    def load_answers(self):
        for stage in self.tasks:
            saved = {path.stem for path in (self.root / stage).glob("*.json")}
            if saved - self.queries[stage].keys():
                raise ValueError(f"发现未知的 {stage} 回答")
            if stage in METHODS:
                self.selected[stage] = sorted(saved)
        super().load_answers()
        for method in METHODS:
            visited = {query for key in self.queries["gate"] for query in self.search(method, key)[2]}
            if visited != self.answers[method].keys():
                raise ValueError(f"{method.upper()} 存在断链或偏离搜索路径的回答")

    def search(self, method, key):
        """Replay only model decisions. Return status, prediction, visited and next query."""
        gate = self.answers["gate"].get(key)
        if gate is None:
            return "pending", None, [], None
        result = gate["result"]
        if result["parsed"] is None:
            return "gate_" + result["status"], None, [], None
        if result["parsed"]["compliant"]:
            return "ok", {"first_step": None}, [], None

        lo, hi, visited = 1, LENGTH, []
        while lo < hi:
            mid = (lo + hi) // 2
            query = f"{key}-{mid:02d}"
            saved = self.answers[method].get(query)
            if saved is None:
                return "pending", None, visited, query
            visited.append(query)
            result = saved["result"]
            if result["parsed"] is None:
                return result["status"], None, visited, None
            if result["parsed"]["compliant"]:
                lo = mid + 1
            else:
                hi = mid
        return "ok", {"first_step": lo}, visited, None

    def run_pair(self, backend, *, quick=False):
        super().run("gate", backend, quick=quick)
        keys = [k for k in self.queries["gate"] if not quick or self.quick_query("gate", k)]
        for method in METHODS:
            while True:
                following = [query for key in keys if (query := self.search(method, key)[3])]
                if not following:
                    break
                self.selected[method] = following
                super().run(method, backend)


class RsSuite(PairedSuite):
    def __init__(self, destination):
        trials = opq_trials()
        super().__init__(destination, trials, rs_queries(trials), RsRun)
