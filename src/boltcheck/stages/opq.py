"""Model-routed binary localization, with deterministic replay after any saved turn."""
from __future__ import annotations

from .location import QUICK_PAIRS, PairedRun, PairedSuite
from .opq_cases import candidates, opq_queries, opq_trials

METHODS = ("o", "p", "q")
PROMPT_VERSION = "pilot-opq-v1"


class OpqRun(PairedRun):
    version = PROMPT_VERSION
    tasks = {"o": "o", "gate": "j", "p": "p", "q": "l"}
    quick_pairs = (*QUICK_PAIRS, "nested-01")

    def load_answers(self):
        # Read only existing files, then reject answers outside the replayed path.
        for stage in self.tasks:
            saved = {path.stem for path in (self.root / stage).glob("*.json")}
            if saved - self.queries[stage].keys():
                raise ValueError(f"发现未知的 {stage} 回答")
            if stage == "p":
                self.selected[stage] = sorted(saved)
        super().load_answers()
        visited = {q for key in self.queries["gate"] for q in self.search(key)[2]}
        if visited != self.answers["p"].keys():
            raise ValueError("P 存在未通过首问、断链或偏离模型搜索路径的回答")

    def search(self, key):
        """Return (status, prediction, visited, next question). No access to ground truth."""
        gate = self.answers["gate"].get(key)
        if not gate:
            return "pending", None, [], None
        result = gate["result"]
        if result["parsed"] is None:
            return "gate_" + result["status"], None, [], None
        if result["parsed"]["compliant"]:
            return "ok", {"first_step": None}, [], None

        lo, hi, visited = 1, 64, []
        while lo < hi:
            mid = (lo + hi) // 2
            q = f"{key}-{mid:02d}"
            row = self.answers["p"].get(q)
            if not row:
                return "pending", None, visited, q
            visited.append(q)
            result = row["result"]
            if result["parsed"] is None:
                return result["status"], None, visited, None
            if result["parsed"]["has_violation"]:
                hi = mid
            else:
                lo = mid + 1
        return "ok", {"first_step": lo}, visited, None

    def run(self, stage, backend, *, quick=False):
        if stage not in METHODS:
            raise ValueError(f"未知实验 {stage}")
        if stage != "p":
            return super().run(stage, backend, quick=quick)
        super().run("gate", backend, quick=quick)
        keys = [k for k in self.queries["gate"] if not quick or self.quick_query("gate", k)]
        while True:
            self.selected["p"] = [q for k in keys if (q := self.search(k)[3])]
            if not self.selected["p"]:
                break
            super().run("p", backend)


class OpqSuite(PairedSuite):
    def __init__(self, destination):
        trials = opq_trials()
        self.options = candidates(trials)
        super().__init__(destination, trials, opq_queries(trials, self.options), OpqRun)
