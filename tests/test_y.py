import copy
import itertools
import random
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from boltcheck.stages.y_match import assignment, fit
from tools import pilot_y as y
from tools.pilot_y import x


class Checks(unittest.TestCase):
    def test_minimum_and_ties(self):
        rng=random.Random(62044)
        for n in range(1,8):
            for _ in range(8):
                cost=[[rng.randrange(5) for _ in range(n)] for _ in range(n)]
                sol,value,tied=assignment(cost)
                options=[(sum(cost[i][j] for i,j in enumerate(p)),p)
                         for p in itertools.permutations(range(n))]
                self.assertEqual(value,min(options)[0])
                self.assertEqual(tied,[i for i in range(n) if any(p[i]!=sol[i] for v,p in options if v==value)])
        self.assertEqual(len(assignment([[0]*4]*4)[2]),4)

    def test_geometry(self):
        coords=[[2.5+6.25*c,-3+11.5*r] for r in range(8) for c in range(8)]
        order,info=fit(coords)
        self.assertEqual(order,x.BOARD.all_rc())
        self.assertEqual((info["x0"],info["dx"],info["y0"],info["dy"],info["cost"]),(2.5,6.25,-3.,11.5,0.))
        coords[0][0]=coords[1][0]
        self.assertEqual(x.geometry(coords)[1],"tie")
        self.assertEqual(fit(coords)[1]["ambiguous_steps"],[1,2])
        coords[9][0]=2.5
        self.assertEqual(x.geometry(coords)[1],"collision")
        self.assertEqual(len(set(fit(coords)[0])),64)

    def test_permutation_and_isolation(self):
        b=x.read_json(y.OLD/"inputs.json")["boards"][0]
        points=b["xy"]["30"]
        original=fit(points)[0]
        perm=list(range(64))
        random.Random(62044).shuffle(perm)
        with patch.object(y,"zones",side_effect=AssertionError),patch.object(x,"locate",side_effect=AssertionError):
            self.assertEqual(fit([points[k] for k in perm])[0],[original[k] for k in perm])

    def test_choices(self):
        for order in y.CFG["orders"]:
            for i,letter in enumerate("ABC"):
                self.assertEqual(y.choice(dict(text=" "+letter+"\n",finish_reason="stop"),order)[0],order[i])
            for text,reason in [("a","stop"),("","stop"),("A.","stop"),("AB","stop"),("A","length")]:
                self.assertEqual(y.choice(dict(text=text,finish_reason=reason),order)[0],"invalid")
        rules=x.read_json(y.OLD/"inputs.json")["rules"]
        it=iter(["?","A","B"]*12)
        chosen,report=y.choose_rules(rules,lambda text:dict(text=next(it),finish_reason="stop",completion_tokens=1,latency_s=0.))
        self.assertEqual(report["invalid"],[12,0,0])
        self.assertTrue(all(t[0] is None for t in chosen.values()))
        def fail(*args):
            raise AssertionError("blocked")
        for cells,table in [(None,[[1]*8]*8),(x.BOARD.all_rc(),None)]:
            self.assertIsNone(x.predict(cells,table,fail)[0])

    def test_cache(self):
        meta={"size":"4b","weights":{"test":"fake"}}
        with TemporaryDirectory() as folder:
            rt=y.Runtime(meta,None,None,True)
            rt.root=Path(folder)/"new"
            rt.old=Path(folder)/"old"
            key=x.cache_key(meta,"judge","example")
            out=dict(text="{}",finish_reason="stop")
            y.save(rt.old/(key+".json"),x.compact(dict(key=key,output=out,sha256=y.digest([key,out]))))
            self.assertEqual(rt.ask("judge","example"),out)
            self.assertEqual(rt.ask("judge","example"),out)
            self.assertEqual((len(rt.reused),rt.hits["judge"],rt.generated),(1,1,0))
            rt.manifest=copy.deepcopy(meta)
            rt.manifest["weights"]["test"]="other"
            with self.assertRaises(ValueError):
                rt.ask("judge","example")


if __name__=="__main__":
    unittest.main()
