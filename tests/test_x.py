import unittest
from tools.pilot_x import (BOARD, build, by_step, ranks, locate, geometry, cache_key,
                           predict, table_answer, compact, score, grid_from_rc_events)


class TestX(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boards,cls.rules,cls.visible=build()

    def test_round_trip_and_pair(self):
        for b in self.boards:
            cells,state=geometry(b["coords"])
            self.assertEqual(state,"ok")
            self.assertEqual(grid_from_rc_events(cells,BOARD),b["grid"])
            labels=[locate(ranks(cells,self.rules[q["zone"]]["table"])) for q in b["tasks"]]
            self.assertEqual(sorted(bool(i) for i,j in labels),[False,True])
        self.assertEqual(self.boards,build()[0])

    def test_direction_ties_and_collision(self):
        points=[list(BOARD.coord_of(*p)) for p in BOARD.all_rc()]
        self.assertEqual(geometry(points)[0][1],(1,2))
        self.assertEqual(geometry(points)[0][8],(2,1))
        points[0][0]=20
        self.assertEqual(geometry(points)[1],"tie")
        points[9][0]=10
        self.assertEqual(geometry(points)[1],"collision")

    def test_strict_grids(self):
        def answer(grid,task="restore",reason="stop"):
            obj=dict(grid=grid)
            if task=="restore":
                obj.update(rows=len(grid),cols=len(grid[0]))
            return table_answer(dict(text=compact(obj),finish_reason=reason),task)
        grid=self.boards[0]["grid"]
        self.assertEqual(answer(grid),(by_step(grid),"ok"))
        self.assertEqual(answer([list(range(1,65))])[1],"shape")
        self.assertIsNone(answer([[1]*8]*8)[0])
        self.assertIsNone(answer([[5]*8]*8,"zone")[0])
        self.assertEqual(answer([[1]*8]*8,"zone")[1],"ok")
        self.assertIsNone(answer(grid,reason="length")[0])

    def test_block_and_own_lookup(self):
        def fail(*args):
            self.fail("blocked upstream reached judge")
        self.assertIsNone(predict(None,[[1]*8]*8,fail)[0])
        self.assertIsNone(predict(BOARD.all_rc(),None,fail)[0])
        b=self.boards[0]
        q=next(q for q in b["tasks"] if q["expected"]["first_step"])
        table=self.rules[q["zone"]]["table"]
        cells=by_step(b["grid"])
        i,j=locate(ranks(cells,table))
        other=i%64
        cells[i-1],cells[other]=cells[other],cells[i-1]
        r=score(b,q,0,"X2",cells,table,table,"ok","ok",ranks(cells,table),"model",("ok",i,j))
        self.assertTrue(r["rc_only"])
        self.assertFalse(r["full"])
        self.assertEqual((r["r"],r["c"]),cells[i-1])

    def test_cache(self):
        base=cache_key({"size":"4b","adapter":"v"},"judge","abc")
        for meta,task,prompt in [({"size":"4b","adapter":"t"},"judge","abc"),
                                 ({"size":"1.7b","adapter":"v"},"judge","abc"),
                                 ({"size":"4b","adapter":"v"},"zone","abc"),
                                 ({"size":"4b","adapter":"v"},"judge","xyz")]:
            self.assertNotEqual(base,cache_key(meta,task,prompt))


if __name__=="__main__":
    unittest.main()
