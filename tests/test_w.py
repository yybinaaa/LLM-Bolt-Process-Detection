import unittest
from types import SimpleNamespace
import torch

from tools.pilot_w import batch, dpo, logps
from boltcheck.stages.w_pairs import prediction, check_pair
from boltcheck.stages.protocol import compact


class Checks(unittest.TestCase):
    def test_direction(self):
        initial = torch.zeros(2, requires_grad=True)
        loss = dpo(initial, torch.zeros(2))
        loss.backward()
        self.assertLess(initial.grad[0],0)
        self.assertGreater(initial.grad[1],0)
        self.assertLess(dpo(torch.tensor([1.,0.]),torch.zeros(2)),loss)

    def test_labels(self):
        r = dict(id="pair",sequence=[2,1]+[2]*20+[3]*20+[4]*22,chosen=compact(prediction(1,2)),
                 rejected=compact(prediction()))
        check_pair(r)
        with self.assertRaises(ValueError):
            check_pair(dict(r,chosen=r["rejected"],rejected=r["chosen"]))

    def test_tail(self):
        rows = [dict(input_ids=[1,2,3,4,5],labels=[-100,-100,-100,4,5],attention_mask=[1]*5),
                dict(input_ids=[1,2,3,5],labels=[-100,-100,-100,5],attention_mask=[1]*4)]
        b = batch(rows,0)
        self.assertEqual(b["labels"][1].tolist(),[-100,-100,-100,5,-100])
        values = torch.randn(2,5,6)
        def fake(logits_to_keep, **kwargs):
            return SimpleNamespace(logits=values[:,-logits_to_keep:])
        expected = torch.log_softmax(values,-1)
        torch.testing.assert_close(logps(fake,b),torch.stack([
            expected[0,2,4]+expected[0,3,5],expected[1,2,5]]))


if __name__=="__main__":
    unittest.main()
