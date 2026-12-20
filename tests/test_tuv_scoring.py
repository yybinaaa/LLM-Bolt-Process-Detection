"""Unit checks for masked labels, diagnostics and checkpoint selection."""
import unittest

from boltcheck.stages.tuv_protocol import parse_final
from boltcheck.stages.tuv_score import best_checkpoint, score_row, summarize
from tools.tuv_fit import Encoding


class PlainTokenizer:
    eos_token_id = 65535

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\nassistant\n"

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(x) for x in text]}

    def decode(self, ids, **kwargs):
        return "".join(chr(x) for x in ids)


class TuvScoringTests(unittest.TestCase):
    def test_completion_only_mask_and_hard_length_bound(self):
        row = dict(id="example", prompt="batch", response='{"compliant":true}')
        tokenizer = PlainTokenizer()
        encoder = Encoding(tokenizer, {"max_length":128, "max_new_tokens":64})
        p, a = encoder.ids(row)
        features = encoder.features(row)
        self.assertEqual(features["input_ids"], p+a)
        self.assertEqual(features["labels"], [-100]*len(p)+a)
        self.assertEqual(a[-1], tokenizer.eos_token_id)
        tiny = Encoding(tokenizer, {"max_length":16, "max_new_tokens":64})
        with self.assertRaisesRegex(ValueError, "超出"):
            tiny.features(row)

    def test_checkpoint_ties(self):
        high = dict(first_ok=10, false_alarm=1, joint_ok=8)
        self.assertEqual(best_checkpoint({1875:high, 625:high, 1250:dict(high,false_alarm=2)}), 625)
        self.assertEqual(best_checkpoint({625:high,1875:dict(high,joint_ok=9)}), 1875)
        self.assertEqual(best_checkpoint({625:high,1875:dict(high,false_alarm=0,joint_ok=0)}), 1875)

    def test_final_fields_remain_separate_from_bounds(self):
        t = dict(id="pilot-0008-2", split="opq", source="pilot", recipe="frozen", unseen_combo=False,
                 gap=4, target=dict(compliant=False,first_step=6,evidence_step=10), first_rc=[3,3],
                 cells=[[1,1]]*64, bounds=[[6,10],[11,9],[32,31]])
        out = dict(finish_reason="stop", latency_s=1, completion_tokens=25, peak_mib=16,
                   text='{"bounds":[[6,10],[11,9],[32,31]],"compliant":false,"first_step":7,"evidence_step":10}')
        row = score_row(t, parse_final(out, bounds=True), out, "u")
        self.assertTrue(row["bounds_exact"])
        self.assertFalse(row["bounds_self_consistent"])
        self.assertFalse(row["first_ok"])
        self.assertEqual(summarize([row])["positions"]["1-8"]["late_by_one"], 1)
        bad = dict(out, text=out["text"].replace(":7", ":64"))
        invalid = score_row(t, parse_final(bad, bounds=True), bad, "u")
        self.assertTrue(invalid["step64"])
        self.assertEqual(invalid["status"], "invalid")
        self.assertIsNone(invalid["first_step"])
