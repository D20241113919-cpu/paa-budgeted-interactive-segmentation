"""Synthetic validation fixtures only. These are never experimental evidence."""
from copy import deepcopy
import unittest

from paaeval.common import RULES, correction_seed
from paaeval.extension_readiness import ARMS, aligned_case


def built(rules):
    frame = {"shape": [10, 10], "dataset": "unit-fixture", "id": "not-study-data",
             "points": [[j, 0] for j in range(5)]}
    native = "native_logits/index.json"
    q = {"meta": {"model": "fixture", "manifest_sha256": "FIXTURE", "device": "cpu",
                  "policies": [list(pair) for pair in rules], "max_clicks": 10},
         "frame": frame, "decodes": [{}], "trajectories": [], "mask_count": 1,
         "mask_byte_stride": 13, "logits_record": {"lossless": True, "index": native}}
    members = {"mask_packbits.bin": 13, native: 1}
    if rules[0][0] == "P4":
        pol_native = "native_logits/p4_policy_index.json"
        q.update(p4_policy_output_index=pol_native, p4_policy_outputs=25)
        members[pol_native] = 1
    for p, s in rules:
        for j, (x, y) in enumerate(frame["points"]):
            closed_after = 2 if rules[0][0] == "P4" else 1
            steps = []
            for k in range(1, 11):
                closed = k > closed_after
                steps.append({"k": k, "mask_idx": 0, "iou": 0.2, "mask_sha256": "fixture",
                    "closed": "fixture terminal" if closed else None,
                    "new_click": None if closed else [x, y + k - 1, 1],
                    "decode_idx": None if closed else 0, "actual_clicks": min(k, closed_after),
                    "prng_step_seed": None if k == 1 else correction_seed(frame, j, p, s, k)})
            q["trajectories"].append({"policy":p, "seed":s, "start_index":j,
                                      "first_click":[x,y,1], "steps":steps})
    return frame, q, members


class ExtensionGateTest(unittest.TestCase):
    @staticmethod
    def align(q, frame, members, rules):
        return aligned_case(q, frame, "fixture", "FIXTURE", rules, members)

    def test_fixed_arms_and_horizons(self):
        f, q, idx = built(RULES)
        out = self.align(q, f, idx, RULES)
        self.assertEqual(out["paths"], 55)
        self.assertEqual(out["active_prediction_states"], 55)
        self.assertEqual(out["terminal_carried_states"], 495)
        for failure in ("click_missing", "repetition_missing", "seed_wrong", "duplicate_arm",
                        "mask_truncated", "wrong_first_image", "point_changed"):
            a, b = deepcopy(q), deepcopy(idx)
            if failure == "click_missing":
                a["trajectories"][0]["steps"].pop(8)
            elif failure == "repetition_missing":
                a["trajectories"].pop()
            elif failure == "seed_wrong":
                a["trajectories"][0]["steps"][2]["prng_step_seed"] += 1
            elif failure == "duplicate_arm":
                a["trajectories"][-1] = a["trajectories"][0]
            elif failure == "mask_truncated":
                b["mask_packbits.bin"] -= 1
            elif failure == "wrong_first_image":
                a["frame"]["image_encoded_sha256"] = "mismatch"
            elif failure == "point_changed":
                a["trajectories"][-1]["first_click"] = [0, 0, 1]
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                self.align(a, f, b, RULES)

    def test_p4_requires_own_native_source(self):
        rules = ARMS["p4"][2]
        f, q, idx = built(rules)
        self.assertEqual(self.align(q, f, idx, rules)["p4_required_native_events"], 25)
        with self.assertRaisesRegex(ValueError, "native index absent"):
            self.align(q, f, {k:v for k,v in idx.items() if "p4_policy" not in k}, rules)
        q["p4_policy_outputs"] -= 1
        with self.assertRaisesRegex(ValueError, "active P4"):
            self.align(q, f, idx, rules)
