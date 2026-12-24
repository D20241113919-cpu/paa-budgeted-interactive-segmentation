import unittest
import numpy as np
from paaeval.sensitivity_analysis import summarize_by_domain
class FiniteSensitivity(unittest.TestCase):
    def test_no_outcome_based_duplicate_removal(self):
        keys=[("berkeley","a"),("berkeley","b"),("berkeley","c")]
        rows={k:{"points":[[0,0],[1,1]],"stratum":"0","rgb_sha256":'pair' if j<2 else 'c',
              "outside_gt_recorded_starts":[1] if j==2 else []} for j,k in enumerate(keys)}
        res={k:{"model":{"arr":{("P1",0,0):np.array([float(j)/4]),("P1",0,1):np.array([float(j+1)/4])}}} for j,k in enumerate(keys)}
        q=summarize_by_domain(rows,res,["model"],"P1",1)[0]
        self.assertEqual(q["cases"],3);self.assertEqual(q["distinct_rgb"],2)
        self.assertAlmostEqual(q["primary_group_weighted_iou"][0],.375)
        self.assertAlmostEqual(q["strictly_equal_rgb_weight_then_equal_target_within_rgb_iou"][0],.4375)
        self.assertAlmostEqual(q["group_weighted_excluding_only_inherited_offmask_starts_iou"][0],1/3)
        del res[keys[-1]]
        with self.assertRaises(ValueError):summarize_by_domain(rows,res,["model"],"P1",1)
