import unittest
import numpy as np
from paaeval.allocation import Stratum,var_design
from paaeval.paired_inference import equal_repeat_variance,paired_intervals,smooth_wall_frontier

class PairedInference(unittest.TestCase):
    def test_equal_repeat_frontier_matches_integer_formula(self):
        B,W,U=.017,.021,.002
        for m,r in [(1,3),(3,1),(3,2)]:
            s=Stratum("x",5,6,1,0)
            self.assertAlmostEqual(float(var_design(np.array([[B],[W],[U]]),s,(r,)*m)[0]),
                                   equal_repeat_variance(B,W,U,5,6,m,r))
        self.assertLess(equal_repeat_variance(B,W,U,5,6,3,1),equal_repeat_variance(B,W,U,5,6,1,3))
        self.assertEqual(smooth_wall_frontier(B,W,U,5,6,10,1,0,1)["regime"],"most feasible images under bounds")
    def test_pair_shapes_and_identical_methods(self):
        rng=np.random.default_rng(1)
        sample={"stratum_estimates":rng.random((4,7,4)),"stratum_truths":rng.random((4,4))}
        z=paired_intervals(sample,sample,bs=15)
        self.assertEqual(len(z["pair_indices"]),6)
        self.assertEqual(z["by_pair_RMSE"],[[0.0,0.0]]*6)
        self.assertEqual(z["selection_regret"],[0.0,0.0])
