"""Constructed schema checks: no private example data, no release operation."""
import tempfile,unittest
from pathlib import Path
from scripts.prepare_rights_filtered_aggregate import aggregate_budget,validate_for_staging

class RightFilter(unittest.TestCase):
    def test_preserve_summary_not_raw_reference(self):
        source=dict(target='test',model_set=['a','b'],policy='P1',clicks=5,budget=10,pilot_trajectories=8,
                    pilot_source_strata=['unnecessary private marker'],reference_iou=[.2,.3],wide_minus_deep_CI=None,
                    raw_tokens=['synthetic marker only'],
                    results={'wide':{'metrics':{'rmse_gaps':[.01],'raw_mask_payload':'not allowed'},
                                     'recipe':{'allocations':[[1],[2]],'private_uri':'not allowed'}}})
        q=aggregate_budget(source)
        self.assertEqual(q['number_of_source_groups'],1)
        self.assertNotIn('pilot_source_strata',q)
        self.assertNotIn('raw_tokens',q)
        self.assertEqual(q['results']['wide']['recipe'],{'allocations':[[1],[2]]})
        self.assertEqual(q['results']['wide']['metrics'],{'rmse_gaps':[.01]})
    def test_no_aggregate_without_complete_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'complete matched'):
                validate_for_staging(Path(td))
if __name__=='__main__':unittest.main()
