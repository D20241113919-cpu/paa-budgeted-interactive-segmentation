"""Constructed shape/sign tests only. No experimental data."""
import unittest
from paaeval.panel_diagnostics import summarize_core,ROUNDS,POLICIES

def shape():
    des=[]; comps=[]
    for p in POLICIES:
        for k in ROUNDS:
            des.append(dict(target='test',model_set=['m','n'],policy=p,round=k,
               means=[.5,.4] if p=='P1' else [.4,.5],model_pairs=[[0,1]],
               variance_components=[[.02],[.03],[0]],stratum_count=1))
            for cap in (2,3,5):
                w=dict(metrics={'rmse_gaps':[.01],'wrong_rate':.1,'regret':.001},
                       recipe={'allocations':[(1,1)],'pilot_cost':0})
                d=dict(metrics={'rmse_gaps':[.02],'wrong_rate':.2,'regret':.002},
                       recipe={'allocations':[(2,)],'pilot_cost':0})
                f=dict(metrics={'reason':'charged pilot'},recipe={'reason':'charged pilot','pilot_cost':8})
                comps.append(dict(target='test',model_set=['m','n'],policy=p,clicks=k,budget=cap,
                                  results={'wide':w,'deep':d,'pilot_model_selection':f},wide_minus_deep_CI=None))
    return des,comps

class TestPanelDiagnostics(unittest.TestCase):
    def test_reversal_and_accounting(self):
        x=summarize_core(*shape(),expected_domains=['test'])
        self.assertEqual(len(x['variance']),15)
        self.assertEqual(len(x['wide_vs_deep']),45)
        r=x['policy_comparisons'][0]
        self.assertTrue(r['paired_gaps'][0]['reversal_with_both_gaps_larger_than_0p01'])
        self.assertEqual(r['best_set'],{'P1':['m'],'P2':['n']})
        self.assertAlmostEqual(x['variance'][0]['descriptive_component_share']['between_image'],.4)
        self.assertAlmostEqual(x['wide_vs_deep'][0]['wide_minus_deep_pair_rms_rmse'],-.01)
        self.assertEqual(next(y for y in x['proposed_and_baseline_allocations'] if y['method']=='pilot_model_selection')['status'],'charged pilot')
    def test_refuse_incomplete(self):
        des,comps=shape()
        with self.assertRaisesRegex(ValueError,'complete'):
            summarize_core(des[:-1],comps,expected_domains=['test'])
        with self.assertRaisesRegex(ValueError,'Budget families'):
            summarize_core(des,comps[:-1],expected_domains=['test'])

if __name__=='__main__':unittest.main()
