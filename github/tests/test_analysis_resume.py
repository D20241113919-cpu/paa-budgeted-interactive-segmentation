"""Constructed lifecycle only, not research values."""
import json,tempfile,unittest
from pathlib import Path
from paaeval.analysis_resume import AnalysisCases,lock_settings
class Resume(unittest.TestCase):
    def test_persist_and_refuse_changed_or_corrupt(self):
        settings=lock_settings(manifest_sha256='fixture',inventory=[['fixture','one']],models=['a','b'],
                               draws=20,bootstrap=10,toolchain={'fixture':'v1'})
        with tempfile.TemporaryDirectory() as td:
            key=['fixture',['a','b'],'P1',1]
            d={'target':'fixture','model_set':['a','b'],'policy':'P1','round':1,'stratum_count':3}
            xs=[{'target':'fixture','model_set':['a','b'],'policy':'P1','clicks':1,'budget':b} for b in (6,9,15)]
            with AnalysisCases(td,settings) as x:
                self.assertIsNone(x.get(key))
                x.put(key,d,xs)
                with self.assertRaises(BlockingIOError):
                    with AnalysisCases(td,settings):pass
            with AnalysisCases(td,settings) as x:
                self.assertEqual(x.get(key),{'descriptive':d,'comparisons':xs})
                p=x.location(key);broken=json.loads(p.read_text());broken['data']['descriptive']['stratum_count']=5
                p.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):x.get(key)
            with self.assertRaisesRegex(RuntimeError,'different inputs'):
                with AnalysisCases(td,{**settings,'draws':30}):pass
if __name__=='__main__':unittest.main()
