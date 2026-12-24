"""Constructed schema-only tests, not registration or evidence of inference."""
import csv,io,unittest
from scripts.prepare_rights_filtered_click_metrics import RAW,SAFE,verified_stream
from paaeval.common import RULES

fixture=[{"dataset":"davis","stratum":"source video name not for output","id":"private specimen path",
          "points":[[0,0]],"shape":[1,1]}]

def input_rows():
    r=fixture[0]
    return [[r['dataset'],r['stratum'],r['id'],'sam2-tiny','cpu',p,s,0,k,k,'0.5003']
            for p,s in sorted(RULES)
            for k in range(1,11)]

def table(rows,header=RAW):
    f=io.StringIO()
    w=csv.writer(f);w.writerow(header);w.writerows(rows);f.seek(0)
    return csv.DictReader(f)

class ClickMetrics(unittest.TestCase):
    def test_typed_whitelist_and_exact_numeric_strings(self):
        rows=input_rows()
        ans=list(verified_stream(table(rows),fixture,['sam2-tiny']))
        self.assertEqual(len(ans),110)
        self.assertEqual(len(ans[0]),len(SAFE))
        self.assertNotIn(fixture[0]['id'],str(ans))
        self.assertNotIn(fixture[0]['stratum'],str(ans))
        self.assertEqual([x[-1] for x in ans],['0.5003']*110)
        self.assertEqual(set(x[2] for x in ans),{1})
    def test_unrecognized_columns_duplicate_or_missing_refused(self):
        x=input_rows()
        with self.assertRaisesRegex(ValueError,'schema'):
            list(verified_stream(table(x,RAW+('dummy raw point',)),fixture,['sam2-tiny']))
        with self.assertRaisesRegex(ValueError,'Unexpected, duplicate'):
            list(verified_stream(table([x[0]]+x),fixture,['sam2-tiny']))
        with self.assertRaisesRegex(ValueError,'ended'):
            list(verified_stream(table(x[:-1]),fixture,['sam2-tiny']))
    def test_invalid_scientific_values_do_not_pass(self):
        x=input_rows()
        x[3][-1]='NaN'
        with self.assertRaisesRegex(ValueError,'numerical output'):
            list(verified_stream(table(x),fixture,['sam2-tiny']))
