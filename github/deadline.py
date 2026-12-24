from pathlib import Path
import sys,json,numpy as np,pandas as pd
out=Path(sys.argv[1])
q=json.load(open(out/'deadline.json'));data=[]
for ctx in q['contexts']:
 for mode,e in ctx['checked'].items():
  n=e['draws'];on=e['on_time_count']
  assert e['correct_on_time_count']+e['wrong_on_time_count']==on==n-e['no_valid_choice_deadline_count']
  r=e['on_time_reporting']
  data.append([ctx['target'],ctx['clicks'],ctx['cap_s'],mode,n,on,e['correct_on_time_count'],e['wrong_on_time_count'],n-on,e['practically_wrong_on_time_count'],r['all_pairs_rms_rmse_iou'],r['selection_regret_iou']])
d=pd.DataFrame(data,columns='target click cap method attempts timely correct wrong late practical rmse regret'.split())
d.to_csv(out/'trace.csv',index=False)
def agg(g):
 x=g[['attempts','timely','correct','wrong','late','practical']].sum()
 x['rmse']=np.sqrt(np.sum(g.rmse**2*g.timely)/x.timely)
 x['regret']=np.sum(g.regret*g.timely)/x.timely
 return x
summ=pd.DataFrame({m:agg(g) for m,g in d.groupby('method')}).T
summ.to_csv(out/'trace_summary.csv');print(summ.to_string())
