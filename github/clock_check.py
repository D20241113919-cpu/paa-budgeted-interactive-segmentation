"""Independent replay of locked time plans. No retuning when a deadline changes."""
import sys, numpy as np,pandas as pd,json
from pathlib import Path
from paaeval.allocation import Stratum,replay
from paaeval.common import RULES
z=np.load(Path(sys.argv[1])/'panel.npz');dst=Path(sys.argv[2])
Y=z['data'];E=z['setup'];G=z['group'];ds=z['domain']
rows=pd.read_csv(dst/'plans.csv').query('kind=="seconds"')
D=['original_coco','reserved_coco','davis','berkeley','grabcut']
out=[]
for (panel,pol,k),g in rows.groupby(['panel','policy','click'],sort=False):
 i=D.index(panel);ids=np.flatnonzero(ds==i)
 groups=[np.flatnonzero(G==t) for t in dict.fromkeys(G[ids])]
 specs=[Stratum(str(G[q[0]]),len(q),5,1/len(groups) if i<3 else len(q)/len(ids),0) for q in groups]
 sel=[j for j,(a,b) in enumerate(RULES) if a==pol]
 A=Y[:,:,:,k-1,0,:][:,:,sel];time=Y[:,:,:,k-1,2,:][:,:,sel].sum(-1);setup=E.sum(1)
 V=[A[q] for q in groups];P=[dict(encode=setup[q],rollover=time[q]) for q in groups]
 # Legacy replay export only exposes mean and overrun. Recover completion
 # quantiles with the same addressable draws and no policy changes.
 from paaeval.common import seed
 ix=np.arange(4000);blocks={}
 for s,v,u in zip(specs,V,P):
  rng=np.random.default_rng(seed(10792,'target-draw',s.key))
  ii=rng.random((4000,s.images)).argsort(axis=1)
  jj=rng.random((4000,s.images,5)).argsort(axis=2)
  kk=rng.integers(len(sel),size=jj.shape)
  K=ii[:,:,None]
  order=jj[ix[:,None],ii]
  choices=kk[ix[:,None,None],K,order]
  xx=v[K,order,choices]
  tt=u['rollover'][K,order,choices]
  blocks[s.key]=(np.cumsum(xx,2)/np.arange(1,6)[None,None,:,None],np.cumsum(tt,2)+u['encode'][ii][:,:,None])
 ref=sum(s.weight*a.mean((0,1,2)) for s,a in zip(specs,V))
 for r in g.itertuples():
  if r.feasible:
   costs=np.full(4000,float(r.pilot_seconds));scores=np.zeros((4000,4))
   for h,part in enumerate(json.loads(r.recipe)):
    x,t=blocks[specs[h].key];j=np.arange(len(part));a=np.array(part)-1
    costs+=t[:,j,a].sum(1)
    scores+=specs[h].weight*x[:,j,a].mean(1)
   loss=ref.max()-ref[scores.argmax(1)]
   assert abs(costs.mean()-r.seconds)<1e-7 and abs(np.quantile(costs,.95)-r.p95)<1e-7
   assert abs(np.mean((loss<=1e-12)&(costs<=r.cap))-r.correct)<1e-10
  for f in (.5,1,1.5,2,3):
   ok=(costs<=r.cap*f) if r.feasible else np.zeros(4000,bool)
   correct=np.sum(ok&(loss<=1e-12)) if r.feasible else 0
   out.append([panel,pol,k,r.mult,r.method,r.feasible,r.cap,f,int(ok.sum()),int(correct),int(ok.sum()-correct),int(4000-ok.sum())])
p=pd.DataFrame(out,columns='panel policy click mult method feasible cap factor complete correct wrong no_decision'.split())
p.to_csv(dst/'clock_check.csv',index=False)
print('PASS 1800 existing time-plan rows, observed mean and p95 costs and timely correctness for all scheduled plans.')
print(p.groupby(['method','factor']).correct.mean().unstack().div(40).round(3))
