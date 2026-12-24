"""Single-score design control for SimpleClick, independent of four-model ranking."""
from pathlib import Path
from paaeval.allocation import *
from paaeval.common import RULES,ROUNDS
import pandas as pd,numpy as np,sys
folder=Path(sys.argv[1]);z=np.load(folder/'control.npz')
x=z['x'];area=z['area'];domain=z['domain'];groups=z['groups'];images=z['images'];off=z['off']
D=['original_coco','reserved_coco','davis','berkeley','grabcut']
F=[0,0,1,2,2];records=[];sensitivity=[]
for p in ['P1','P2','P3']:
 sel=[j for j,(a,b) in enumerate(RULES) if a==p]
 for k in ROUNDS:
  values=x[:,:,sel,k-1,0]
  # Project onto a single scalar via the contrast y - 0. The zero column is
  # an algebraic origin, never a model. No selection statistics are computed.
  V={};S={};C={};W={}
  for i,d in enumerate(D):
   group=list(dict.fromkeys(groups[domain==i]));S[d]=[];W[d]=[]
   for g in group:
    ids=np.flatnonzero(groups==g);v=values[ids];t=str(g)
    w=len(ids)/(domain==i).sum() if i>=3 else 1/len(group)
    S[d].append(Stratum(t,len(ids),5,w,int(np.digitize(area[ids].mean(),[.12,.30])),0.,5*k))
    V[t]=np.stack((np.zeros_like(v),v),-1)
    C[t]=dict(encode=np.zeros(len(ids)),rollover=x[ids][:,:,sel,k-1,2])
    W[d].append((w,np.mean([values[j,off[j]==0].mean() for j in ids]),v.mean()))
  for i,d in enumerate(D):
   keys=[s for j,n in enumerate(D) if F[i]!=F[j] for s in S[n]]
   assert set(images[domain==i]).isdisjoint(set(images[np.isin(groups,[s.key for s in keys])]))
   ss=S[d];H=len(ss);panels=[V[s.key] for s in ss]
   pil=pilot_fit([(s.key,s.tier,V[s.key]) for s in keys],2,[s.key for s in ss],measured_cost=C)
   comp=[components(a[...,1:]) for a in panels]
   sensitivity.append([d,p,k,sum(w*v for w,t,v in W[d]),sum(w*t for w,t,v in W[d]),np.mean([values[(images==im)&(domain==i)].mean() for im in np.unique(images[domain==i])])])
   for b in [2,3,5]:
    for mode in METHODS:
     if mode=='pilot_model_selection':continue
     cap=b*H
     q=oracle_plan(ss,cap,'trajectories',comp) if mode=='oracle_variance' else plan(ss,mode,cap,pilot=pil)
     r=q.get('allocations')
     score=sum(s.weight**2*var_design(c,s,t)[0] for c,s,t in zip(comp,ss,r))**.5 if r else np.nan
     records.append([d,p,k,b,mode,cap,q.get('pilot_cost'),sum(map(sum,r)) if r else 0,score,q.get('reason',''),r])
pd.DataFrame(records,columns='panel policy click mult method cap pilot used rmse reason allocations'.split()).to_csv(folder/'single_plans.csv',index=False)
pd.DataFrame(sensitivity,columns='panel policy click reference remove_outside equal_photo'.split()).to_csv(folder/'sensitivity.csv',index=False)
