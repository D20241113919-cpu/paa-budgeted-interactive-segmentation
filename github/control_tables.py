"""Regenerate the single-checkpoint descriptive results from de-identified numeric arrays."""
import sys,numpy as np,pandas as pd
from pathlib import Path
from paaeval.common import ROUNDS,RULES
from paaeval.allocation import components,var_design,Stratum
folder=Path(sys.argv[1]);z=np.load(folder/'control.npz')
X=z['x'];domains=['original_coco','reserved_coco','davis','berkeley','grabcut']
labels=['Original COCO','Reserved COCO','DAVIS','Berkeley','GrabCut']
records=[];seedrows=[];gain=[];baseline={}
for i,(name,d) in enumerate(zip(labels,domains)):
 ix=np.flatnonzero(z['domain']==i)
 groups=[np.flatnonzero(z['groups']==g).tolist() for g in dict.fromkeys(z['groups'][ix])]
 Hh=len(groups)
 weights=np.array([len(g)/len(ix) if d in ['grabcut','berkeley'] else 1/Hh for g in groups])
 u=np.random.default_rng(10863).multinomial(Hh,np.ones(Hh)/Hh,size=500)*weights
 u/=u.sum(axis=1,keepdims=True)
 for p in ['P1','P2','P3']:
  pol=[j for j,(a,b) in enumerate(RULES) if a==p]
  paths=X[:,:,pol]
  for k in ROUNDS:
   c=paths[:,:,:,k-1,:]
   means=np.array([c[g].mean((0,1,2)) for g in groups])
   refs=weights@means
   byseed=weights@np.array([c[g,:,:,0].mean((0,1)) for g in groups])
   for a,s in zip(pol,byseed):seedrows.append([d,p,k,RULES[a][1],s])
   low,high=np.quantile(u@means[:,0],[.025,.975])
   comps=[components(c[g,...,0,None]) for g in groups]
   B,W,U=np.einsum('i,ij->j',weights,np.array(comps)[:,:,0])
   base=[name,p,k,*refs,low,high,B,W,U,byseed.min(),byseed.max()]
   for r in ['Wide','Deep']:
    parts=[(1,1) if len(g)>1 and r=='Wide' else (2,) for g in groups]
    var=sum(w*w*var_design(comp,Stratum('s',len(g),5,w,0),part)[0] for g,comp,w,part in zip(groups,comps,weights,parts))
    base.append(np.sqrt(var))
   records.append(base)
   if p=='P1':baseline[k]=means[:,0]
   else:
    delta=means[:,0]-baseline[k]
    gain.append([name,p,k,weights@delta,*np.quantile(u@delta,[.025,.975])])
for n,a,cols in [('single',records,'panel policy click iou actual share_s low high B W U seed_min seed_max two_broad two_deep'),('fixed_seeds',seedrows,'panel policy click seed iou'),('policy_delta',gain,'panel policy click delta low high')]:
 pd.DataFrame(a,columns=cols.split()).to_csv(folder/(n+'.csv'),index=False)
