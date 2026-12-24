"""Historical comparison. Keep original three predictors separate from the ten-click data."""
import sys,json,pandas as pd,numpy as np
from pathlib import Path
from paaeval.allocation import *
folder=Path(sys.argv[1])
z=np.load(folder/'early.npz',allow_pickle=False)
Y,ds,G,im,A=[z[k] for k in ('Y','ds','grp','photo','area')]
assert Y.shape==(317,5,3,3) and len(set(im))==317
out=[];effects=[];gaps=[]
for j,endpoint in enumerate(('first','center','perturbed')):
 V={};specs=[]
 for i in range(3):
  keys=list(dict.fromkeys(G[ds==i]))
  assert len(keys)==[40,40,26][i]
  for t in keys:
   ids=np.flatnonzero(G==t)
   V[str(t)]=Y[ids,:,j,None,:]
   specs.append((i,Stratum(str(t),len(ids),5,1/len(keys),int(np.digitize(A[ids].mean(),[.12,.30])))))
 for i,d in enumerate(['original','reserved','davis']):
  ss=[s for u,s in specs if u==i];src=[s for u,s in specs if (u==2)!=(i==2)]
  assert set(im[ds==i]).isdisjoint(im[np.isin(G,[s.key for s in src])])
  px=[V[s.key] for s in ss]
  pairs=list(combinations(range(3),2))
  cs=[components(np.stack([x[...,b]-x[...,a] for a,b in pairs],-1)) for x in px]
  pil=pilot_fit([(s.key,s.tier,V[s.key]) for s in src],3,[s.key for s in ss])
  truth=np.mean([x.mean((0,1,2)) for x in px],0)
  for k,(a,b) in enumerate(pairs):
   B,W,U=np.mean(cs,0)[:,k]
   gaps.append([d,endpoint,a,b,truth[b]-truth[a],B,W,U,model_weights(pil.means,pil.errors)[k]])
  for mult in (2,3,5):
   base=None
   for mode in METHODS:
    cap=mult*len(ss)
    planq=oracle_plan(ss,cap,'trajectories',cs) if mode=='oracle_variance' else plan(ss,mode,cap,pilot=pil)
    assert 'allocations' in planq and planq['predicted_consumption']<=cap
    q=replay(ss,px,planq)
    assert np.allclose(q['truth'],truth)
    s2=sum(s.weight**2*var_design(c,s,r) for c,s,r in zip(cs,ss,q['allocations']))
    loss=np.square(q['estimate_error'][:,[1,2,2]]-q['estimate_error'][:,[0,0,1]]).mean(1)
    if mode=='wide':base=(loss,q['regret_samples'],q['wrong'].astype(float))
    for a,b,lab in zip([loss,q['regret_samples'],q['wrong'].astype(float)],base,['gap_mse','regret','wrong']):
     diff=a-b
     effects.append([d,endpoint,mult,mode,lab,diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff))])
    out.append([d,endpoint,mult,mode,*truth,cap,planq['pilot_cost'],sum(map(sum,q['allocations'])),np.sqrt(s2.mean()),np.sqrt(loss.mean()),q['wrong_rate'],q['practical_wrong_rate'],q['regret'],json.dumps(q['allocations']),','.join(pil.pilot_keys) if planq['pilot_cost'] else ''])
for f,rows,cols in [('early_plans',out,'panel endpoint mult method tiny small simple cap pilot target exact_rmse gap_rmse wrong practical regret allocation pilot_groups'),('early_effects',effects,'panel endpoint mult method measure delta_vs_wide paired_mcse'),('early_gaps',gaps,'panel endpoint a b gap B W U pair_weight')]:
 pd.DataFrame(rows,columns=cols.split()).to_csv(folder/(f+'.csv'),index=False)
