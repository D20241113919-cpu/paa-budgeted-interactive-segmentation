"""Cross-check reported arrays, independent finite-population aggregates and plans."""
import sys,json,hashlib
import numpy as np,pandas as pd
from pathlib import Path
from paaeval.common import RULES,ROUNDS
from paaeval.allocation import METHODS
P=Path(sys.argv[1]);z=np.load(P/'panel.npz',allow_pickle=False)
F=Path(sys.argv[2])
a,b,s,t,d,c=[pd.read_csv(F/(n+'.csv')) for n in ['means','differences','seeds','plans','decomposition','contrasts']]
assert [len(q) for q in [a,b,s,t,d,c]]==[300,450,1100,5400,320,2240]
X=z['data'];dom=z['domain'];g=z['group']
assert X.shape==(467,5,11,10,3,4) and np.isfinite(X).all() and np.all(np.diff(X[...,1,:],axis=3)>=0)
assert np.all(X[:,:,:,0,0,:]==X[:,:,0:1,0,0,:])
assert np.array_equal(np.bincount(dom),[120,120,77,100,50]) and len(np.unique(z['image']))==446
M=['sam2-tiny','sam2-small','simpleclick','ritm']
D=['original_coco','reserved_coco','davis','berkeley','grabcut']
families=[0,0,1,2,2]
groups={k:set(g[dom==i]) for i,k in enumerate(D)}
for i,p in enumerate(D):
 ids=dom==i
 assert len(groups[p])==[40,40,26,34,17][i]
 w=np.array([1/ids.sum() if i>2 else 1/len(groups[p])/np.sum(g==q) for q in g[ids]])
 assert abs(w.sum()-1)<1e-12
 for rule in ('P1','P2','P3'):
  sel=[j for j,(v,_) in enumerate(RULES) if v==rule]
  y=X[ids][:,:,sel]
  for k in ROUNDS:
   m=w@y[:,:,:,k-1,0,:].mean((1,2))
   q=a[(a.panel==p)&(a.policy==rule)&(a.click==k)].set_index('model').loc[M]
   assert np.allclose(m,q.iou,rtol=0,atol=5e-13)
   assert m.argmax()==q.winner.to_numpy().argmax() and q.winner.sum()==1
   for r in b[(b.panel==p)&(b.policy==rule)&(b.click==k)].itertuples():
    assert abs(m[M.index(r.b)]-m[M.index(r.a)]-r.gap)<5e-13
   for j in sel:
    zz=s[(s.panel==p)&(s.policy==rule)&(s.click==k)&(s.seed==RULES[j][1])].set_index('model').loc[M]
    assert np.allclose(w@X[ids,:,j,k-1,0,:].mean(1),zz.iou,rtol=0,atol=5e-13)
print('PASS 300 scores, 450 gaps, 1100 seed rows')
assert not t.duplicated(['panel','click','policy','mult','models','kind','method']).any()
for r in t.itertuples():
 if not r.feasible:
  assert isinstance(r.reason,str)
  continue
 pp=json.loads(r.recipe)
 assert len(pp)==len(groups[r.panel]) and sum(map(sum,pp))==r.paths and sum(map(len,pp))==r.records
 spent=r.paths if r.kind=='trajectories' else r.records*2+5*r.click*r.paths
 assert spent+r.pilot<=r.cap+1e-8
 assert abs(r.correct+r.wrong_attempt-r.completion)<1e-10
 if r.completion>0:
  assert abs(r.wrong_attempt-r.error*r.completion)<1e-10
  assert r.practical<=r.error+1e-12 and r.regret>=0
 if r.method in METHODS[4:7]:
  assert r.pilot>0
  target=families[D.index(r.panel)]
  for key in r.pilot_groups.split('|'):
   assert families[D.index(key.split('/')[0])]!=target
 else:assert r.pilot==0
 if r.method=='wide':assert all(max(q)==1 for q in pp)
 if r.method=='deep':assert all(len(q)==1 for q in pp)
 if r.method in ['uniform_balanced','neyman_cost']:assert all(max(q)==min(q) for q in pp)
 if r.method=='unequal_balanced':assert all(max(q)-min(q)<=1 for q in pp)
print('PASS 5400 plan rows, cost, feasibility, pilot family, deadlines and constraints')
assert np.allclose(d.price+d.estimation+d.reweight,d.weighted-d.oracle,rtol=0,atol=5e-15)
assert (d.price>=-1e-12).all() and (d.estimation>=-1e-12).all()
assert np.allclose(d[d.models==2].equal,d[d.models==2].weighted)
print('PASS 320 oracle decompositions, 2-model equality, 2240 paired contrasts')

