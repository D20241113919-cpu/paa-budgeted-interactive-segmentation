"""V13 finite panel analysis. No model import, inference or network access."""
from pathlib import Path
from itertools import combinations
import os,json,sys,collections,hashlib,platform
import numpy as np,pandas as pd
from paaeval.allocation import *
from paaeval.common import RULES,ROUNDS
from functools import lru_cache
M=['sam2-tiny','sam2-small','simpleclick','ritm']
D=['original_coco','reserved_coco','davis','berkeley','grabcut']
family=[0,0,1,2,2]
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
X=np.load(src/'panel.npz',allow_pickle=False)
Y=X['data'];A=X['area'];E=X['setup'];G=X['group'];ds=X['domain'];images=X['image'];outside=X['outside']
assert Y.shape==(467,5,11,10,3,4) and np.isfinite(Y).all()
assert np.all((Y[...,0,:]>=0)&(Y[...,0,:]<=1))
assert (Y[...,2,:]>0).all() and (E>=0).all()
groups={};specs={}
for i,d in enumerate(D):
 keys=list(dict.fromkeys(G[ds==i]))
 specs[d]=[]
 for key in keys:
  ids=np.flatnonzero(G==key);groups[key]=ids
  specs[d].append(Stratum(str(key),len(ids),5,len(ids)/(ds==i).sum() if i>=3 else 1/len(keys),int(np.digitize(A[ids].mean(),[.12,.30]))))
assert [len(s) for s in specs.values()]==[40,40,26,34,17]
@lru_cache(None)
def perm(key,N,L,B):
 rng=np.random.default_rng(seed(10792,'target-draw',key))
 ii=rng.random((B,N)).argsort(axis=1)
 jj=rng.random((B,N,5)).argsort(axis=2)
 kk=rng.integers(L,size=(B,N,5))
 return ii,jj,kk
def write(n,records):
 pd.DataFrame(records).to_csv(out/(n+'.csv'),index=False,float_format='%.14g')
def pilotsource(i,V,C):
 keys=[s for j,d in enumerate(D) if family[i]!=family[j] for s in specs[d]]
 target=set(images[ds==i]);assert not target.intersection(images[np.isin(G,[s.key for s in keys])])
 return pilot_fit([(s.key,s.tier,V[s.key]) for s in keys],next(iter(V.values())).shape[-1],[s.key for s in specs[D[i]]],measured_cost=C)

def evaluate(i,p,k,nm,B=4000):
 d=D[i];S=specs[d];H=len(S);pairs=list(combinations(range(nm),2))
 pol=[j for j,(a,b) in enumerate(RULES) if a==p];L=len(pol)
 mat=Y[:,:,:,k-1,:,:nm][:,:,pol]
 V={key:mat[ids,:,:,0,:] for key,ids in groups.items()}
 C={key:{'encode':E[ids,:nm].sum(1),'rollover':mat[ids,:,:,2,:].sum(-1)} for key,ids in groups.items()}
 pil=pilotsource(i,V,C)
 px=[V[s.key] for s in S];wt=np.array([s.weight for s in S])
 z=np.array([x.mean((0,1,2)) for x in px]);truth=wt@z
 cs=[components(np.stack([x[...,b]-x[...,a] for a,b in pairs],-1)) for x in px]
 tag=dict(panel=d,policy=p,click=k,models=nm)
 if nm==4:
  # Cluster resampling of the finite reference, holding within-group records intact
  U=np.random.default_rng(10863).multinomial(H,np.ones(H)/H,size=500)*wt
  boot=U@z/U.sum(axis=1,keepdims=True)
  alt=np.array([mat[groups[s.key],:,:,1,:].mean((0,1,2)) for s in S])
  ids=np.flatnonzero(ds==i)
  pic=np.array([mat[ids[images[ids]==q],:,:,0,:].mean((0,1,2)) for q in np.unique(images[ids])])
  drop=np.array([np.mean([mat[u,outside[u]==0,:,0,:].mean((0,1)) for u in groups[s.key]],0) for s in S])
  for j,m in enumerate(M):
   lo,hi=np.quantile(boot[:,j],[.025,.975])
   ref.append(dict(**tag,model=m,iou=truth[j],low=lo,high=hi,actual=(wt@alt)[j],photo=pic.mean(0)[j],on_target=(wt@drop)[j],equal_record=mat[ids,:,:,0,j].mean(),winner=int(truth.argmax()==j)))
  for t,(a,b) in enumerate(pairs):
   v=np.einsum('i,ij->j',wt,np.array(cs)[:,:,t])
   lo,hi=np.quantile(boot[:,b]-boot[:,a],[.025,.975])
   gaps.append(dict(**tag,a=M[a],b=M[b],gap=truth[b]-truth[a],low=lo,high=hi,between=v[0],within=v[1],stochastic=v[2]))
  for j in range(L):
   fixed=wt@np.array([x[:,:,j,:].mean((0,1)) for x in px])
   for a,m in enumerate(M):fixedrows.append(dict(**tag,seed=RULES[pol[j]][1],model=m,iou=fixed[a],winner=int(fixed.argmax()==a),loss=truth.max()-truth[fixed.argmax()]))
 @lru_cache(None)
 def term(h,r):
  s=S[h];x=px[h];t=C[s.key];ii,jj,kk=perm(s.key,s.images,L,B)
  a=np.zeros((B,nm));c=np.zeros(B);idx=np.arange(B)
  for j,n in enumerate(r):
   u=ii[:,j];v=jj[idx,u,:n];w=kk[idx[:,None],u[:,None],v]
   a+=x[u[:,None],v,w].mean(1)/len(r)
   c+=t['encode'][u]+t['rollover'][u[:,None],v,w].sum(1)
  return s.weight*a,c
 # identical reference prices fixed without inspecting target outcomes
 for kind in (['trajectories','seconds'] if nm==4 else ['trajectories']):
  for mult in (2,3,5):
   price=5*k;setup=2
   cap=mult*H if kind=='trajectories' else mult*H*(setup+price)
   sp=S if kind=='trajectories' else [Stratum(s.key,s.images,s.starts,s.weight,s.tier,setup,price) for s in S]
   cache={}
   for mode in METHODS:
    q=oracle_plan(sp,cap,kind,cs,quantum=1) if mode=='oracle_variance' else plan(sp,mode,cap,kind,pil,quantum=1)
    row=dict(**tag,kind=kind,mult=mult,method=mode,cap=cap,pilot=q.get('pilot_cost',0),feasible=int('allocations' in q))
    if not row['feasible']:
     results.append(dict(**row,reason=q['reason']));continue
    r=q['allocations']; assert q['predicted_consumption']<=cap+1e-7
    a=np.zeros((B,nm));c=np.zeros(B)
    for h,rr in enumerate(r):
     aa,cc=term(h,tuple(rr));a+=aa;c+=cc
    if mode in METHODS[4:7]:c+=pil.pilot_seconds
    ok=np.ones(B,dtype=bool) if kind=='trajectories' else c<=cap
    e=a-truth;reg=truth.max()-truth[a.argmax(1)];err=reg>1e-12
    def mean(x):return x[ok].mean() if ok.any() else np.nan
    rm=np.array([np.sqrt(mean((e[:,b]-e[:,a])**2)) for a,b in pairs])
    analytic=sum(s.weight**2*var_design(v,s,rr) for s,v,rr in zip(S,cs,r))
    if kind=='trajectories':
     cache[mode]=(reg,err,np.mean(np.square(np.stack([e[:,b]-e[:,a] for a,b in pairs],1)),1),analytic.mean(),sum(map(sum,r)),q['pilot_cost'])
    results.append(dict(**row,paths=sum(map(sum,r)),records=sum(map(len,r)),completion=ok.mean(),correct=((~err)&ok).mean(),wrong_attempt=(err&ok).mean(),error=mean(err),practical=mean(reg>.01),regret=mean(reg),gap_rmse=np.sqrt(np.mean(rm**2)),analytic_gap_rmse=np.sqrt(analytic.mean()) if kind=='trajectories' else np.nan,score_rmse=np.sqrt(mean((e**2).mean(1))),seconds=c.mean(),p95=np.quantile(c,.95),pilot_seconds=pil.pilot_seconds if mode in METHODS[4:7] else 0,recipe=json.dumps(r),pilot_groups='|'.join(pil.pilot_keys) if mode in METHODS[4:7] else '',**{f'gap{a}{b}':rm[j] for j,(a,b) in enumerate(pairs)},**{f'score{j}':np.sqrt(mean(e[:,j]**2)) for j in range(nm)}))
   if kind=='trajectories' and 'pilot_model_selection' in cache:
    # Diagnostic only. The target-variance oracle here has the same remaining
    # budget as the learned plans. It is never used as a source pilot.
    left=cap-pil.pilot_trajectories
    post=oracle_plan(sp,left,kind,cs,quantum=1)
    after=sum(s.weight**2*var_design(v,s,rr) for s,v,rr in zip(S,cs,post['allocations'])).mean()
    a0=cache['oracle_variance'][3];eq=cache['pilot_paired_variance'][3];sel=cache['pilot_model_selection'][3]
    assert -1e-12<=after-a0 and min(eq,sel)>=after-1e-12
    assert all(a[3]>=a0-1e-12 for a in cache.values())
    parts.append(dict(**tag,mult=mult,cap=cap,charge=cap-left,oracle=a0,oracle_after=after,equal=eq,weighted=sel,wide=cache['wide'][3],uniform=cache['uniform_balanced'][3],price=after-a0,estimation=eq-after,reweight=sel-eq))
    for mode,c0 in cache.items():
     if mode=='pilot_model_selection':continue
     r0=cache['pilot_model_selection']
     diff=dict(**tag,mult=mult,control=mode)
     for j,key in enumerate(['regret','error','mse']):
      x=r0[j].astype(float)-c0[j].astype(float)
      diff[key]=x.mean()
      diff[key+'_mcse']=x.std(ddof=1)/np.sqrt(B)
     contrasts.append(diff)
 term.cache_clear()

ref=[];gaps=[];fixedrows=[];results=[];parts=[];contrasts=[]
for i in (list(range(5)) if len(sys.argv)<4 else [int(sys.argv[3])]):
 for p in ('P1','P2','P3'):
  for k in ROUNDS:
   for nm in (4,2):evaluate(i,p,k,nm)
   print(D[i],p,k,len(results),flush=True)
 perm.cache_clear()
for n,a in zip(['means','differences','seeds','plans','decomposition','contrasts'],[ref,gaps,fixedrows,results,parts,contrasts]):write(n,a)


