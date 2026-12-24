"""Pilot-only fixed-budget scheduling for paired interactive segmentation.

Checkpoint variance models plan, then held-out panels score. The test data is
not accepted by choose_plan; the oracle is explicitly separate.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import ceil, floor, sqrt
import numpy as np
from .common import seed
METHODS=("wide","deep","uniform_balanced","unequal_balanced","neyman_cost",
         "pilot_paired_variance","pilot_model_selection","oracle_variance")

@dataclass(frozen=True)
class Stratum:
    key:str
    images:int
    starts:int
    weight:float
    tier:int
    encode:float=0.0
    rollover:float=1.0

@dataclass(frozen=True)
class Pilot:
    paired_components:np.ndarray    # tier x (between, within, seed) x pair
    means:np.ndarray                # signed paired differences on pilot only
    errors:np.ndarray               # stratum-level pilot SE
    pilot_trajectories:int
    pilot_seconds:float|None
    pilot_keys:tuple[str,...]
    targets:tuple[tuple[int,int],...]

def components(x):
    """Population finite panel estimands; x: image, start, seed, endpoint."""
    n,k,l,p=x.shape
    y=x.mean(axis=2)
    b=y.mean(axis=1).var(axis=0,ddof=1) if n>1 else np.zeros(p)
    w=y.var(axis=1,ddof=1).mean(axis=0) if k>1 else np.zeros(p)
    r=x.var(axis=2,ddof=0).mean(axis=(0,1)) if l>1 else np.zeros(p)
    # The seed is drawn uniformly from a finite support with replacement.
    return np.stack([b,w,r],axis=0)

def noisy_pilot_components(x):
    """Two-stage moments from a small disjoint pilot; x dimensions as components."""
    n,k,l,_=x.shape
    g=components(x)
    if l>1:g[2]*=l/(l-1) # estimate the future RNG-law residual variance
    g[1]=np.maximum(g[1]-g[2]/l,0)
    g[0]=np.maximum(g[0]-g[1]/k-g[2]/(k*l),0)
    return g

def var_design(comp,spec,partition):
    # m images SRSWOR with exchangeable placement of unequal repeat counts;
    # starts SRSWOR within an image, randomness independently sampled over seeds.
    m=len(partition)
    n,k=spec.images,spec.starts
    inv=np.reciprocal(np.asarray(partition,dtype=float))
    vb=(1/m-1/n)*comp[0]
    vw=np.sum(inv-1/k)/(m*m)*comp[1]
    vr=np.sum(inv)/(m*m)*comp[2]
    return vb+vw+vr

def pilot_fit(groups,n_models,target_keys=(),repetitions=2,seed_master=22479,measured_cost=None):
    """groups: (source-key, tier in {0,1,2}, actual IoU array N×K×L×M).

    Each complete chosen pilot group offers two images, two starts each, and
    at most two actual policy seeds; retain all of this cost. Up to two
    independently selected groups per tier (no target arrays accepted here).
    """
    keys=[q[0] for q in groups]
    if set(keys)&set(target_keys):raise ValueError("Pilot and target keys overlap")
    if len(set(keys))!=len(keys):raise ValueError("Duplicate pilot strata")
    pairs=tuple(combinations(range(n_models),2))
    local=[]; declarations=[]; trajectories=0;seconds=0.
    for tier in range(3):
        cand=[(k,t,x) for k,t,x in groups if t==tier and min(x.shape[:2])>=2]
        for k,t,x in sorted(cand,key=lambda r:seed(seed_master,"pilot-group",r[0]))[:2]:
            if x.ndim!=4 or x.shape[-1]!=n_models:raise ValueError((k,x.shape))
            n,j,L,_=x.shape
            R=np.random.default_rng(seed(seed_master,"pilot-cells",k))
            ii=R.choice(n,2,replace=False)
            draws=[]
            for i in ii:
                js=R.choice(j,2,replace=False)
                rr=[]
                for a in js:
                    ss=R.choice(L,min(L,repetitions),replace=False)
                    rr.append(x[i,a,ss,:])
                    if measured_cost is not None:
                        for b in ss:
                            seconds+=float(measured_cost[k]["rollover"][int(i),int(a),int(b)])
                    trajectories+=len(ss)
                if measured_cost is not None:seconds+=float(measured_cost[k]["encode"][int(i)])
                draws.append(rr)
            drawn=np.asarray(draws)
            delta=np.stack([drawn[...,b]-drawn[...,a] for a,b in pairs],axis=-1)
            local.append((tier,noisy_pilot_components(delta),delta.mean(axis=(0,1,2))))
            declarations.append(k)
    if not local:raise ValueError("No eligible source pilots")
    pooled=np.mean([q[1] for q in local],axis=0)
    fit=[]
    for t in range(3):
        q=[x[1] for x in local if x[0]==t]
        fit.append((np.sum(q,axis=0)+2*pooled)/(len(q)+2) if q else pooled)
    mu=np.stack([q[2] for q in local])
    se=mu.std(0,ddof=1)/sqrt(len(mu)) if len(mu)>1 else np.sqrt(np.sum(pooled,axis=0))
    return Pilot(np.stack(fit,axis=0),mu.mean(0),se,trajectories,
                 seconds if measured_cost is not None else None,tuple(declarations),pairs)

def model_weights(mu,se,practical_gap=.01):
    uncertainty=(np.asarray(mu)**2 + np.asarray(se)**2 + practical_gap**2)
    weights=1/uncertainty
    # Keep every comparison present. Ratio cap decided before extended test runs.
    weights=np.minimum(weights,20*weights.min())
    return weights/weights.sum()

@lru_cache(None)
def partitions(n,k,method):
    choices=[]
    for m in range(1,n+1):
        for r in combinations_with_replacement(range(1,k+1),m):
            if method=="wide" and max(r)>1:continue
            if method=="deep" and m>1:continue
            if method in {"uniform_balanced","neyman_cost"} and r[0]!=r[-1]:continue
            if method=="unequal_balanced" and r[-1]-r[0]>1:continue
            choices.append(tuple(sorted(r,reverse=True)))
    return tuple(choices)

def cost(spec,r,kind,quantum=.05):
    if kind=="trajectories":return sum(r)
    z=spec.encode*len(r)+spec.rollover*sum(r)
    return max(1,ceil(z/quantum-1e-12))

def option_loss(mode, i, spec, p, pilot, oracle=None):
    # Pilot-free arm fitting rules prefer equal total effort; tie-breaker is
    # architecture-agnostic, fixed to more starts/images rather than true variance.
    if mode in {"wide","deep","uniform_balanced","unequal_balanced"}:
        n=sum(p);m=len(p)
        if mode=="uniform_balanced":
            prior_partition_distance=(max(0,min(spec.images,2)-m)+.005*abs(n/max(m,1)-2))
        elif mode=="unequal_balanced":
            target=min(spec.images,2)
            prior_partition_distance=(.01*abs(m-target)+.01*(max(p)==min(p) and n>=3))
        else:prior_partition_distance=0.
        return spec.weight**2 * (1/n + .01*prior_partition_distance)
    if mode=="oracle_variance":
        return spec.weight**2 * np.mean(var_design(oracle[i],spec,p))
    pc=pilot.paired_components[spec.tier]
    if mode=="neyman_cost":
        # Classical independent units approximation (ignores nested image clusters).
        return spec.weight**2 * float(np.mean(pc.sum(0)))/sum(p)
    if mode=="pilot_paired_variance":
        return spec.weight**2 * np.mean(var_design(pc,spec,p))
    w=model_weights(pilot.means,pilot.errors)
    return spec.weight**2 * np.dot(w,var_design(pc,spec,p))

def plan(specs, mode, budget,kind="trajectories",pilot=None,quantum=.05):
    if mode=="oracle_variance":
        raise ValueError("Oracle has a separate API; cannot deploy it")
    return _solve(specs,mode,budget,kind,pilot,quantum,None)

def oracle_plan(specs,budget,kind,oracle,quantum=.05):
    if len(oracle)!=len(specs):raise ValueError("Wrong oracle target dimensions")
    return _solve(specs,"oracle_variance",budget,kind,None,quantum,oracle)

def _solve(specs,mode,budget,kind,pilot,quantum,oracle):
    if mode not in METHODS:raise ValueError(mode)
    need=mode in {"neyman_cost","pilot_paired_variance","pilot_model_selection"}
    if need and pilot is None:return {"reason":"no disjoint pilot"}
    if need and set(s.key for s in specs)&set(pilot.pilot_keys):raise ValueError("Pilot test key leakage")
    d=1 if kind=="trajectories" else quantum
    pilot_cost=(pilot.pilot_trajectories if kind=="trajectories" else pilot.pilot_seconds) if need else 0.
    if pilot_cost is None:return {"reason":"no measured pilot timing"}
    cap=floor(budget/d+1e-12)-ceil(pilot_cost/d-1e-12)
    if cap<sum(cost(s,(1,),kind,quantum) for s in specs):
        return {"reason":"infeasible after charged pilot and at least one trajectory per stratum",
                "pilot_cost":pilot_cost,"budget":budget}
    # Dominated options eliminated before global multiple-choice integer DP.
    all_opts=[]
    for i,s in enumerate(specs):
        by={}
        for p in partitions(s.images,s.starts,mode):
            c=cost(s,p,kind,quantum)
            v=option_loss(mode,i,s,p,pilot,oracle)
            if c>cap:continue
            if c not in by or (v,tuple(-a for a in p))<(by[c][0],tuple(-a for a in by[c][1])):
                by[c]=v,p
        vbar=np.inf; lst=[]
        for c in sorted(by):
            v,p=by[c]
            if v < vbar-1e-18:
                lst.append((c,v,p));vbar=v
        all_opts.append(lst)
    min_req,sum_req=[],0
    for opts in all_opts[::-1]:
        min_req.append(sum_req)
        sum_req+=min(x[0] for x in opts)
    prev=np.full(cap+1,np.inf);prev[0]=0.
    back=[]
    for opts,mn in zip(all_opts,min_req[::-1]):
        cur=np.full_like(prev,np.inf)
        pick=np.full_like(prev,-1,dtype=np.int16)
        highest=cap-mn
        for j,(c,v,p) in enumerate(opts):
            if c>highest:continue
            length=highest-c+1
            candidate=prev[:length]+v
            dst=cur[c:highest+1]
            mask=candidate<dst-1e-18
            dst[mask]=candidate[mask]
            pick[c:highest+1][mask]=j
        prev=cur
        back.append(pick)
    i=int(np.argmin(prev))
    if not np.isfinite(prev[i]):return {"reason":"no feasible integer allocation","pilot_cost":pilot_cost}
    objective=float(prev[i]);used=i
    chosen=[]
    for opts,mark in zip(all_opts[::-1],back[::-1]):
        c,v,p=opts[int(mark[i])]
        chosen.append(p);i-=c
    assert i==0
    return {"mode":mode,"allocations":list(reversed(chosen)),"budget":budget,"predicted_consumption":float(used*d+pilot_cost),
            "objective":objective,"pilot_cost":pilot_cost,"budget_kind":kind,
            "sampling":"SRSWOR images and starts; unequal repeat ranks randomized across selected images"}

def replay(specs, panels, chosen,draws=4000,rng_seed=10792, practical_gap=.01, times=None):
    if "allocations" not in chosen:return dict(chosen)
    assert len(specs)==len(panels)==len(chosen["allocations"])
    nmodels=panels[0].shape[-1]
    terms=np.zeros((len(specs),draws,nmodels),dtype=float)
    truths=np.zeros((len(specs),nmodels),dtype=float)
    costs=None if times is None else np.full(draws,chosen["pilot_cost"],dtype=float)
    for h,(s,x,r) in enumerate(zip(specs,panels,chosen["allocations"])):
        N,K,L,P=x.shape;assert (N,K)==(s.images,s.starts)
        assert len(r)<=N and max(r)<=K
        rg=np.random.default_rng(seed(rng_seed,"target-draw",s.key))
        # Prefix schedules generated for full support; same uniforms across arms.
        ims=np.argsort(rg.random((draws,N)),axis=1)
        st=np.argsort(rg.random((draws,N,K)),axis=2)
        sd=rg.integers(L,size=(draws,N,K))
        d=np.arange(draws)
        if costs is not None:tim=times[h]
        for i,n in enumerate(r):
            ii=ims[:,i]
            jj=st[d,ii,:n]
            kk=sd[d[:,None],ii[:,None],jj]
            terms[h]+=s.weight*x[ii[:,None],jj,kk,:].mean(axis=1)/len(r)
            if costs is not None:
                costs+=np.asarray(tim["encode"])[ii]+np.asarray(tim["rollover"])[ii[:,None],jj,kk].sum(axis=1)
        truths[h]=s.weight*x.mean((0,1,2))
    truth=truths.sum(0);estimates=terms.sum(0)
    labels=estimates.argmax(1)
    regrets=truth.max()-truth[labels]
    errors=estimates-truth
    pairs=tuple(combinations(range(nmodels),2))
    return {"truth":truth,"estimate_error":errors,"regret_samples":regrets,"wrong":regrets>1e-12,
            "practical_wrong":regrets>practical_gap,"selected":labels,"stratum_estimates":terms,
            "stratum_truths":truths,"stratum_weights":np.asarray([q.weight for q in specs],float),
            "rmse_iou":np.sqrt(np.mean(errors**2,axis=0)).tolist(),
            "rmse_gaps": [float(np.sqrt(np.mean((errors[:,b]-errors[:,a])**2))) for a,b in pairs],
            "draws":draws,"regret":float(regrets.mean()),"wrong_rate":float(np.mean(regrets>1e-12)),
            "practical_wrong_rate":float(np.mean(regrets>practical_gap)),
            "choice_counts":np.bincount(labels,minlength=nmodels).tolist(),
            "mean_actual_cost":float(costs.mean()) if costs is not None else None,
            "time_budget_overrun_rate":float(np.mean(costs>chosen["budget"])) if costs is not None else None,
            "predicted_consumption":chosen["predicted_consumption"],"allocations":chosen["allocations"]}

def bootstrap_paired(p,other,bs=500,seed_master=80571,practical_gap=.01):
    """Cluster bootstrap preserving target groups and paired method draws."""
    A=p["stratum_estimates"];B=other["stratum_estimates"]
    T=p["stratum_truths"];assert np.array_equal(T,other["stratum_truths"])
    H,D,M=A.shape
    w=np.ones(H,float)
    rg=np.random.default_rng(seed_master)
    out=[]
    for _ in range(bs):
        take=rg.integers(0,H,H)
        g=T[take].sum(axis=0)
        a=A[take].sum(axis=0);b=B[take].sum(axis=0)
        ra=g.max()-g[a.argmax(axis=-1)]
        rb=g.max()-g[b.argmax(axis=-1)]
        t=(g[1]-g[0])
        rm=lambda x:np.sqrt(np.mean((x[:,1]-x[:,0]-t)**2))
        out.append((float(rm(a)-rm(b)),float((ra>1e-12).mean()-(rb>1e-12).mean()),
                    float(ra.mean()-rb.mean()),float((ra>practical_gap).mean()-(rb>practical_gap).mean())))
    return np.quantile(out,[.025,.975],axis=0).T.tolist()

