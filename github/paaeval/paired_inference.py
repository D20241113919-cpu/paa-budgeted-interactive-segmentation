"""All-pair contrasts and transparent equal-repeat allocation diagnostics."""
import math
from itertools import combinations
import numpy as np

def equal_repeat_variance(B,W,U,N,K,m,r):
    """Closed form for full crossed, fixed-seed target panels."""
    if not (1<=m<=N and 1<=r<=K):raise ValueError("Unachievable allocation")
    return (B-W/K)/m+(W+U)/(m*r)-B/N

def smooth_wall_frontier(B,W,U,N,K,budget,pilot,setup,path):
    """Continuous, equal-r simplification; not the integer deployable solution.

    Cost is setup*m + path*(m*r) after charged pilot. With m/r relaxed
    and no integer rounding, obtain the interior stationary point only.
    Do not use this to choose based on target outcomes.
    """
    if min(N,K,budget,path)<=0 or min(pilot,setup,B,W,U)<0 or pilot>=budget:
        raise ValueError("Invalid relaxed design")
    A=B-W/K
    cap=budget-pilot
    if A<=0:return {"regime":"fewest feasible images under bounds", "stationary_images":None}
    if setup==0:return {"regime":"most feasible images under bounds", "stationary_images":None}
    terms=(W+U)*path*setup
    if terms==0:return {"regime":"largest feasible m, subject to per-image and path bounds","stationary_images":None}
    m=cap*math.sqrt(A)/(setup*math.sqrt(A)+math.sqrt(terms))
    return {"regime":"possible interior optimum; check box, integer, and uncertainty constraints",
            "stationary_images":m,"stationary_total_paths":(cap-setup*m)/path,
            "feasible_bounds_ignore_integer_rounding":1<=m<=N and 1<=(cap-setup*m)/(path*m)<=K}

def paired_intervals(proposed,comparison,bs=500,seed=10863,practical_gap=.01):
    """Paired target-stratum bootstrap for all model-pair disparities.

    One bootstrap record represents a target stratum resample. Work in small
    chunks, and share resample multiplicities and within-stratum seed/draw
    columns across methods. Intervals are pointwise and descriptive.
    """
    A=np.asarray(proposed["stratum_estimates"]);B=np.asarray(comparison["stratum_estimates"])
    T=np.asarray(proposed["stratum_truths"]);X=np.asarray(comparison["stratum_truths"])
    if A.shape!=B.shape or not np.array_equal(T,X) or bs<1:raise ValueError("Unmatched comparison")
    H,D,M=A.shape; pairs=tuple(combinations(range(M),2));g=len(pairs)
    l,r=(np.asarray(x,int) for x in zip(*pairs))
    a=A.reshape(H,D*M);b=B.reshape(H,D*M)
    w=np.asarray(proposed.get("stratum_weights",np.full(H,1/H)),float)
    w0=np.asarray(comparison.get("stratum_weights",np.full(H,1/H)),float)
    if w.shape!=(H,) or np.any(w<=0) or not np.array_equal(w,w0) or not np.isclose(w.sum(),1.):
        raise ValueError("Unmatched or invalid frozen stratum weights")
    rng=np.random.default_rng(seed)
    out=np.zeros((bs,g+4),float)
    for i in range(0,bs,8):
        U=rng.multinomial(H,np.full(H,1/H),size=min(8,bs-i)).astype(float)
        weight=(U@w)[:,None]
        z=(U@T)/weight
        A0=(U@a).reshape(len(U),D,M)/weight[:,None,:]
        B0=(U@b).reshape(len(U),D,M)/weight[:,None,:]
        dim=z[:,r]-z[:,l]
        dif_a=A0[...,r]-A0[...,l]-dim[:,None,:]
        dif_b=B0[...,r]-B0[...,l]-dim[:,None,:]
        rm_a=np.sqrt(np.mean(dif_a**2,axis=1));rm_b=np.sqrt(np.mean(dif_b**2,axis=1))
        agg=np.sqrt(np.mean(rm_a**2,axis=1))-np.sqrt(np.mean(rm_b**2,axis=1))
        ids=np.arange(len(U))[:,None]
        opt=z.max(axis=1,keepdims=True)
        RA=opt-z[ids,A0.argmax(axis=-1)]
        RB=opt-z[ids,B0.argmax(axis=-1)]
        out[i:i+len(U),:g]=rm_a-rm_b
        out[i:i+len(U),g:]=np.column_stack([agg,(RA>1e-12).mean(1)-(RB>1e-12).mean(1),
                                          (RA-RB).mean(1),(RA>practical_gap).mean(1)-(RB>practical_gap).mean(1)])
    bounds=np.quantile(out,[.025,.975],axis=0).T.tolist()
    return {"scope":"paired stratum bootstrap, pointwise 95% descriptive intervals; do not infer significance across repeated evaluation settings",
            "pair_indices":[list(q) for q in pairs],"by_pair_RMSE":bounds[:g],
            **dict(zip(("all_pair_RMS_RMSE","strict_wrong_rate","selection_regret","practically_wrong_rate"),bounds[g:]))}
