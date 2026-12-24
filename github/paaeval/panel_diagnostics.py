"""Compare every planned policy/round, never treat missing panels as neutral."""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import numpy as np

ROUNDS=(1,2,3,5,10)
POLICIES=('P1','P2','P3')
DOMAINS=('original_coco','reserved_coco','davis','berkeley','grabcut')
LABELS=('between_image','within_image_start','within_start_seed')

def _key(r,round_key='round'):
    return r['target'],tuple(r['model_set']),r['policy'],r[round_key]
def interval_direction(x,tol=1e-9):
    return 0 if abs(x)<=tol else 1 if x>0 else -1
def summarize_core(descriptives, comparisons, expected_domains=DOMAINS):
    des={}
    model_sets={tuple(r['model_set']) for r in descriptives}
    expected={(d,ms,p,k) for d in expected_domains for ms in model_sets for p in POLICIES for k in ROUNDS}
    for r in descriptives:
        key=_key(r)
        if key in des:raise ValueError(f'Duplicate complete outcome {key}')
        des[key]=r
    if not expected or set(des)!=expected:
        raise ValueError('Diagnostics require the complete frozen primary schedule, including all policy/round/model-set combinations')
    budget_by=defaultdict(dict)
    for r in comparisons:
        key=_key(r,'clicks')
        cap=int(r['budget'])
        if key not in des or cap in budget_by[key]:raise ValueError('Duplicate or unmatched budget outcome')
        budget_by[key][cap]=r
    if set(budget_by)!=expected:raise ValueError('Missing budgets')
    variance=[]; ranks=[]; plans=[]; directions=[]
    for d,ms in sorted({(d,ms) for d,ms,p,k in expected}):
        pairs=list(combinations(range(len(ms)),2))
        for k in ROUNDS:
            means={p:np.asarray(des[d,ms,p,k]['means'],float) for p in POLICIES}
            for p in POLICIES:
                r=des[d,ms,p,k]
                if means[p].shape!=(len(ms),) or not np.isfinite(means[p]).all():raise ValueError('Invalid model means')
                if [tuple(v) for v in r['model_pairs']]!=pairs:raise ValueError('Mismatched model pair order')
                c=np.asarray(r['variance_components'],float)
                if c.shape!=(3,len(pairs)) or np.any(c<0) or not np.isfinite(c).all():raise ValueError('Invalid or unmatched variance components')
                b=np.asarray(c).mean(1)
                total=b.sum()
                variance.append(dict(target=d,model_set=ms,policy=p,round=k,components=dict(zip(LABELS,b.tolist())),
                                     descriptive_component_share=dict(zip(LABELS,(b/total).tolist())) if total>0 else None))
                H=int(r['stratum_count'])
                bmap=budget_by[d,ms,p,k]
                if set(bmap)!={2*H,3*H,5*H}:raise ValueError('Budget families not fully represented')
                for cap,x in sorted(bmap.items()):
                    for method,t in sorted(x['results'].items()):
                        a=t['recipe'];parts=a.get('allocations')
                        if parts is not None and len(parts)!=H:raise ValueError('Schedule does not meet full group coverage')
                        plans.append(dict(target=d,model_set=ms,policy=p,round=k,cap=cap,method=method,
                                          image_count=None if parts is None else sum(len(q) for q in parts),
                                          target_trajectory_count=None if parts is None else sum(sum(q) for q in parts),
                                          charged_pilot_trajectory_count=a.get('pilot_cost',0),
                                          status='feasible' if parts is not None else a.get('reason','unverified')))
                    w=x['results']['wide']['metrics'];v=x['results']['deep']['metrics']
                    if 'rmse_gaps' in w and 'rmse_gaps' in v:
                        rms=lambda m:float(np.sqrt(np.mean(np.asarray(m['rmse_gaps'])**2)))
                        directions.append(dict(target=d,model_set=ms,policy=p,round=k,cap=cap,
                                               wide_minus_deep_pair_rms_rmse=rms(w)-rms(v),
                                               wide_minus_deep_wrong_rate=w['wrong_rate']-v['wrong_rate'],
                                               wide_minus_deep_selection_regret=w['regret']-v['regret'],
                                               pointwise_95pct=x.get('wide_minus_deep_CI')))
            for p,q in combinations(POLICIES,2):
                ap,aq=means[p],means[q]
                metrics=[]
                for i,j in pairs:
                    m,n=float(ap[j]-ap[i]),float(aq[j]-aq[i])
                    u,v=interval_direction(m),interval_direction(n)
                    metrics.append(dict(pair=[ms[i],ms[j]],gap_before=m,gap_after=n,
                        strict_reversal=u*v==-1,
                        reversal_with_both_gaps_larger_than_0p01=u*v==-1 and min(abs(m),abs(n))>.01,
                        tie_changes=(u==0)!=(v==0)))
                ranks.append(dict(target=d,model_set=ms,round=k,from_policy=p,to_policy=q,
                                  rankings={z:[ms[i] for i in np.argsort(-means[z],kind='stable')] for z in (p,q)},
                                  best_set={z:[ms[i] for i,v in enumerate(means[z]) if abs(float(max(means[z])-v))<=1e-9] for z in (p,q)},
                                  paired_gaps=metrics))
    return dict(scope='Complete frozen P1/P2/P3 main-panel diagnostics. The finite-panel rankings do not imply population superiority; planned counts do not certify actual time. Repeated clicks, policies and budgets share predictions.',
                variance_share_note='Descriptive B/(B+W+U), W/(B+W+U) and U/(B+W+U) of pair-averaged finite variance components. The true variance contribution under a given allocation also uses the finite-population and repeat factors.',
                variance=variance,policy_comparisons=ranks,proposed_and_baseline_allocations=plans,wide_vs_deep=directions)
