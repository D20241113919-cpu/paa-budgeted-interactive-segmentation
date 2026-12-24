"""Deadline-censoring audit of immutable, already measured timing-trace replays.

No plans are refit, no target results choose a plan, and no model is rerun. This
is a replay of actual component timings, not new prospective wall-clock runs.
"""
from __future__ import annotations
import argparse,collections,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .allocation import Stratum,replay
from .common import ROUNDS,atomic_json,seed,sha
from .timing_analysis import ingest

TIES=1e-12
PRACTICAL=.01
PROPOSED='pilot_model_selection'
DEPLOYABLE=('wide','deep','uniform_balanced','unequal_balanced','neyman_cost',
            'pilot_paired_variance','pilot_model_selection')

def strict_per_draw_cost(specs,measured,allocation,pilot,draws):
    # Independent re-expression of the locked replay resource accounting.
    # Same default common uniforms (and sample draw order) as the old manifest.
    cost=np.full(draws,float(pilot),dtype=float)
    for q,f,p in zip(specs,measured,allocation,strict=True):
        roll=np.asarray(f['rollover'],float);enc=np.asarray(f['encode'],float)
        N,K=q.images,q.starts
        assert roll.shape[:2]==(N,K) and enc.shape==(N,)
        if np.any(roll<0) or np.any(enc<0):raise ValueError('Expected nonnegative measured wall times.')
        if not len(p)<=N or not max(p)<=K:raise ValueError('Locked allocation does not fit the actual panel.')
        rng=np.random.default_rng(seed(10792,"target-draw",q.key))
        ir=np.argsort(rng.random((draws,N)),axis=1)
        sr=np.argsort(rng.random((draws,N,K)),axis=2)
        rv=rng.integers(roll.shape[2],size=(draws,N,K))
        a=np.arange(draws)
        for rank,requested in enumerate(p):
            i=ir[:,rank];j=sr[a,i,:requested];h=rv[a[:,None],i[:,None],j]
            cost+=enc[i]+np.sum(roll[i[:,None],j,h],axis=1)
    return cost

def gaps_rms(y):
    m=y.shape[1]
    u=np.asarray([(i,j) for i in range(m) for j in range(i+1,m)])
    return float(np.sqrt(np.mean((y[:,u[:,1]]-y[:,u[:,0]])**2)))

def score(rows,keep):
    x=int(np.count_nonzero(keep))
    if not x:return None
    r=rows['regret_samples'][keep]
    e=rows['estimate_error'][keep]
    return dict(conditional_n=x,all_pairs_rms_rmse_iou=gaps_rms(e),selection_regret_iou=float(np.mean(r)),
                wrong_choice_rate=float(np.mean(r>TIES)),
                practical_wrong_choice_rate=float(np.mean(r>PRACTICAL)))

def observed_plan(specs,panels,times,locked,context_cap):
    if 'allocations' not in locked['plan']:
        return {'plan_attempted':False,'planning_infeasible_reason':locked['plan'].get('reason'),'on_time_reporting':None},None,None
    p=locked['plan'];old=locked['metrics'];draws=old['draws']
    if p['budget']!=context_cap or p.get('budget_kind')!='seconds' or draws<2:
        raise ValueError('Invalid locked real-time cap or replay schedule.')
    q=replay(specs,panels,p,draws=draws,times=times)
    cost=strict_per_draw_cost(specs,times,p['allocations'],p['pilot_cost'],draws)
    if not np.isclose(cost.mean(),old['mean_actual_cost'],rtol=1e-13,atol=1e-13):
        raise ValueError('Measured cost components did not recover the exact old mean.')
    if float(np.mean(cost>context_cap))!=old['time_budget_overrun_rate']:
        raise ValueError('The exact old budget-exceedance frequency was not reproduced.')
    if not np.allclose(q['rmse_gaps'],old['rmse_gaps'],atol=1e-12,rtol=1e-12) or not np.isclose(q['regret'],old['regret'],atol=1e-13,rtol=1e-13):
        raise ValueError('Reference replay outcomes do not match the immutable prior result.')
    keep=cost<=context_cap
    exact_ok=keep&(q['regret_samples']<=TIES)
    practical_ok=keep&(q['regret_samples']<=PRACTICAL)
    n=int(np.sum(keep)); x=int(np.sum(exact_ok)); y=int(np.sum(practical_ok))
    return dict(plan_attempted=True,draws=draws,no_valid_choice_deadline_count=draws-n,
                planned_oracle=False,on_time_count=n,correct_on_time_count=x,
                wrong_on_time_count=n-x,practically_correct_on_time_count=y,practically_wrong_on_time_count=n-y,
                on_time_correct_rate_all_attempts=x/draws,on_time_practically_correct_rate_all_attempts=y/draws,
                on_time_feasibility_rate=n/draws,on_time_reporting=score(q,keep),
                earlier_full_planned_draw_metrics_exactly_reproduced=True),q,keep

def paired_comparison(a,ak,b,bk):
    if a is None or b is None:return {'jointly_scored':False,'reason':'At least one plan infeasible before replay.'}
    full=len(ak)
    assert len(bk)==full
    keep=ak&bk
    aa=score(a,keep);bb=score(b,keep)
    return dict(jointly_scored=bool(np.any(keep)),both_on_time=int(keep.sum()),one_or_both_over_budget=int(full-keep.sum()),
                only_proposed_on_time=int(np.sum(ak&~bk)),only_baseline_on_time=int(np.sum(bk&~ak)),
                scope='Both methods on time with the same paired draw; conditional subset is not an unconditional comparison.',
                proposed_minus_baseline_on_jointly_eligible_draws=None if aa is None else {
                    k:aa[k]-bb[k] for k in ('all_pairs_rms_rmse_iou','selection_regret_iou','wrong_choice_rate','practical_wrong_choice_rate')})

def run(lock,expected_sha,profiles,out):
    if out.exists() or out.is_symlink():raise FileExistsError('Keep earlier commissioning and audit data immutable.')
    if sha(lock)!=expected_sha:raise ValueError('The locked plan input is not the intended earlier replay record.')
    cases=json.loads(lock.read_text())
    subset=[x for x in cases if x['cap_kind']=='seconds']
    if not subset:raise ValueError('No prior true-metric timing replay resource context.')
    tags=set()
    rows=[]
    for k in ROUNDS:
        groups,models,heads,_=ingest(profiles,k)
        if not all(h['policy']==heads[0]['policy'] for h in heads):raise ValueError('Unmatched actual clock controls')
        prepared=collections.defaultdict(list)
        for (dataset,stratum),v in sorted(groups.items()):
            ys=np.stack([x[0] for x in v]);roll=np.stack([x[1] for x in v]);enc=np.stack([x[2] for x in v])
            prepared[dataset].append((stratum,ys,dict(encode=np.median(enc,axis=(1,2)),rollover=roll)))
        for case in (q for q in subset if q['clicks']==k):
            if case['models']!=models or case['device']!=heads[0]['device']:
                raise ValueError('Original model order and actual trace device must be exact.')
            target=case['target'];B=float(case['cap'])
            tag=(target,k,B)
            if tag in tags:raise ValueError('Duplicate prior timing context')
            tags.add(tag)
            terms=prepared[target];H=len(terms)
            parts=[Stratum(target+'/'+x,y.shape[0],y.shape[1],1/H,0.,0.,0.) for x,y,t in terms]
            panels=[y for _,y,_ in terms];times=[t for _,_,t in terms]
            checked={}
            arr={}
            for m in DEPLOYABLE:
                checked[m],values,valid=observed_plan(parts,panels,times,case['methods'][m],B)
                arr[m]=(values,valid)
            comparisons={m:paired_comparison(*arr[PROPOSED],*arr[m]) for m in DEPLOYABLE if m!=PROPOSED}
            rows.append(dict(target=target,clicks=k,cap_s=B,actual_source_domains=case['source'],
                             proposed_pilot_seconds_charged=case['pilot_seconds'],
                             plan_updates=0,oracle_deployment=False,checked=checked,paired_against_proposed=comparisons))
    if len(rows)!=len(subset):raise ValueError('Unmatched original resource contexts.')
    sums={}
    for m in DEPLOYABLE:
        group=[r['checked'][m] for r in rows if r['checked'][m]['plan_attempted']]
        sums[m]=dict(contexts=len(group),
                     contexts_with_any_overrun=sum(x['no_valid_choice_deadline_count']>0 for x in group),
                     contexts_with_no_on_time_choice=sum(x['on_time_count']==0 for x in group),
                     mean_context_rate_timely_choice=float(np.mean([q['on_time_feasibility_rate'] for q in group])),
                     mean_context_rate_timely_correct=float(np.mean([q['on_time_correct_rate_all_attempts'] for q in group])))
    a=collections.Counter()
    common=collections.Counter()
    for row in rows:
        p=row['checked'][PROPOSED];w=row['checked']['wide'];res=row['paired_against_proposed']['wide']
        x=p['on_time_correct_rate_all_attempts']-w['on_time_correct_rate_all_attempts']
        a['higher' if x>1e-12 else 'lower' if x< -1e-12 else 'equal']+=1
        if res['jointly_scored']:
            for name,d in res['proposed_minus_baseline_on_jointly_eligible_draws'].items():
                common[name+'_higher' if d>1e-12 else name+'_lower' if d< -1e-12 else name+'_equal']+=1
    body=dict(scope='Retrospective commissioning replay of physically observed timing components on locked schedules. No fresh model inference, no repaired timings, and no actual four-model or hardware comparison claim.',
              model_set=models,manifest_sha256=heads[0]['manifest_sha256'],immutable_locked_plan_sha256=expected_sha,
              source_profiles_sha256={m:sha(p) for m,p in zip(models,profiles,strict=True)},
              completed_at_utc=datetime.now(timezone.utc).isoformat(),timing_context_count=len(rows),
              caveat='Contexts overlap in target photos, starts, and prefixes. They are not independent studies; complete-case scores condition on finishing and can shift the evaluated sample. No comparing regret to a fictitious model choice for late work.',
              all_draw_metrics='A timely correct decision must meet the same cap and regret tolerance. Missing decisions remain operational abstentions. Score only on-time draw outcomes.',
              baseline_model_set_summaries=sums,proposed_vs_wide_timely_correct_directions=dict(a),
              proposed_vs_wide_jointly_on_time_outcome_directions=dict(common),contexts=rows)
    atomic_json(out,body)
    print('EXACT',len(rows),'old distinct timing contexts, no new model work; proposed vs Wide timely correctness',dict(a),flush=True)
    print('Conditional paired comparisons with both on time',dict(common),flush=True)
    for m in (PROPOSED,'wide'):
        print(m,sums[m],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--locked',type=Path,required=True)
    p.add_argument('--locked-sha',required=True)
    p.add_argument('--profile',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.locked,a.locked_sha,a.profile,a.output)

if __name__=='__main__':main()
