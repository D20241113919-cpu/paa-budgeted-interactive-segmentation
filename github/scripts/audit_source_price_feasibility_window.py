"""A source-cost-only audit of the budget interval before fixed census saturation."""
from __future__ import annotations
import argparse,collections,json,math,statistics
from pathlib import Path
from paaeval.allocation import Stratum,cost
from paaeval.common import sha,atomic_json

def window(groups,setup,path,pilot,quantum=.05):
    if not groups or min(setup,path,pilot)<0 or quantum<=0:
        raise ValueError('A valid nonnegative observed cost model is required.')
    spec=[Stratum(str(i),N,K,1/len(groups),0,setup,path) for i,(N,K) in enumerate(groups)]
    if any(x.images<1 or x.starts<1 for x in spec):
        raise ValueError('At least one admissible image and start per stratum is required.')
    bill=math.ceil(pilot/quantum-1e-12)
    minimum=bill+sum(cost(x,(1,),'seconds',quantum) for x in spec)
    census=sum(cost(x,(x.starts,)*x.images,'seconds',quantum) for x in spec)
    return dict(adaptive_coverage_floor_in_ticks=minimum,balanced_full_census_in_ticks=census,
                integer_feasible_unsaturated_window_nonempty=minimum<census,
                margin_in_ticks=census-minimum,common_cost_quantum_s=quantum,
                paid_pilot_in_ticks=bill,census_trajectory_count=sum(x.images*x.starts for x in spec))

def run(locked,locked_sha,registry,out):
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    if sha(locked)!=locked_sha:raise ValueError('Unexpected fixed commissioning record.')
    raw=json.loads(registry.read_text())
    primary=collections.defaultdict(lambda:collections.defaultdict(list))
    for row in raw['records']:
        primary[row['dataset']][row['stratum']].append(len(row['points']))
    source=[q for q in json.loads(locked.read_text()) if q['cap_kind']=='seconds']
    profiles={};cells=[]
    D=.05;keys=set()
    for q in source:
        key=q['target'],q['clicks']; cap=float(q['cap'])
        if (*key,cap) in keys:raise ValueError('Duplicate earlier known budget key.')
        keys.add((*key,cap))
        programs=primary[key[0]]
        if any(len(set(v))!=1 for v in programs.values()):
            raise ValueError('Variable within-stratum starts need a declared alternate full-census formula.')
        groups=[(len(v),v[0]) for k,v in sorted(programs.items())]
        w=window(groups,q['source_median_setup_seconds'],q['source_median_trajectory_seconds'],q['pilot_seconds'],D)
        if key in profiles and profiles[key]!=w:raise ValueError('The source-derived planning inputs unexpectedly varied by tested cap.')
        profiles[key]=w
        x=math.floor(cap/D+1e-12)
        cells.append(dict(target=key[0],endpoint=key[1],previously_locked_budget_s=cap,budget_in_ticks=x,
                         already_allows_fixed_census=x>=w['balanced_full_census_in_ticks'],
                         covered_and_unsaturated=w['adaptive_coverage_floor_in_ticks']<=x<w['balanced_full_census_in_ticks']))
    abs_margin=[w['margin_in_ticks']*D for w in profiles.values()]
    proof=dict(scope='Source price and known target counts only; exactly the earlier locked two-SAM CPU timings. No outcome-dependent cap change, fitting, or new inference.',
               earlier_locked_timing_replay_sha256=locked_sha,timing_registry_sha256=sha(registry),quantum_seconds=D,
               profiles=len(profiles),profiles_with_nonempty_window=sum(w['integer_feasible_unsaturated_window_nonempty'] for w in profiles.values()),
               earlier_tested_caps=len(cells),earlier_caps_within_window=sum(x['covered_and_unsaturated'] for x in cells),
               earlier_caps_already_allowing_census=sum(x['already_allows_fixed_census'] for x in cells),
               source_based_census_minus_adaptive_floor_s={'min':min(abs_margin),'median':statistics.median(abs_margin),'max':max(abs_margin)},
               qualifier='Predicted resource arithmetic, not actual deadline feasibility or effective sample size. No alternate protocol was selected based on previously observed outcomes.',
               per_domain_endpoint=[dict(domain=k[0],endpoint=k[1],**w) for k,w in sorted(profiles.items())],
               earlier_cap_diagnostics=cells)
    atomic_json(out,proof)
    print({k:v for k,v in proof.items() if k not in ('per_domain_endpoint','earlier_cap_diagnostics')})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--locked',type=Path,required=True)
    p.add_argument('--locked-sha',required=True)
    p.add_argument('--registry',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.locked,a.locked_sha,a.registry,a.output)

if __name__=='__main__':main()
