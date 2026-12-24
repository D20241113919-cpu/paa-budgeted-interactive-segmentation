"""Paired increments along measured trajectory prefixes, not differences of medians."""
from __future__ import annotations
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import ROOT,ROUNDS,sha,seed,atomic_json

STAGES=('wall_s','correction_s','prompt_decoder_s','joint_predictor_s','internal_calls')
CONDITIONS=('cold','warm')
INTERVALS=((1,2),(2,3),(3,5),(5,10),(1,10))

def summarize(profile,manifest,boot=3000):
    raw=json.loads(profile.read_text())
    h=raw['meta']; source=json.loads(manifest.read_text())
    expected={(x['dataset'],x['id']):x for x in source['records']}
    rows=raw['rows']; observed={(x['dataset'],x['id']) for x in rows}
    if len(rows)!=len(observed) or observed!=set(expected) or h['manifest_sha256']!=sha(manifest):
        raise ValueError(f"Only a complete manifest-matched set of real timing rows is eligible: {profile}")
    if h['reps']<1 or h['device'] not in ('cpu','cuda'):raise ValueError('Invalid device or repeat declaration')
    if boot<100:raise ValueError('Use at least 100 bootstrap samples.')
    C=defaultdict(lambda:defaultdict(list)); active=defaultdict(int)
    for r in rows:
        d=r['dataset']; f=expected[d,r['id']]
        if f['points']!=r['starts'] or f['stratum']!=r['stratum']:raise ValueError('Wrong timing observation keys')
        slots=set()
        for z in r['records']:
            s=(z['condition'],z['rep'],z['start'])
            if s in slots or z['scope']!='profile' or z['policy']!=h['policy']:raise ValueError('Mismatched or calibration trajectory')
            slots.add(s)
            if tuple(a['k'] for a in z['steps'])!=ROUNDS:raise ValueError('Wrong timing checkpoints')
            q={a['k']:a for a in z['steps']}
            g=(d,r['stratum'])
            for a,b in INTERVALS:
                v=[None if q[a][st] is None or q[b][st] is None else float(q[b][st]-q[a][st]) for st in STAGES]
                if v[0]<0. or any(x is not None and (x < -1e-12 or not np.isfinite(x)) for x in v):
                    raise ValueError('Non-monotonic synchronized prefix measurement')
                key=(z['condition'],a,b)
                C[key][g].append(v)
                active[key]+=q[b]['actual_clicks']>q[a]['actual_clicks']
        if slots!={(c,j,i) for c in CONDITIONS for j in range(h['reps']) for i in range(len(r['starts']))}:
            raise ValueError('Incomplete same-start cold/warm profiles')
    result=[]
    for key,gr in sorted(C.items()):
        dgroups=defaultdict(list)
        for (d,g),out in sorted(gr.items()):dgroups[d].append((g,out))
        G=sum(map(len,dgroups.values()))
        counts=sum(len(x) for x in gr.values())
        rng=np.random.default_rng(seed('timing-prefix-cluster',*key))
        indices={d:rng.integers(0,len(groups),size=(boot,len(groups))) for d,groups in dgroups.items()}
        metrics={}
        for column,st in enumerate(STAGES):
            vals={d:[[v[column] for v in records] for group_id,records in groups] for d,groups in dgroups.items()}
            flat=[x for group in vals.values() for v in group for x in v]
            if not any(v is not None for v in flat):
                metrics[st]=None
                continue
            if not all(v is not None for v in flat):raise ValueError('An instrumented stage appears only on some paths')
            draws=[]
            for i in range(boot):
                samples=[u for d,inds in indices.items() for j in inds[i] for u in vals[d][j]]
                draws.append(np.median(samples))
            metrics[st]=dict(median_paired_increment=float(np.median(flat)),
               descriptive_group_bootstrap_95pct=np.quantile(draws,[.025,.975]).tolist())
        result.append(dict(cache_condition=key[0],from_click=key[1],to_click=key[2],metrics=metrics,
                           actual_timing_paths=counts,paths_with_additional_actual_clicks=active[key],
                           groups=G,fixed_domains=len(dgroups)))
    return dict(model=h['model'],device=h['device'],threads=h.get('threads'),runtime=h['torch'],
          manifest_sha256=h['manifest_sha256'],profile_sha256=sha(profile),fixed_photo_count=len(rows),policy=h['policy'],
          scope='Same true trajectory, difference between cumulative endpoints. Medians of differences, not differences of medians. All terminal repeats are retained.',
          uncertainty='Resample timing strata within each frozen domain, preserving paired prefixes and all observations in a stratum. Pointwise descriptive 95% interval with few strata, not population coverage or a hardware-only comparison.',
          units='Seconds for each timed stage, number of physical calls for internal_calls.',results=result)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',nargs='+',required=True,type=Path)
    p.add_argument('--registry',default=ROOT/'data_manifests/timing_panel.json',type=Path)
    p.add_argument('--bootstrap',default=3000,type=int)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    result=[summarize(f,a.registry,a.bootstrap) for f in a.profile]
    atomic_json(a.output,result)
    for x in result:
        for g in x['results']:
            if g['from_click']==1 and g['to_click']==10:
                print(x['model'],x['device'],g['cache_condition'],g['metrics']['wall_s'],g['actual_timing_paths'],g['groups'],flush=True)

if __name__=='__main__':main()
