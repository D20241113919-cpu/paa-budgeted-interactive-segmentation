"""Compare schedules using synchronized, physically observed cold/warm traces."""
from __future__ import annotations
import argparse,json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from .common import ROOT,ROUNDS,atomic_json
from .allocation import Stratum,components,pilot_fit,plan,oracle_plan,replay,METHODS
from .analyze import summarize

def ingest(paths,k):
    models=[];data={};headers=[]
    for x in paths:
        q=json.loads(Path(x).read_text()); h=q["meta"]
        model,device=h["model"],h["device"]
        if model in models: raise ValueError("Duplicate model")
        rows={}
        for fr in q["rows"]:
            key=(fr["dataset"],fr["stratum"],fr["id"])
            r=defaultdict(dict)
            for rec in fr["records"]:
                v=next(x for x in rec["steps"] if x["k"]==k)
                r[int(rec["start"]),int(rec["rep"])][rec["condition"]]=v
            assert all(set(r[z])=={"cold","warm"} for z in r)
            n,rho=len(fr["starts"]),h["reps"]
            y=np.zeros((n,rho));times=y.copy();encode=y.copy();costs=y.copy()
            for j in range(n):
                for b in range(rho):
                    c,w=(r[j,b][s] for s in ("cold","warm"))
                    if abs(c["iou"]-w["iou"])>1e-6:
                        raise ValueError(f"Cache conditions predict different masks: {key}/{j}/{b}")
                    y[j,b]=w["iou"];times[j,b]=w["wall_s"]
                    ep=(c["image_encoder_s"] or 0.)+c["preprocessing_s"]
                    encode[j,b]=ep
                    costs[j,b]=c["wall_s"]
            rows[key]={"y":y, "warm":times,"enc":encode,"cold":costs}
        models.append(model)
        data[model]=rows
        headers.append(h)
    assert len({(h["device"],h["policy"],h["manifest_sha256"],h["reps"],h["threads"]) for h in headers})==1
    assert all(set(data[q])==set(data[models[0]]) for q in models)
    grouped=defaultdict(list)
    for ds,g,c in sorted(data[models[0]]):
        cov=[data[m][ds,g,c] for m in models]
        y=np.stack([x["y"] for x in cov],axis=-1)
        warm=np.sum([x["warm"] for x in cov],axis=0)
        enc=np.sum([x["enc"] for x in cov],axis=0)
        cold=np.sum([x["cold"] for x in cov],axis=0)
        grouped[ds,g].append((y,warm,enc,cold))
    model_pairs=tuple(combinations(range(len(models)),2))
    return grouped,models,headers,model_pairs

def run():
    p=argparse.ArgumentParser()
    p.add_argument("--profile",nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--draws",type=int,default=5000)
    a=p.parse_args()
    all_results=[]
    for k in ROUNDS:
        group,models,heads,pairs=ingest(a.profile,k)
        domains=sorted({s[0] for s in group})
        if len(domains)<2:raise ValueError("At least two separated dataset domains needed")
        prep={}
        for (d,g),v in group.items():
            arr=np.stack([p[0] for p in v])
            warm=np.stack([p[1] for p in v]); enc=np.stack([p[2] for p in v])
            cold=np.stack([p[3] for p in v])
            assert np.all(enc>=0) and np.all(warm>=0)
            name=f"{d}/{g}"
            # Encodes measured on actual cold calls; use median encoded time by
            # photo and save the leftover accounting discrepancy to audit additivity.
            prep.setdefault(d,{})[name]=(arr,dict(encode=np.median(enc,axis=(1,2)),rollover=warm),
               float(np.mean(cold-warm-enc)))
        for target in domains:
            strict_exclude={"original_coco":{"original_coco","reserved_coco"},
              "reserved_coco":{"original_coco","reserved_coco"},"berkeley":{"berkeley","grabcut"},"grabcut":{"berkeley","grabcut"}}
            controls=[s for s in domains if s not in strict_exclude.get(target,{target})]
            if not controls:continue
            src={n:x for d in controls for n,x in prep[d].items()}
            tar=prep[target]; source_cost={n:x[1] for n,x in src.items()}
            e=np.median(np.concatenate([x[1]["encode"].ravel() for x in src.values()]))
            p0=np.median(np.concatenate([x[1]["rollover"].ravel() for x in src.values()]))
            spec=[];panels=[];times=[];cv=[]
            H=len(tar)
            for name,(X,F,resid) in tar.items():
                N,K,_,_=X.shape
                spec.append(Stratum(name,N,K,1/H,0,float(e),float(p0)))
                panels.append(X);times.append(F)
                cv.append(components(np.stack([X[...,b]-X[...,a] for a,b in pairs],axis=-1)))
            pilot=pilot_fit([(n,0,v[0]) for n,v in src.items()],len(models),tar.keys(),repetitions=1,measured_cost=source_cost)
            # Fix cost scale using only source measurements. Quantized exact
            # costs use upward rounding, so predicted consumption stays within cap.
            base=H*(e+p0)
            for kind,budget in [("trajectories",j*H) for j in (2,3,5)]+[("seconds",float(j*base+pilot.pilot_seconds)) for j in (1.5,2.5,4.)]:
                q={}
                for m in METHODS:
                    selected=oracle_plan(spec,budget,kind,cv) if m=="oracle_variance" else plan(spec,m,budget,kind,pilot=pilot)
                    z=replay(spec,panels,selected,draws=a.draws,times=times if kind=="seconds" else None)
                    q[m]=dict(plan=selected,metrics=summarize(z))
                rec={"target":target,"source":controls,"models":models,"device":heads[0]["device"],"clicks":k,
                     "cap_kind":kind,"cap":budget,"pilot_seconds":pilot.pilot_seconds,
                     "pilot_trajectories":pilot.pilot_trajectories,
                     "target_profile_cost_residual_seconds":[x[2] for x in tar.values()],
                     "source_median_setup_seconds":float(e),"source_median_trajectory_seconds":float(p0),
                     "scope":"Physically observed synchronized per-step profiles summed in paired finite-panel replay. Report planning and realised-cap overrun separately. Hardware/device comparisons must use the same timing manifest.",
                     "methods":q}
                all_results.append(rec)
        atomic_json(a.output,all_results)
        print("MEASURED-TRACE REPLAY",k,len(all_results),flush=True)
if __name__=="__main__":run()

