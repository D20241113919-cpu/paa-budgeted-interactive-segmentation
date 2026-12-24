"""Retrospective method commissioning using already-saved one/two-click outcomes."""
from __future__ import annotations
import argparse,json,zipfile
from collections import defaultdict
from itertools import combinations
import numpy as np
from .common import BASE, ROOT, atomic_json
from .allocation import (Stratum, METHODS, pilot_fit, components, var_design, plan, oracle_plan, replay, bootstrap_paired)
MODELS=("tiny","small","simpleclick")
def saved_dataset(dataset):
    rows={}
    if dataset=="davis":
        mapping={"tiny":("CV_DAVIS_Holdout_Tiny_Checkpoint.zip","cv_davis_holdout/holdout_partial.json"),
                 "small":("DAVIS_Small_Results.zip","davis_small.json"),
                 "simpleclick":("DAVIS_SimpleClick_Results.zip","davis_simpleclick.json")}
        for k,(fn,key) in mapping.items():
            with zipfile.ZipFile(BASE/fn) as z:rows[k]=json.loads(z.read(key))
    else:
        prefix={"original_coco":"coco","reserved_coco":"transfer"}[dataset]
        rows={k:json.loads((BASE/f"{prefix}_{k}.json").read_text()) for k in MODELS}
    ir=[[(x["sequence"],x["id"],[q["pt"] for q in x["probes"]]) for x in v] for v in rows.values()]
    assert all(ix==ir[0] for ix in ir)
    return rows
def io_panels(dataset,policy,round_id,n):
    rows=saved_dataset(dataset);group=defaultdict(list)
    for multi in zip(*(rows[k] for k in MODELS[:n])):
        g=multi[0]["sequence"];r=[]
        for q in zip(*(x["probes"] for x in multi)):
            r.append([[v["first_iou"] if round_id==1 else v[policy]["second_iou"] for v in q]])
        group[g].append(r)
    # Predeclared complete balanced groups for this diagnostic only; the formal
    # multi-round evaluator includes short-tail strata using their actual sizes.
    return {f"{dataset}/{g}":np.asarray(f) for g,f in group.items() if len(f)==3}
def summarize(result):
    keep={"rmse_iou","rmse_gaps","draws","regret","wrong_rate","practical_wrong_rate","choice_counts",
          "mean_actual_cost","time_budget_overrun_rate","predicted_consumption","allocations","reason","pilot_cost","budget"}
    return {k:v for k,v in result.items() if k in keep}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--draws",type=int,default=3000)
    parser.add_argument("--boot",type=int,default=300)
    parser.add_argument("--output",default=ROOT/"results"/"legacy_optimization_replay.json")
    a=parser.parse_args()
    out=[]
    for policy in ("center","perturbed"):
        for k in (1,2):
            if k==1 and policy!="center":continue
            for n in (2,3):
                datasets={d:io_panels(d,policy,k,n) for d in ("davis","original_coco","reserved_coco")}
                for tar,pa in datasets.items():
                    src="davis" if tar!="davis" else "original_coco"
                    H=len(pa);specs=[Stratum(x,y.shape[0],y.shape[1],1/H,0) for x,y in pa.items()]
                    panels=list(pa.values())
                    pil=pilot_fit([(ky,0,y) for ky,y in datasets[src].items()],n,pa.keys())
                    pairs=tuple(combinations(range(n),2))
                    vari=[components(np.stack([x[...,b]-x[...,a] for a,b in pairs],axis=-1)) for x in panels]
                    for budget in (2*H,3*H,5*H):
                        summaries={}; retained={}
                        for method in METHODS:
                            q=oracle_plan(specs,budget,"trajectories",vari) if method=="oracle_variance" else plan(specs,method,budget,pilot=pil)
                            r=replay(specs,panels,q,draws=a.draws)
                            retained[method]=r
                            summaries[method]={"evaluation":summarize(r),"schedule":q}
                        q=retained["pilot_model_selection"]
                        if "stratum_estimates" in q:
                            for b in ("wide","deep","uniform_balanced","unequal_balanced","neyman_cost","pilot_paired_variance"):
                                if "stratum_estimates" in retained[b]:
                                    ci=bootstrap_paired(q,retained[b],bs=a.boot)
                                    summaries["pilot_model_selection"].setdefault("minus_baseline_95pct_cluster_bootstrap",{})[b]=dict(
                                      zip(("primary_pair_RMSE","strict_wrong_rate","selection_regret","practical_wrong_rate"),ci))
                        record={"target":tar,"pilot_source":src,"panel_strata":H,"models":MODELS[:n],
                                "policy":policy,"clicks":k,"budget":budget,"reference_IoUs":np.mean([y.mean((0,1,2)) for y in panels],axis=0).tolist(),
                                "pilot_keys":pil.pilot_keys,"pilot_cost":pil.pilot_trajectories,"results":summaries}
                        out.append(record)
                        atomic_json(a.output,{"scope":"Retrospective dry run on pre-existing real first/two-click outputs. No new inference; legacy P2 seed variance not estimable. Full-panel oracle and replay scores use target data only after planning. Nominal joint trajectory cost; no hardware claims.","comparisons":out})
                        print(tar,policy,k,n,budget,"done",flush=True)
if __name__=="__main__":main()

