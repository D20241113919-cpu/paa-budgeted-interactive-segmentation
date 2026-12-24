"""Outcome-blind sensitivity of finite-panel model means and rank changes."""
from __future__ import annotations
import argparse,json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from .common import ROOT,ROUNDS,atomic_json,sha
from .analyze import MODELS,POLICIES,read_bundle

def policy_cell(row,out,policy,k,remove_inherited_offmask=False):
    points=tuple(range(len(row["points"])))
    skipped=set(row.get("outside_gt_recorded_starts",())) if remove_inherited_offmask else set()
    keep=[i for i in points if i not in skipped]
    if not keep:raise ValueError("No observed support remains")
    averages=[]
    for i in keep:
        matched=[v[k-1] for (p,_,s),v in out["arr"].items() if p==policy and s==i]
        if not matched or (policy in ("P2","P3") and len(matched)!=5):
            raise ValueError("Missing actual seed-matched observed trajectories")
        averages.append(float(np.mean(matched)))
    return float(np.mean(averages))

def reference_weights(dataset,cohort,groups):
    n=len(cohort);H=len(groups)
    return {g:len(l)/n if dataset in ("berkeley","grabcut","tetris") else 1/H for g,l in groups.items()}

def summarize_by_domain(images,results,models,policy,k):
    """The main estimates retain all targets and both classic domains."""
    D=defaultdict(list)
    for case,x in images.items():D[case[0]].append((case,x))
    output=[]
    for ds,cohort in D.items():
        groups=defaultdict(list); values={};available={};photos=defaultdict(list)
        absent=[]
        for key,row in cohort:
            if not all(m in results.get(key,{}) for m in models):
                absent.append(key);continue
            target=results[key]
            groups[row["stratum"]].append(key)
            photos[row["rgb_sha256"]].append(key)
            values[key]=np.array([policy_cell(row,target[kmodel],policy,k) for kmodel in models],float)
            available[key]=np.array([policy_cell(row,target[m],policy,k,True) for m in models],float)
        if absent:raise ValueError(f"Formal sensitivity requires all matched cells before a rank: {ds}, missing {len(absent)}")
        w=reference_weights(ds,cohort,groups)
        primary=sum(w[g]*np.mean([values[x] for x in keys],axis=0) for g,keys in groups.items())
        clicks_removed=sum(w[g]*np.mean([available[x] for x in keys],axis=0) for g,keys in groups.items())
        # A distinct fixed estimand: one mean per exact photo. Every target gets
        # a within-photo contribution; no observation is discarded for outcome.
        per_photo=np.mean([np.mean([values[x] for x in keys],axis=0) for keys in photos.values()],axis=0)
        same_unweighted_averaging=np.mean(list(values.values()),axis=0)
        output.append({"dataset":ds,"policy":policy,"clicks":k,"cases":len(cohort),"distinct_rgb":len(photos),
                      "groups":len(groups),"inherited_offmask_starts":sum(len(a.get("outside_gt_recorded_starts",())) for _,a in cohort),
                      "primary_group_weighted_iou":primary.tolist(),
                      "group_weighted_excluding_only_inherited_offmask_starts_iou":clicks_removed.tolist(),
                      "strictly_equal_target_weight_for_duplicate_sensitivity_iou":same_unweighted_averaging.tolist(),
                      "strictly_equal_rgb_weight_then_equal_target_within_rgb_iou":per_photo.tolist(),
                      "estimand_note":"RGB weighting is compared with equal target weighting, not called the same stratified estimand."})
    return output

def contrasts(rows,models):
    Q={(x["dataset"],x["clicks"],x["policy"]):x for x in rows}
    out=[]
    for (d,k) in sorted({(x["dataset"],x["clicks"]) for x in rows}):
        for a,b in combinations(POLICIES,2):
            x=np.asarray(Q[d,k,a]["primary_group_weighted_iou"]);y=np.asarray(Q[d,k,b]["primary_group_weighted_iou"])
            gaps=[]
            for i,j in combinations(range(len(models)),2):
                ga=x[j]-x[i];gb=y[j]-y[i]
                gaps.append({"model_pair":[models[i],models[j]],"gap_under_first_policy":float(ga),
                    "gap_under_second_policy":float(gb),"strict_sign_reversal":bool(ga*gb<0),
                    "both_beyond_practical_0p01":bool(ga*gb<0 and min(abs(ga),abs(gb))>0.01)})
            out.append({"dataset":d,"clicks":k,"policies":[a,b],"matched_pair_gaps":gaps,
                        "scope":"finite-panel phase-robust comparison; not independent user behavior or a significance claim"})
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,default=ROOT/"data_manifests/frozen_panel.json")
    p.add_argument("--results",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--models",nargs="+",default=MODELS)
    a=p.parse_args();images,r,cover,provenance=read_bundle(a.results,json.loads(a.manifest.read_text()))
    complete=[]
    for k in ROUNDS:
        for p in POLICIES:
            complete.extend(summarize_by_domain(images,r,a.models,p,k))
    atomic_json(a.output,{"panel_sha256":sha(a.manifest),"models":a.models,
            "photo_and_offmask_sensitivity":complete,"policy_ranking_comparisons":contrasts(complete,a.models),
            "scope":"Uses genuine saved primary predictions only, no imputation. Source-image sensitivity preserves earlier tested classic datasets and all primary data."})
if __name__=="__main__":main()
