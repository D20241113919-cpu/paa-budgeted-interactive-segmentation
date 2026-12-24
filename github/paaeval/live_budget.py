"""Prospective execution, not a replay: spend one declared wall-clock budget."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, time, zipfile
from collections import defaultdict
from dataclasses import replace
from datetime import datetime,timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from .allocation import METHODS, Stratum, Pilot, components, noisy_pilot_components, plan
from .common import ROOT,INPUT,ARCHIVES,atomic_json,read_images,pick_corrective,correction_seed,calc_iou,seed,sha,ROUNDS
from .models import SAM

DEPLOYABLE=tuple(m for m in METHODS if m!="oracle_variance")
ADAPTIVE=("neyman_cost","pilot_paired_variance","pilot_model_selection")
FAMILIES={"original_coco":{"original_coco","reserved_coco"},
          "reserved_coco":{"original_coco","reserved_coco"},
          "berkeley":{"berkeley","grabcut"},"grabcut":{"berkeley","grabcut"}}

def freeze_assignment(spec,metadata,parts,draw):
    """Rows are frozen registry metadata. No target outcomes are accepted."""
    if len(spec)!=len(parts):raise ValueError("Mismatched strata and allocations")
    out=[]
    for s,p in zip(spec,parts):
        choices=sorted(metadata[s.key],key=lambda x:x["id"])
        if (len(choices),len(choices[0]["points"]))!=(s.images,s.starts):
            raise ValueError("Manifest disagrees with scheduling dimensions")
        if not 1<=len(p)<=s.images or any(not 1<=x<=s.starts for x in p):
            raise ValueError("Bad image/start allocation")
        r=np.random.default_rng(seed(draw,"live-target",s.key))
        ix=r.permutation(s.images)
        pt=np.stack([r.permutation(s.starts) for _ in choices])
        cases=[]
        for i,n in zip(ix,p):
            q=choices[i]
            cases.append({"dataset":q["dataset"],"id":q["id"],"start_ids":pt[i,:n].tolist(),"seed":0})
        out.append({"key":s.key,"weight":s.weight,"cases":cases})
    return out

def _banks(models,z,frame):
    if frame["dataset"] not in z:z[frame["dataset"]]=zipfile.ZipFile(INPUT/ARCHIVES[frame["dataset"]])
    image,gt,valid=read_images(z[frame["dataset"]],frame)
    parts=[]
    for m in models:
        if hasattr(m,"emb"):del m.emb
        m.sync()
        parts.append(m.load(image))
        m.sync()
    return gt,valid,parts

def _do_one(model,row,gt,valid,j,policy,rep,last,deadline=float("inf"),origin=None):
    history=[(*row["points"][j],1)]
    logits=None;mask=None;closed=None
    output=[]
    for k in range(1,last+1):
        begin=time.perf_counter()
        if begin>=deadline:break
        new=history[-1] if k==1 else None
        step_seed=None
        if k>1 and not closed:
            step_seed=correction_seed(row,j,policy,rep,k)
            new,closed=pick_corrective(gt,mask,valid,history,policy,step_seed)
            if not closed:history.append(new)
        if not closed:
            a,_=model.step_batch([history],None if logits is None else [logits]);mask,logits,_=a[0]
        rec={"click_count":k,"observed_clicks":len(history),"new_click":new,"seed":step_seed,
             "mask_packbits_sha256":hashlib.sha256(np.packbits(mask,axis=None).tobytes()).hexdigest(),
             "iou":calc_iou(mask,gt,valid),"terminated":closed}
        model.sync()
        end=time.perf_counter()
        rec.update({"start_mono_offset_s":begin-origin if origin is not None else None,
                    "arrived_mono_offset_s":end-origin if origin is not None else None,
                    "arrived_within_cap":end<=deadline,
                    "running_call_elapsed_s":end-begin})
        output.append(rec)
        if end>deadline:break
    return output

def independently_acquire_pilot(models,groups,domain,policy,k,draw, max_groups=2):
    """Freshly acquire pilot masks and both measured setup and rollover.

    Pick all images/starts from metadata before inference. The source-only fit
    uses exactly the registered observations; charging measures the entire
    acquisition plus fit, not an assumed constant or a hypothetical cost.
    """
    candidates=[]
    for key,rows in groups.items():
        if key.split("/",1)[0] in FAMILIES.get(domain,{domain}):continue
        if len(rows)<2 or min(len(r["points"]) for r in rows)<2:continue
        candidates.append((key,rows))
    chosen=sorted(candidates,key=lambda r:seed(draw,"pilot-strata-v1",r[0]))[:max_groups]
    if not chosen:raise ValueError("No independent pilot stratum with two images and starts")
    source=[];z={};setup=[];rollover=[];pilot_cells=[]
    t0=time.perf_counter()
    try:
        with torch.inference_mode():
            for key,choices in chosen:
                choices=sorted(choices,key=lambda x:x["id"])
                r=np.random.default_rng(seed(draw,"pilot-draws-v1",key))
                paired=[]
                for i in r.choice(len(choices),2,replace=False):
                    d=choices[i]
                    t=time.perf_counter();gt,ok,_=_banks(models,z,d)
                    setup.append(time.perf_counter()-t)
                    accept=[]
                    for start in r.permutation(len(d["points"]))[:2]:
                        t=time.perf_counter()
                        observed=[_do_one(m,d,gt,ok,int(start),policy,0,k) for m in models]
                        rollover.append(time.perf_counter()-t)
                        accept.append([x[-1]["iou"] for x in observed])
                        pilot_cells.append({"stratum":key,"dataset":d["dataset"],"id":d["id"],
                                            "start":int(start),"clicks":k,"paired_curve":observed})
                    paired.append(accept)
                source.append((key,np.asarray(paired)[:,:,None,:]))
    finally:
        for r in z.values():r.close()
    pairs=tuple(combinations(range(len(models)),2))
    local=[]
    for key,a in source:
        delta=np.stack([a[...,j]-a[...,i] for i,j in pairs],axis=-1)
        local.append((noisy_pilot_components(delta),delta.mean(axis=(0,1,2))))
    between=np.mean([q[0] for q in local],axis=0)
    mu=np.stack([q[1] for q in local],axis=0)
    se=mu.std(0,ddof=1)/np.sqrt(len(local)) if len(local)>1 else np.sqrt(between.sum(0))
    n=len(pilot_cells)
    q=Pilot(np.repeat(between[None],3,axis=0),mu.mean(0),se,n,None,tuple(k for k,_ in source),pairs)
    t=time.perf_counter()-t0
    q=replace(q,pilot_seconds=t)
    return q,{"pilot_seconds":t,"source_cells":pilot_cells,"image_setup_s":setup,"paired_rollover_s":rollover,
              "source_keys":q.pilot_keys,"between_within_seed":between.tolist(),
              "paired_delta":q.means.tolist(),"paired_delta_se":q.errors.tolist(),
              "estimated_setup_seconds":float(np.median(setup)),"estimated_trajectory_seconds":float(np.median(rollover))}

def execute_locked(bench,manifest,mode,recipe,assignment,policy,k,initial_cost):
    if mode not in DEPLOYABLE:raise ValueError(mode)
    deadline_start=time.perf_counter()
    if not assignment or not recipe.get("allocations"):
        return {"arm":mode,"recipe":recipe,"assignment":assignment,"design_complete_and_within_limit":False,
                "completion_reason":recipe.get("reason","no allocated target observations"),"no_choice_if_censored":True,"rows":[],
                "observed_unusable_rows":[],"eligible_paired_complete_count":0,"completed_target_trajectories":0,"planned_trajectories":0,
                "charged_pilot_and_planning_s":initial_cost,"actual_total_wall_s":None,
                "source_pilot_cost_alone_exceeds_cap":initial_cost>recipe.get("budget",float("inf"))}
    deadline=deadline_start+recipe["budget"]-initial_cost
    if initial_cost<0 or deadline<=deadline_start:raise ValueError("Pilot/schedule cost invalid")
    z={};rows=[];late=[];ended=None;image_attempts=[]
    try:
        with torch.inference_mode():
            for h,arm in enumerate(assignment):
                for v in arm["cases"]:
                    key=v["dataset"],v["id"];r=manifest[key]
                    if time.perf_counter()>=deadline:ended="deadline before next image";break
                    setup_begin=time.perf_counter()
                    gt,ok,setup=_banks(bench,z,r)
                    setup_end=time.perf_counter()
                    image_attempts.append({"image":key,"started_offset_s":setup_begin-deadline_start,
                                          "arrived_offset_s":setup_end-deadline_start,
                                          "within_cap":setup_end<=deadline,"timing":setup})
                    if setup_end>deadline:
                        ended="unable to preempt in-flight image I/O or image-encoder setup";break
                    for b in v["start_ids"]:
                        ts=time.perf_counter()
                        results=[_do_one(m,r,gt,ok,b,policy,v["seed"],k,deadline,deadline_start) for m in bench]
                        finish=time.perf_counter()
                        record={"stratum":arm["key"],"stratum_index":h,"case":[*key,b],"paired_wall_s":finish-ts,
                                "started_target_offset_s":ts-deadline_start,"arrived_target_offset_s":finish-deadline_start,
                                "arrival_total_with_pilot_s":finish-deadline_start+initial_cost,"setup_parts":setup,
                                "model_curves":results}
                        if finish>deadline or any(len(c)!=k or not all(u["arrived_within_cap"] for u in c) for c in results):
                            late.append(record)
                            ended="arrival after deadline or incomplete paired path; in-flight operation was not preemptible";break
                        rows.append(record)
                    if ended:break
                if ended:break
    finally:
        for x in z.values():x.close()
    for m in bench:m.sync()
    total=time.perf_counter()-deadline_start+initial_cost
    survivors=sum(len(x["start_ids"]) for v in assignment for x in v["cases"])
    done=len(rows)==survivors and total<=recipe["budget"]
    score=None
    if done:
        est=np.zeros(len(bench))
        for arm in assignment:
            hold=[]
            for case in arm["cases"]:
                tr=[r for r in rows if r["case"][:2]==[case["dataset"],case["id"]]]
                assert len(tr)==len(case["start_ids"])
                hold.append(np.mean([[m[-1]["iou"] for m in r["model_curves"]] for r in tr],axis=0))
            est+=arm["weight"]*np.mean(hold,axis=0)
        score={"estimated_iou":est.tolist(),"winner_index":int(est.argmax())}
    return {"arm":mode,"recipe":recipe,"assignment":assignment,"planned_trajectories":survivors,
            "completed_target_trajectories":len(rows),"actual_total_wall_s":total,
            "observed_overrun_s":max(0.,total-recipe["budget"]),
            "charged_pilot_and_planning_s":initial_cost,"completion_reason":ended,
            "design_complete_and_within_limit":done,"no_choice_if_censored":True,"estimate":score,
            "deadline_offset_after_charged_pilot_s":deadline-deadline_start,
            "eligible_paired_complete_count":len(rows),"clock":"perf_counter monotonic; offsets relative to target trial",
            "image_attempts":image_attempts,"rows":rows,"observed_unusable_rows":late}

def run(program,destination):
    for m in program["models"]:
        if m not in {"sam2-tiny","sam2-small"}:raise ValueError("Paired synchronized live-model adapter supports the two SAM checkpoints only")
    if program["device"]=="cuda" and not torch.cuda.is_available():raise RuntimeError("Cannot substitute CPU")
    if len(set(program["modes"]))!=len(program["modes"]):raise ValueError("Duplicate arms")
    if not set(program["modes"])<=set(DEPLOYABLE):raise ValueError("Oracle/unregistered mode is not deployable")
    if any(k not in ROUNDS for k in program["clicks"]):raise ValueError("Invalid click count")
    torch.set_num_threads(program.get("threads",1));torch.set_num_interop_threads(1)
    torch.manual_seed(20261217)
    fn=Path(program["manifest"])
    if sha(fn)!=program["manifest_sha256"]:raise RuntimeError("Frozen matched-panel manifest does not match")
    records=json.loads(fn.read_text())["records"];target=program["target"]
    manifest={(r["dataset"],r["id"]):r for r in records}
    assert len(records)==len(manifest)
    groups=defaultdict(list)
    hh={r["rgb_sha256"] for r in records if r["dataset"]==target}
    for r in records:
        if r["dataset"]==target or r["rgb_sha256"] not in hh:
            groups[f"{r['dataset']}/{r['stratum']}"].append(r)
    target_groups={k:v for k,v in groups.items() if k.split("/",1)[0]==target}
    if not target_groups:raise ValueError("Empty target")
    loading=time.perf_counter()
    models=[SAM(x,program["device"],1) for x in program["models"]]
    duration=time.perf_counter()-loading
    report={"program":program,"result_scope":"True prospective forward-pass arms on a frozen panel. Shared disjoint pilot acquisition is separately measured and charged for each adaptive arm; setup, CPU policy, image/mask I/O and wall synchronization counted. Only complete within-cap runs get a model choice. Serial arms; model initialization and unscored warmup separately timed; file writes excluded. No oracle. No task-completion or primary-result claim from this timing commissioning panel.",
      "software":{"torch":torch.__version__,"python":platform.python_version(),"cuda_runtime":torch.version.cuda,
                  "platform":platform.platform(),"processor":platform.processor()},
      "device":torch.cuda.get_device_name() if program["device"]=="cuda" else "CPU",
      "origin_utc":datetime.now(timezone.utc).isoformat(),"models":[m.info for m in models],
      "model_initialize_s":duration,"source_declared_caps_s":{},"completed_scenarios":[]}
    zs={};warmup0=time.perf_counter()
    try:
        with torch.inference_mode():
            # Separate unscored warm-up uses an outside-family, nonduplicate image.
            warm=next(v[0] for g,v in groups.items() if g.split("/",1)[0] not in FAMILIES.get(target,{target}))
            gt,ok,_=_banks(models,zs,warm)
            for m in models:_do_one(m,warm,gt,ok,0,"P1",0,2)
    finally:
        for r in zs.values():r.close()
    report["warmup_s"]=time.perf_counter()-warmup0
    atomic_json(destination,report)
    for ck in program["clicks"]:
        pilot,z=independently_acquire_pilot(models,groups,target,program.get("policy","P1"),ck,program["seed"])
        setup=z["estimated_setup_seconds"];roll=z["estimated_trajectory_seconds"]
        spec=[Stratum(n,len(v),len(v[0]["points"]),1/len(target_groups),0,setup,roll) for n,v in sorted(target_groups.items())]
        assert all(x.key not in pilot.pilot_keys for x in spec)
        common_floor=(len(spec)*(setup+roll)+pilot.pilot_seconds+.05*(len(spec)+2))
        # This floor sees only source costs and target counts. It cannot use any
        # held-out outcome. Fixed low caps remain useful separately as stress tests.
        source_caps=[round(common_floor*x,3) for x in program.get("source_common_cap_multipliers",[])]
        report["source_declared_caps_s"][str(ck)]={"source_common_feasible_predicted_floor_s":common_floor,
                                                   "source_only_multiples":source_caps}
        for cap in sorted(set(program.get("caps_s",[])+source_caps)):
            all_feasible=all("allocations" in plan(spec,mode,cap,"seconds",pilot=pilot) for mode in program["modes"])
            # Paired assignments: a single deterministic ordering of shared draws;
            # across consecutive trial blocks, use circular Latin rotations.
            rng=np.random.default_rng(seed(program["seed"],"arm-order",ck,cap))
            ordering=rng.permutation(program["modes"])
            for draw in range(program["draws"]):
                for mode in np.roll(ordering,draw).tolist():
                    t=time.perf_counter()
                    chosen=plan(spec,mode,cap,"seconds",pilot=pilot)
                    assignment=freeze_assignment(spec,target_groups,chosen["allocations"],seed(program["seed"],draw)) if "allocations" in chosen else []
                    lock_payload={"recipe":chosen,"assignment":assignment,"condition":{
                        "target":target,"round":ck,"draw":draw,"mode":mode,"cap":cap,
                        "registered_manifest_SHA256":program["manifest_sha256"]}}
                    commitment=hashlib.sha256(json.dumps(lock_payload,sort_keys=True,allow_nan=False).encode()).hexdigest()
                    lock_path=destination.parent/(destination.stem+"_locks")/(commitment+".json")
                    if lock_path.exists():raise FileExistsError(lock_path)
                    atomic_json(lock_path,{**lock_payload,"plan_commitment_sha256":commitment,
                               "locked_utc_before_target":datetime.now(timezone.utc).isoformat()})
                    initial=(pilot.pilot_seconds if mode in ADAPTIVE else 0.)+(time.perf_counter()-t)
                    a=execute_locked(models,manifest,mode,chosen,assignment,program.get("policy","P1"),ck,initial)
                    a.update({"clicks":ck,"cap_s":cap,"draw":draw,"all_arms_predicted_feasible":all_feasible,
                              "cap_definition":"source-only common feasible multiple" if cap in source_caps else "fixed external test", "prospective_lock_sha256":commitment,
                              "archived_plan_relative_path":lock_path.relative_to(destination.parent).as_posix(),
                              "pilot":z if mode in ADAPTIVE else None})
                    report["completed_scenarios"].append(a)
                    atomic_json(destination,report)
                    print("LIVE",ck,cap,draw,mode,a.get("completed_target_trajectories",0),a.get("planned_trajectories",0),
                          round(a.get("actual_total_wall_s") or 0.,4),a["design_complete_and_within_limit"],flush=True)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("program",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError("Refusing to overwrite prior prospective timing evidence")
    run(json.loads(a.program.read_text()),a.output)
if __name__=="__main__":main()
