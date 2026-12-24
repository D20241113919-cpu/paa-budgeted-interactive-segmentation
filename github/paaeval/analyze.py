"""Analyze only actual inference records, paired at image/start/policy/seed/click."""
from __future__ import annotations
import argparse, csv, gzip, json, math, os, platform, tempfile, zipfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from .common import ROOT,ROUNDS,RULES,atomic_json,seed,sha
from .allocation import Stratum, METHODS, pilot_fit,plan,oracle_plan,components,replay
from .paired_inference import paired_intervals
from .analysis_resume import AnalysisCases,lock_settings
from . import analysis_projection

MODELS=("sam2-tiny","sam2-small","simpleclick","ritm")
POLICIES=("P1","P2","P3")
def read_bundle(model_paths,manifest,include_extra=False,source_manifest_sha=None,projection_receipts=None):
    """Stream outputs, retain no decoded masks in RAM. Never impute missing states."""
    img={ (f["dataset"],f["id"]): f for f in manifest["records"] }
    if not include_extra:
        img={ k:f for k,f in img.items() if k[0]!="tetris" }
    raw=defaultdict(dict);summary=defaultdict(lambda:defaultdict(CounterDense))
    run_devices=defaultdict(set);sources=[]
    for root in model_paths:
        for p in sorted(Path(root).rglob("*.zip")):
            with zipfile.ZipFile(p) as z:
                if analysis_projection.CONTROL in z.namelist():
                    q,source_sha=analysis_projection.accept(p,z,projection_receipts or {})
                else:
                    q=json.loads(z.read("metrics.json"))
                    source_sha=sha(p)
            find=q["frame"];d=f"{q['meta']['model']}"
            k=(find["dataset"],find["id"])
            if k not in img:continue
            true=img[k]
            match=("points","stratum","shape","rgb_sha256","annotation_encoded_sha256")
            if any(find.get(f)!=true.get(f) for f in match) or (source_manifest_sha is not None and q["meta"].get("manifest_sha256")!=source_manifest_sha):
                raise ValueError(f"Output does not match the frozen image, mask, points, and manifest: {p}")
            b=q["meta"]["max_clicks"]
            if b!=10:raise ValueError(f"Not a full ten-step trace: {p}")
            keys={(tr["policy"],tr["seed"],tr["start_index"]) for tr in q["trajectories"]}
            assert len(keys)==len(q["trajectories"])
            assert keys=={(str(pol),int(s),j) for pol,s in q["meta"]["policies"] for j in range(len(true["points"]))}
            # Model and dataset duplicates are never silently overridden. The
            # same cell can only be merged if raw text and masks match exactly.
            if d in raw[k]:
                old=raw[k][d]
                if old["frame_file_sha256"]!=source_sha:
                    raise ValueError(f"Multiple measured records for {k}/{d}; choose one run explicitly")
                continue
            arr={}; terminal={}
            for t in q["trajectories"]:
                ind=(t["policy"],int(t["seed"]),int(t["start_index"]))
                assert t["first_click"]==[*true["points"][ind[-1]],1]
                steps=t["steps"];assert [p["k"] for p in steps]==list(range(1,11))
                v=np.array([a["iou"] for a in steps]);assert ((v>=0)&(v<=1)).all()
                arr[ind]=v;terminal[ind]=[x["actual_clicks"] for x in steps]
            for j in range(len(true["points"])):
                p1=[v[0] for (pol,s,kj),v in arr.items() if kj==j]
                assert max(p1)-min(p1)<=1e-9,"Same first click diverged across correction arms"
            raw[k][d]={"arr":arr,"steps":terminal,"frame_file_sha256":source_sha,"device":q["meta"]["device"]}
            run_devices[d].add(q["meta"]["device"])
            summary[d][find["dataset"]].add(len(arr))
            sources.append([d,*k,raw[k][d]["frame_file_sha256"]])
    coverage={}
    for d,dd in summary.items():
        coverage[d]={ds:{"images":dd[ds].n,"trajectories":dd[ds].total,
                         "expected_images":sum(z[0]==ds for z in img),"device":sorted(run_devices[d])}
                     for ds in sorted({z[0] for z in img})}
    return img,raw,coverage,sources
class CounterDense:
    def __init__(self):self.n=self.total=0
    def add(self,n):self.n+=1; self.total+=n

def output_flat(path,img,raw):
    fields=("dataset","stratum","image_id","model","device","policy","seed","start_index","nominal_click","actual_click_count","iou")
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=tempfile.NamedTemporaryFile(dir=path.parent,suffix=".csv.gz.part",delete=False)
    temporary=Path(tmp.name);tmp.close()
    with gzip.open(temporary,"wt",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(fields)
        for (ds,k),variants in sorted(raw.items()):
            for m,out in sorted(variants.items()):
                for (p,s,j),vs in sorted(out["arr"].items()):
                    actual=out["steps"][p,s,j]
                    for t,v in enumerate(vs):
                        w.writerow([ds,img[ds,k]["stratum"],k,m,out["device"],p,s,j,t+1,actual[t],repr(float(v))])
    with temporary.open("rb") as f:os.fsync(f.fileno())
    os.replace(temporary,path)

def area(r,gt_area):
    return r.get("area",r.get("gt_area",gt_area.get((r["dataset"],r["id"]),.166)))
def group_panels(img,raw,ds,models,p,k,global_areas):
    selected=defaultdict(list);missing=[]
    for (d,ix),row in img.items():
        if d!=ds:continue
        if not all(m in raw.get((d,ix),{}) for m in models):
            missing.append(ix);continue
        uses=[]
        starts=len(row["points"])
        seq=[s for pol,s in RULES if pol==p]
        for j in range(starts):
            vec=[]
            for s in seq:
                key=(p,s,j)
                try:vec.append([raw[d,ix][m]["arr"][key][k-1] for m in models])
                except KeyError:
                    vec=[];break
            if not vec:uses=[];break
            uses.append(vec)
        if not uses:
            missing.append(ix);continue
        selected[row["stratum"]].append((ix,row,np.array(uses)))
    panels={};meta={}
    for cname,rows in selected.items():
        arr=np.asarray([x[2] for x in rows])
        tier=int(np.digitize(np.mean([area(x[1],global_areas) for x in rows]),[.12,.30]))
        g=f"{ds}/{cname}"
        panels[g]=arr
        meta[g]={"images":len(rows),"starts":arr.shape[1],"tier":tier,"ids":[x[0] for x in rows]}
    return panels,meta,missing
def traits(img):
    # These likelihood-free features are derived from the official target mask,
    # never from a model result. Stable by dataset and geometry.
    from .common import INPUT,ARCHIVES, read_images
    ds=defaultdict(list)
    for (name,_),r in img.items():ds[name].append(r)
    x={}
    for d,rows in ds.items():
        if d not in ARCHIVES:continue
        with zipfile.ZipFile(INPUT/ARCHIVES[d]) as z:
            for r in rows:
                if "area" in r or "gt_area" in r:continue
                _,gt,v=read_images(z,r)
                x[(d,r["id"])]=float((gt&v).sum()/v.sum())
    return x
def named_sets(models):
    out=[tuple(models)]
    if all(m in models for m in ("sam2-tiny","sam2-small")) and len(models)>2:
        out.append(("sam2-tiny","sam2-small"))
    return list(dict.fromkeys(out))
def summarize(p):
    keep={"rmse_iou","rmse_gaps","draws","regret","wrong_rate","practical_wrong_rate","choice_counts","mean_actual_cost","time_budget_overrun_rate","predicted_consumption","allocations","reason","pilot_cost","budget"}
    return {k:v for k,v in p.items() if k in keep}
def derive(args):
    manifest=json.loads(args.manifest.read_text())
    approved_receipts=analysis_projection.receipt_index(getattr(args,"verified_private_projections",None))
    img,raw,cov,sources=read_bundle(args.result_root,manifest,source_manifest_sha=sha(args.manifest),
                                    projection_receipts=approved_receipts)
    args.output.mkdir(parents=True,exist_ok=True)
    coverage={"coverage":cov,"checksum_inventory":sources,"manifest_SHA256":sha(args.manifest)}
    if approved_receipts:
        coverage["checked_projection_receipt_SHA256"]=sha(args.verified_private_projections)
    receipt=args.output/"completed_panel_analysis_receipt.json"
    control=args.output/"analysis_checkpoints"/"settings.json"
    if receipt.exists():
        if args.coverage_only:raise FileExistsError("Keep the sealed analysis; use a separate coverage-only location.")
        saved=json.loads(receipt.read_text())
        if not all((args.output/n).is_file() and sha(args.output/n)==h for n,h in saved["tables"].items()):
            raise ValueError("Saved complete analysis does not match its sealed receipt.")
        if (saved["manifest_SHA256"]!=coverage["manifest_SHA256"] or saved["fully_matched_models"]!=list(args.models)
                or saved["walkthrough_draws"]!=args.draws or saved["stratum_bootstrap_repeats"]!=args.bootstrap
                or json.loads((args.output/"run_coverage.json").read_text())!=coverage
                or (args.flat and "click_level_metrics.csv.gz" not in saved["tables"])):
            raise ValueError("Use a distinct analysis output for changed inputs or options.")
        print("Existing complete analysis and table hashes verified, nothing replaced.",flush=True)
        return
    if args.coverage_only:
        if control.exists():raise FileExistsError("Use a separate coverage-only location; analytical checkpoints are already present.")
        atomic_json(args.output/"run_coverage.json",coverage)
        if raw and args.flat:output_flat(args.output/"click_level_metrics.csv.gz",img,raw)
        return
    areas=traits(img)
    members=defaultdict(list)
    for d,k in img:members[d].append(k)
    incomplete=[]
    for n in args.models:
        for ds in members:
            count=cov.get(n,{}).get(ds,{}).get("images",0)
            if count!=len(members[ds]):incomplete.append([n,ds,count,len(members[ds])])
    if incomplete:
        if control.exists():raise RuntimeError("Do not replace earlier analytical inputs with an incomplete panel.")
        atomic_json(args.output/"run_coverage.json",coverage)
        raise RuntimeError(f"Formal comparisons require complete panels; coverage saved. Missing: {incomplete}")
    out=[];descrip=[]
    toolchain={name:sha(ROOT/"paaeval"/name) for name in
        ("analysis_resume.py","analyze.py","allocation.py","paired_inference.py","panel_diagnostics.py","common.py","analysis_projection.py")}
    settings=lock_settings(manifest_sha256=sha(args.manifest),inventory=sources,models=args.models,
                           draws=args.draws,bootstrap=args.bootstrap,toolchain=toolchain)
    with AnalysisCases(args.output,settings) as book:
        atomic_json(args.output/"run_coverage.json",coverage)
        _derive_cases(args,img,raw,areas,members,out,descrip,book)
def _derive_cases(args,img,raw,areas,members,out,descrip,book):
    for mset in named_sets(args.models):
        for policy in POLICIES:
            for k in ROUNDS:
                X={d:group_panels(img,raw,d,mset,policy,k,areas) for d in members}
                for d,(P,M,missing) in X.items():
                    assert not missing
                    case=book.key(d,mset,policy,k)
                    old=book.get(case)
                    if old is not None:
                        descrip.append(old["descriptive"]);out.extend(old["comparisons"])
                        print("RESUMED ANALYTICAL CASE",d,policy,k,mset,"total comparisons",len(out),flush=True)
                        continue
                    before=len(out)
                    keys=list(P)
                    l=len(P);num=sum(x["images"] for x in M.values())
                    specs=[Stratum(t,v["images"],v["starts"],v["images"]/num if d in ("grabcut","berkeley","tetris") else 1/l,v["tier"]) for t,v in M.items()]
                    panels=list(P.values())
                    strict_exclude={"original_coco":{"original_coco","reserved_coco"},"reserved_coco":{"original_coco","reserved_coco"},
                       "grabcut":{"grabcut","berkeley"},"berkeley":{"grabcut","berkeley"}}
                    out_source=strict_exclude.get(d,{d})
                    src=[(s, m[s]["tier"],p[s]) for ds,(p,m,_miss) in X.items() if ds not in out_source for s in p]
                    pilots=pilot_fit(src,len(mset),keys)
                    pairs=tuple(combinations(range(len(mset)),2))
                    cs=[components(np.stack([x[...,b]-x[...,a] for a,b in pairs],axis=-1)) for x in panels]
                    means=sum(s.weight*x.mean((0,1,2)) for s,x in zip(specs,panels))
                    levels=sum(s.weight*c for s,c in zip(specs,cs))
                    descrip.append({"target":d,"model_set":mset,"policy":policy,"round":k,"means":means.tolist(),
                                    "model_pairs":pairs,"variance_components":levels.tolist(),"stratum_count":l})
                    for b in (2*l,3*l,5*l):
                        results={};store={}
                        for mode in METHODS:
                            q=oracle_plan(specs,b,"trajectories",cs) if mode=="oracle_variance" else plan(specs,mode,b,pilot=pilots)
                            rez=replay(specs,panels,q,draws=args.draws)
                            results[mode]={"metrics":summarize(rez),"recipe":q}
                            store[mode]=rez
                        wide_deep=None
                        if args.bootstrap and all("stratum_estimates" in store[n] for n in ("wide","deep")):
                            wide_deep=paired_intervals(store["wide"],store["deep"],bs=args.bootstrap)
                        if args.bootstrap and "stratum_estimates" in store["pilot_model_selection"]:
                            Q={}
                            sure=store["pilot_model_selection"]
                            for mode in ("wide","deep","uniform_balanced","unequal_balanced","neyman_cost","pilot_paired_variance"):
                                peer=store[mode]
                                if "stratum_estimates" in peer:
                                    Q[mode]=paired_intervals(sure,peer,bs=args.bootstrap)
                            results["pilot_model_selection"]["minus_baseline_CI"]=Q
                        out.append({"target":d,"model_set":mset,"policy":policy,"clicks":k,"budget":b,
                                    "pilot_source_strata":pilots.pilot_keys,"pilot_trajectories":pilots.pilot_trajectories,
                                    "reference_iou":means.tolist(),"results":results,"wide_minus_deep_CI":wide_deep})
                    book.put(case,descrip[-1],out[before:])
                    print("ANALYZED",d,policy,k,mset,"cumulative",len(out),flush=True)
    assert len(descrip)==len(named_sets(args.models))*len(members)*len(POLICIES)*len(ROUNDS)
    assert len(out)==3*len(descrip)
    atomic_json(args.output/"budget_comparisons.json",out)
    atomic_json(args.output/"round_descriptives.json",descrip)
    if raw and args.flat:
        output_flat(args.output/"click_level_metrics.csv.gz",img,raw)
    from .panel_diagnostics import DOMAINS,summarize_core
    if set(members)==set(DOMAINS):
        d=summarize_core(descrip,out)
        atomic_json(args.output/"full_panel_diagnostics.json",d)
        sealed_tables=["run_coverage.json","budget_comparisons.json","round_descriptives.json","full_panel_diagnostics.json"]
        if args.flat:sealed_tables.append("click_level_metrics.csv.gz")
        atomic_json(args.output/"completed_panel_analysis_receipt.json",{
            "evidence_scope":"Completed frozen primary analysis only. Native logit coverage and external archival verification are separate.",
            "manifest_SHA256":sha(args.manifest),
            "fully_matched_models":list(args.models),"analyzed_domains":sorted(members),
            "walkthrough_draws":args.draws,"stratum_bootstrap_repeats":args.bootstrap,
            "analysis_checkpoint_proof":book.control_receipt(),
            "tables":{name:sha(args.output/name) for name in sealed_tables}})
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--result-root",nargs="+",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=ROOT/"data_manifests"/"frozen_panel.json")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--coverage-only",action="store_true")
    p.add_argument("--verified-private-projections",type=Path,help="Private, owner-authorized source custody and case ledger; projections are refused by default.")
    p.add_argument("--draws",type=int,default=4000)
    p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--flat",action="store_true")
    p.add_argument("--models",nargs="+",default=MODELS)
    derive(p.parse_args())
if __name__=="__main__":main()

