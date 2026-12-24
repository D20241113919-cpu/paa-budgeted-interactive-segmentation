"""Separate simulator work from amortized instrumented predictor work.

Batched work here explains run throughput only; the synchronized single-path
profiler remains the source for machine latency and compute-cap replay.
"""
from __future__ import annotations
import argparse, csv, json, math, os, tempfile, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import ROUNDS, sha, atomic_json
FIELDS=("dataset","stratum","image_id","model","device","policy","seed","start_index",
        "nominal_clicks","actual_clicks","quality_iou","click_simulator_wall_s",
        "share_prompt_preparation_s","share_decoder_s","share_joint_predictor_s",
        "share_mask_postprocess_s","share_predictor_total_s","share_forward_calls",
        "one_photo_preprocessing_s","one_photo_encoder_s","weights_sha256","archive_sha256",
        "source_capture","wall_scope")
def assess_file(p):
    with zipfile.ZipFile(p) as z:q=json.loads(z.read("metrics.json"))
    meta=q["meta"];frame=q["frame"];case=meta["model"];device=meta["device"]
    fmt=(q.get("logits_record") or {}).get("schema")
    st=q["decodes"];tm=q.get("timing") or {}
    pic=tm.get("image_preprocessing_s")
    encoder=tm.get("image_encoder_s")
    d={}
    for i,n in enumerate(st):
        batch=float(n["batch"])
        if batch<1 or not batch.is_integer():raise ValueError(f"{p}: invalid batch count")
        names=("prompt_prep_s","prompt_decoder_s","joint_predictor_s","mask_postprocessing_s","end_to_end_batch_s","calls")
        d[i]={x:n.get(x)/batch if n.get(x) is not None else None for x in names}
        if any(o<0 or not math.isfinite(o) for o in d[i].values() if o is not None):
            raise ValueError(f"{p}: invalid timing")
    wkey="model.safetensors_sha256" if case.startswith("sam2") else "weights_sha256"
    prov=p.parent.parent/"run_metadata.json"
    w=json.loads(prov.read_text())["predictor"].get(wkey) if prov.is_file() else None
    src=sha(p)
    valid=set()
    for r in q["trajectories"]:
        key=(r["policy"],r["seed"],r["start_index"])
        if key in valid:raise ValueError(f"{p}: duplicate trajectory keys")
        valid.add(key)
        cost=defaultdict(float);optional_exists=set()
        for n,s in enumerate(r["steps"],1):
            if s["k"]!=n:raise ValueError(f"{p}: invalid click sequence")
            cost["policy_s"]+=s.get("policy_s") or 0.
            if s["decode_idx"] is not None:
                t=d[s["decode_idx"]]
                for k,u in t.items():
                    if u is not None:
                        optional_exists.add(k);cost[k]+=u
            if n in ROUNDS:
                yield [frame["dataset"],frame["stratum"],frame["id"],case,device,*key,
                   n,s["actual_clicks"],s["iou"],cost["policy_s"],cost["prompt_prep_s"],
                   cost["prompt_decoder_s"] if "prompt_decoder_s" in optional_exists else None,
                   cost["joint_predictor_s"] if "joint_predictor_s" in optional_exists else None,
                   cost["mask_postprocessing_s"],cost["end_to_end_batch_s"],cost["calls"],pic,encoder,w,src,
                   fmt or "mask and metrics","Instrumented batch shares, not independent trajectory latency"]

def run(paths,out_file,summary_file):
    out_file.parent.mkdir(parents=True,exist_ok=True)
    acc=defaultdict(lambda:defaultdict(list))
    cnt=0
    tmp=tempfile.NamedTemporaryFile(prefix=out_file.stem,suffix=".part",dir=out_file.parent,delete=False,mode="w",encoding="utf-8",newline="")
    with tmp:
        writer=csv.writer(tmp);writer.writerow(FIELDS)
        for root in paths:
            for p in sorted(root.rglob("*.zip")):
                for row in assess_file(p):
                    writer.writerow(row)
                    frame_key=tuple(row[:5])
                    bucket=acc[(row[0],row[3],row[4],row[5],row[8],row[-2])][frame_key]
                    bucket.append((row[9],row[10],row[11],row[16],row[17]))
                cnt+=1
        tmp.flush();os.fsync(tmp.fileno())
    os.replace(tmp.name,out_file)
    summaries=[]
    for k,cases in sorted(acc.items()):
        # Stochastic repeats and starts are subsamples, not extra images.
        per_img=np.stack([np.asarray(x).mean(0) for x in cases.values()])
        med=np.median(per_img,axis=0)
        summaries.append({"dataset":k[0],"model":k[1],"device":k[2],"policy":k[3],"nominal_clicks":k[4],
             "capture_mode":k[5],"images_measured":len(cases),
             "trajectories_measured":sum(len(a) for a in cases.values()),
             "median_image_actual_clicks":float(med[0]),"median_image_mean_iou":float(med[1]),
             "median_image_mean_simulator_s":float(med[2]),"median_image_mean_allocated_predictor_s":float(med[3]),
             "median_image_mean_allocated_forward_calls":float(med[4])})
    atomic_json(summary_file,{"frame_archives":cnt,
       "aggregation":"Within photo: average starts/repeats. Across photos: unweighted descriptive median. Not an independence claim, and not a substitute for fixed target weights or synchronized isolated latency.",
       "scope":"Coverage may be partial; use the separate full-panel coverage gate before reporting comparisons.",
       "summaries":summaries})
    return cnt
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--roots",type=Path,nargs="+",required=True)
    p.add_argument("--csv",type=Path,required=True);p.add_argument("--summary",type=Path,required=True)
    a=p.parse_args();print(run(a.roots,a.csv,a.summary),"frame archives")
if __name__=="__main__":main()
