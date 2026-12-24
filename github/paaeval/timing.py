"""Actual synchronized device measurements; cached and uncached per-trajectory runs."""
from __future__ import annotations
import argparse,json,os,platform,subprocess,zipfile
from pathlib import Path
import torch
import numpy as np
import PIL, scipy
from .common import ROOT,INPUT,ARCHIVES,ROUNDS,seed,pick_corrective,calc_iou,read_images,correction_seed,atomic_json,sha
from .models import MODEL_INFO,SAM,ISegm
def profile_image(model,img,gt,valid,row,policy,repeats):
    output=[]
    # One unreported warm-up per actual device/model (first frame).
    if not getattr(model,"profile_warmed",False):
        for jj in range(2):
            measure(model,img,gt,valid,row,0,policy,11+jj,"cold","warmup")
        model.profile_warmed=True
    pts=row["points"]
    for j in range(len(pts)):
        for r in range(repeats):
            # Counterbalance cold vs warm order with a stable scheme.
            order=("warm","cold") if (j+r)%2 else ("cold","warm")
            for condition in order:
                output.append(measure(model,img,gt,valid,row,j,policy,r,condition,"profile"))
    return output

def measure(model,img,gt,valid,row,j,policy,r,condition,scope):
    is_sam=isinstance(model,SAM)
    if condition=="warm":
        model.load(img) if is_sam else model.load(img,row["dataset"])
    model.reset_memory()
    t0=model.clock()
    pp=model.load(img) if (condition=="cold" and is_sam) else (
      model.load(img,row["dataset"]) if condition=="cold" else
      {"image_preprocessing_s":0.,"image_encoder_s":0. if is_sam else None,"separated_image_encoder":is_sam})
    h=[(*row["points"][j],1)]
    cumulative=dict(preprocessing_s=pp["image_preprocessing_s"],image_encoder_s=pp["image_encoder_s"],
                    prompt_decoder_s=0. if is_sam else None,joint_predictor_s=None if is_sam else 0.,
                    prompt_preparation_s=0.,postprocessing_s=0.,correction_s=0.,internal_calls=0)
    m=None;v=None;ticks=[]
    reason=None
    for k in range(1,11):
        if k>1 and not reason:
            s=correction_seed(row,j,policy,r,k)
            ts=model.clock()
            co,reason=pick_corrective(gt,m,valid,h,policy,s)
            cumulative["correction_s"]+=model.clock()-ts
            if not reason:h.append(co)
        if not reason:
            if is_sam:
                [(m,v,score)],dt=model.step_batch([h],None if v is None else [v])
                cumulative["prompt_decoder_s"]+=dt["prompt_decoder_s"]
            else:
                m,score,_,dt=model.step(h,reset=(k==1))
                cumulative["joint_predictor_s"]+=dt["joint_predictor_s"]
            cumulative["prompt_preparation_s"]+=dt["prompt_prep_s"]
            cumulative["postprocessing_s"]+=dt["mask_postprocessing_s"]
            cumulative["internal_calls"]+=dt["calls"]
        iou=calc_iou(m,gt,valid)
        if k in ROUNDS:
            ticks.append({"k":k,"wall_s":model.clock()-t0,"iou":iou,"actual_clicks":len(h),
                          "peak_gpu_memory_bytes":model.memory(),**cumulative})
    return {"scope":scope,"condition":condition,"rep":r,"policy":policy,"start":j,"steps":ticks}

def run():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],required=True);p.add_argument("--model",choices=list(MODEL_INFO),required=True)
    p.add_argument("--manifest",type=Path,default=ROOT/"data_manifests"/"timing_panel.json")
    p.add_argument("--output",type=Path,required=True);p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--threads",type=int,default=3);p.add_argument("--policy",choices=["P1","P2","P3"],default="P1")
    p.add_argument("--subset",type=int,default=None)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("No CUDA runtime. Refusing substitution.")
    m=SAM(a.model,a.device,1) if a.model.startswith("sam2-") else ISegm(a.model,a.device,1)
    rows=json.loads(a.manifest.read_text())["records"][:a.subset]
    nvidia=query=None
    if a.device=="cuda":
        query=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"],capture_output=True,text=True,check=True).stdout.strip()
        nvidia={"device":torch.cuda.get_device_name(),"compute_capability":torch.cuda.get_device_capability(),
                "runtime_cuda_version":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),"driver_query":query}
    meta={"model":a.model,"predictor":m.info,"manifest_sha256":sha(a.manifest),
          "python":platform.python_version(),"os":platform.platform(),"machine":platform.machine(),
          "torch":torch.__version__,"scipy":scipy.__version__,"pillow":PIL.__version__,
          "device":a.device,"gpu":nvidia,"threads":a.threads,"dtype":"float32",
          "policy":a.policy,"reps":a.repeats,
          "cold":"Model loaded, no embedding cached; includes image preprocess and encoder. Operating system disk cache not forcibly evicted.",
          "warm":"Image and SAM embedding prepared before timing. Other model families are joint, no standalone image-only encoder.",
          "warmup":"Two preliminary unreported serial full trajectories; cold/warm order counterbalanced at each start.",
          "wall":"Synchronized monotonic timings; Python policy and postprocessing included, filesystem load and artifact saves outside timing."}
    if a.output.exists():
        cached=json.loads(a.output.read_text())
        if cached["meta"]!=meta:raise ValueError("Cannot mix different device/version/config in one profile")
    else:cached={"meta":meta,"rows":[]}
    old={(r["dataset"],r["id"]) for r in cached["rows"]}
    with torch.inference_mode():
        for d in ARCHIVES:
            ds=[r for r in rows if r["dataset"]==d]
            if not ds:continue
            with zipfile.ZipFile(INPUT/ARCHIVES[d]) as z:
                for r in ds:
                    if (d,r["id"]) in old:continue
                    img,gt,v=read_images(z,r)
                    measured=profile_image(m,img,gt,v,r,a.policy,a.repeats)
                    assert len(measured)==len(r["points"])*a.repeats*2
                    cached["rows"].append({"dataset":d,"id":r["id"],"stratum":r["stratum"],
                                           "starts":r["points"],"records":measured})
                    atomic_json(a.output,cached)
                    print("MEASURED",d,r["id"],len(cached["rows"]),len(rows),flush=True)
if __name__=="__main__":run()

