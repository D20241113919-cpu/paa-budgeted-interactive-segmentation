"""One real starting click; online error-conditioned corrections; durable per-image artifacts."""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, socket, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
from .common import ARCHIVES,INPUT,ROOT,ROUNDS,RULES,atomic_json,calc_iou,correction_seed,pick_corrective,read_images,seed,sha
from .models import MODEL_INFO,SAM,ISegm
class FrameOutput:
    def __init__(self,frame,metadata):
        self.data={"meta":metadata,"frame":frame,"decodes":[],"trajectories":[]}
        self.masks=[]
        self.mask_ix={}
    def mask_ref(self,m):
        b=np.packbits(m.reshape(-1)).tobytes()
        h=hashlib.sha256(b).hexdigest()
        if h not in self.mask_ix:
            self.mask_ix[h]=len(self.masks)
            self.masks.append(b)
        return self.mask_ix[h],h
    def decode(self,d):
        self.data["decodes"].append(d);return len(self.data["decodes"])-1
    def save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".part")
        self.data["mask_count"]=len(self.masks)
        self.data["mask_byte_stride"]=len(self.masks[0])
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            z.writestr("metrics.json",json.dumps(self.data,allow_nan=False,separators=(",",":")))
            z.writestr("mask_packbits.bin",b"".join(self.masks))
        with open(tmp,"rb") as f:os.fsync(f.fileno())
        os.replace(tmp,path)
def note(r,k,h,iou,m,src,score,queue,reason=None,sim=0.,s=None):
    i,dst=queue.mask_ref(m)
    r["steps"].append(dict(k=k,actual_clicks=len(h),new_click=list(h[-1]) if not reason else None,closed=reason,
                           iou=iou,mask_idx=i,mask_sha256=dst,confidence=score,decode_idx=src,
                           policy_s=sim,prng_step_seed=s))
def start(h,p,j,k):
    return {"policy":p,"seed":j,"start_index":k,"first_click":list(h[0]),"steps":[]}
def do_sam(model,image,gt,valid,frame,q,configs,max_k):
    q.data["timing"]=model.load(image)
    # Shared step zero and shared encoder across all seeds/policies.
    starts=[[tuple((*pt,1))] for pt in frame["points"]]
    rows=[]
    for i in range(0,len(starts),model.batch_size):
        batch=starts[i:i+model.batch_size]
        results,stats=model.step_batch(batch,None)
        d=q.decode(stats)
        for j,(h,(m,v,score)) in enumerate(zip(batch,results)):
            for p,s in configs:
                r=start(h,p,s,i+j)
                note(r,1,h,calc_iou(m,gt,valid),m,d,score,q)
                rows.append([r,h[:],m,v,score,None])
    for k in range(2,max_k+1):
        active=[]
        for obj in rows:
            r,h,m,v,score,reason=obj
            ss=correction_seed(frame,r["start_index"],r["policy"],r["seed"],k)
            t=time.perf_counter()
            if reason:
                reason_=reason
            else:
                new,reason_=pick_corrective(gt,m,valid,h,r["policy"],ss)
            z=time.perf_counter()-t
            if reason_:
                obj[-1]=reason_
                note(r,k,h,calc_iou(m,gt,valid),m,None,score,q,reason_,z,ss)
                continue
            h.append(new)
            active.append((obj,z,ss))
        for i in range(0,len(active),model.batch_size):
            batch=active[i:i+model.batch_size]
            values,s=model.step_batch([o[1] for o,_,_ in batch],[o[3] for o,_,_ in batch])
            d=q.decode(s)
            for (o,z,ss),(m,v,score) in zip(batch,values):
                r,h=o[:2]
                o[2:5]=m,v,score
                note(r,k,h,calc_iou(m,gt,valid),m,d,score,q,None,z,ss)
    q.data["trajectories"]=[o[0] for o in rows]
def do_isegm(model,image,gt,valid,frame,q,configs,max_k):
    q.data["timing"]=model.load(image,frame["dataset"])
    for j,pt in enumerate(frame["points"]):
        base=(*pt,1)
        mask0,score0,state,t0=model.step([base],reset=True,save_first=True)
        i=q.decode(t0)
        iou0=calc_iou(mask0,gt,valid)
        for policy,s in configs:
            model._restore(state)
            h=[base];m=mask0;score=score0;reason=None
            r=start(h,policy,s,j)
            note(r,1,h,iou0,m,i,score,q)
            for k in range(2,max_k+1):
                ss=correction_seed(frame,j,policy,s,k)
                t=time.perf_counter()
                if not reason:new,reason=pick_corrective(gt,m,valid,h,policy,ss)
                z=time.perf_counter()-t
                idx=None
                if not reason:
                    h.append(new)
                    m,score,_,elapsed=model.step(h)
                    idx=q.decode(elapsed)
                note(r,k,h,calc_iou(m,gt,valid),m,idx,score,q,reason,z,ss)
            q.data["trajectories"].append(r)
def validate_frame(data):
    shape=data["frame"]["shape"]
    seen=set()
    assert data["mask_byte_stride"]==math.ceil(math.prod(shape)/8)
    for r in data["trajectories"]:
        key=(r["start_index"],r["policy"],r["seed"])
        assert key not in seen
        seen.add(key)
        assert r["first_click"]==[*data["frame"]["points"][r["start_index"]],1]
        assert len(r["steps"])==data["meta"]["max_clicks"]
        history=set()
        closure=None
        previous=None
        for k,d in enumerate(r["steps"],1):
            assert d["k"]==k and 0<=d["iou"]<=1 and 0<=d["mask_idx"]<data["mask_count"]
            if d["closed"]:
                closure=d["closed"]
                assert previous is not None and d["iou"]==previous["iou"] and d["mask_sha256"]==previous["mask_sha256"]
                assert d["new_click"] is None and d["decode_idx"] is None
            else:
                assert not closure and d["decode_idx"] is not None
                x,y,s=d["new_click"]
                assert s in (0,1) and 0<=x<shape[1] and 0<=y<shape[0] and (x,y) not in history
                history.add((x,y))
            assert d["actual_clicks"]==len(history)
            previous=d
    assert len(seen)==len(data["frame"]["points"])*len(data["meta"]["policies"])
def frame_order(frames):
    # Dataset round-robin, first frames fixed in legacy manifest order.
    ds=list(ARCHIVES)
    for k in range(max(len([r for r in frames if r["dataset"]==d]) for d in ds)):
        for d in ds:
            g=[r for r in frames if r["dataset"]==d]
            if k<len(g): yield g[k]
def run():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=MODEL_INFO,required=True)
    p.add_argument("--device",choices=("cpu","cuda","mps"),default="cpu")
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--manifest",type=Path,default=ROOT/"data_manifests/frozen_panel.json")
    p.add_argument("--dataset",choices=ARCHIVES,action="append")
    p.add_argument("--max-clicks",type=int,default=10)
    p.add_argument("--limit-per-dataset",type=int)
    p.add_argument("--limit-starts",type=int)
    p.add_argument("--shard",default="0/1",help="zero-based index/count")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--check-old",action="store_true")
    p.add_argument("--skip", action="append", default=[],help="skip a dataset/id if already validated in another identical shard")
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    # Do not silently use another device.
    torch.manual_seed(20261217)
    cv_seed=20261217
    keys=[p for p in (ROOT/"paaeval").glob("*.py") if p.stem in ("common","models","trajectory")]
    manifest=json.loads(a.manifest.read_text())
    specs=list(RULES)
    dataset=a.dataset or list(ARCHIVES)
    chosen=[];cnt={}
    for f in frame_order(manifest["records"]):
        d=f["dataset"]
        if d not in dataset:continue
        cnt[d]=cnt.get(d,0)+1
        if a.limit_per_dataset is not None and cnt[d]>a.limit_per_dataset:continue
        r=dict(f); r["points"]=r["points"][:a.limit_starts];chosen.append(r)
    i,k=map(int,a.shard.split("/"));assert 0<=i<k
    chosen=[r for j,r in enumerate(chosen) if (j%k==i) and (r["dataset"]+"/"+r["id"] not in a.skip)]
    core={"schema":"paa-v1-raw","model":a.model,"manifest_sha256":sha(a.manifest),"policies":[list(z) for z in specs],
          "max_clicks":a.max_clicks,"batch_size":a.batch_size,"device":a.device,"torch":torch.__version__,
          "python":platform.python_version(),"machine":platform.machine(),"threads":a.threads,
          "toolchain":{p.name:sha(p) for p in keys},"CUDA":torch.version.cuda,
          "GPU":torch.cuda.get_device_name(0) if a.device=="cuda" else None}
    run_name=f"{a.model}-{a.device}"
    run_dir=a.output/run_name
    info=run_dir/"run_metadata.json"
    if info.exists():
        saved=json.loads(info.read_text())
        assert saved["core"]==core, f"Refusing mixed run metadata: {info}"
    else:
        batch=max(1,a.batch_size) if a.model.startswith("sam2-") else 1
        m=SAM(a.model,a.device,batch) if a.model.startswith("sam2-") else ISegm(a.model,a.device,batch)
        atomic_json(info,{"core":core,"predictor":m.info,"initial_run_host":socket.gethostname(),
                          "allocation_note":"Batched exploratory throughput is not used in cold/warm wall-time comparison."})
    if "m" not in locals():
        m=SAM(a.model,a.device,a.batch_size) if a.model.startswith("sam2-") else ISegm(a.model,a.device,1)
    comparisons={}
    if a.check_old:
        from .common import BASE
        n={"sam2-tiny":"tiny","sam2-small":"small","simpleclick":"simpleclick"}.get(a.model)
        if n:
            for ds,f in [("original_coco",f"coco_{n}.json"),("reserved_coco",f"transfer_{n}.json")]:
                comparisons[ds]={r["id"]:r["probes"] for r in json.loads((BASE/f).read_text())}
    with torch.inference_mode():
        zs={}
        try:
            for j,r in enumerate(chosen,1):
                d=r["dataset"]
                f=run_dir/d/(r["id"].replace("/","_")+".zip")
                if f.exists():
                    with zipfile.ZipFile(f) as arc:
                        found=json.loads(arc.read("metrics.json"))
                    if found["frame"]!=r or found["meta"]!=core:
                        raise ValueError(f"Existing output has different inputs: {f}")
                    validate_frame(found)
                    print("RESUME",j,len(chosen),d,r["id"],flush=True);continue
                if d not in zs:zs[d]=zipfile.ZipFile(INPUT/ARCHIVES[d])
                start_time=m.clock();m.reset_memory()
                img,gt,valid=read_images(zs[d],r)
                q=FrameOutput(r,core)
                if a.model.startswith("sam2-"):
                    do_sam(m,img,gt,valid,r,q,specs,a.max_clicks)
                else:
                    do_isegm(m,img,gt,valid,r,q,specs,a.max_clicks)
                q.data["timing"]["wall_inference_and_metrics_s"]=m.clock()-start_time
                q.data["timing"]["peak_gpu_memory_bytes"]=m.memory()
                if d in comparisons and r["id"] in comparisons[d]:
                    prior=comparisons[d][r["id"]]
                    diffs=[]
                    for tr in q.data["trajectories"]:
                        ref=prior[tr["start_index"]];steps=tr["steps"]
                        if tr["policy"]=="P1" or (tr["policy"]=="P2" and tr["seed"]==0):
                            diffs.append(abs(ref["first_iou"]-steps[0]["iou"]))
                            kref="center" if tr["policy"]=="P1" else "perturbed"
                            diffs.append(abs(ref[kref]["second_iou"]-steps[1]["iou"]))
                    q.data["replay_parity_max_abs_iou"]=max(diffs,default=None)
                    if max(diffs,default=0)>1e-6:
                        print("REPLAY_DIFFERENCE",d,r["id"],max(diffs),flush=True)
                q.save(f)
                validate_frame(q.data)
                wall=q.data["timing"]["wall_inference_and_metrics_s"]
                print("COMPLETE",j,len(chosen),d,r["id"],len(q.data["trajectories"]),
                      "times",round(wall,3),"archive",str(f),"bytes",f.stat().st_size,flush=True)
        finally:
            for o in zs.values():o.close()
if __name__=="__main__":run()

