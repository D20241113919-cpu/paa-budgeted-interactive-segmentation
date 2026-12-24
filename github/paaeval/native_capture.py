"""Lossless native-logit recording for new shards. Earlier results stay intact.

Every saved tensor names its source, shape, dtype, byte order, and native
SHA-256. No probability-to-logit reverse conversion, dtype downcast, or
new spatial downsampling occurs.
"""
from __future__ import annotations
import hashlib, json, os, resource, shutil, sys, tempfile, time, zipfile, zlib
from pathlib import Path
import numpy as np
import torch
from . import common, models, trajectory
from .native_archive_provenance import observe_process,finalize
STATE={"pending":[],"histories":None}
FORMAT="paa-native-logits-v1"

def tensor(sink,stage,t,name):
    if isinstance(t,torch.Tensor):
        t=t.detach().cpu().contiguous()
        dtype=str(t.dtype)
        # numpy has no portable bf16; preserve the exact uint16 bit layout.
        arr=t.view(torch.uint16).numpy() if t.dtype==torch.bfloat16 else t.numpy()
        sink.append((stage,name,arr,dtype))

class CaptureSAM(models.SAM):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.model.register_forward_hook(self._capture)
        self.info["logit_capture"]=("All native SAM proposal logits at mask-head resolution, quality scores, selected index. "
                                    "Selected proposal is the previous-mask input to the next click.")
    def _capture(self,mod,args,out):
        p=STATE["pending"]
        tensor(p,"SAM2 mask head",out.pred_masks,"native_low_resolution_all_proposals")
        tensor(p,"SAM2 mask head",out.iou_scores,"native_iou_scores_all_proposals")
        tensor(p,"SAM2 mask head",out.iou_scores.argmax(-1),"selected_proposal_index")
        if getattr(out,"object_score_logits",None) is not None:
            tensor(p,"SAM2 mask head",out.object_score_logits,"native_object_score_logits")
    def step_batch(self,h,previous):
        if STATE["pending"]:raise RuntimeError("A preceding decoder event was not committed")
        STATE["histories"]=[list(map(list,x)) for x in h]
        return super().step_batch(h,previous)

class CaptureISegm(models.ISegm):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.net.register_forward_hook(self._capture)
        self.info["logit_capture"]=("All actual joint-network instances logits, for each native crop/flip call and "
                                    "internal crop-recalculation subcall; no conversion from returned full-resolution probabilities.")
    def _capture(self,mod,args,out):
        p=STATE["pending"]
        if not isinstance(out,dict) or "instances" not in out:raise ValueError("No native logits")
        tensor(p,"joint network forward",out["instances"],"native_crop_logits")
        if "instances_aux" in out:
            tensor(p,"joint network forward",out["instances_aux"],"native_auxiliary_crop_logits")
    def step(self,history,**kw):
        if STATE["pending"]:raise RuntimeError("A preceding decoder event was not committed")
        STATE["histories"]=[list(map(list,history))]
        return super().step(history,**kw)

class CaptureFrame(trajectory.FrameOutput):
    def __init__(self,frame,metadata):
        super().__init__(frame,metadata)
        scratch=Path(os.environ.get("PAA_NATIVE_LOGITS_SCRATCH",str(common.ROOT/"tmp")))
        self.reserve=int(os.environ.get("PAA_NATIVE_MIN_FREE_BYTES","1600000000"))
        if shutil.disk_usage(scratch).free<self.reserve:
            raise RuntimeError("Free space is below the native-logit safety reserve; no partial frame started.")
        p=tempfile.NamedTemporaryFile(dir=scratch,suffix=".paa-native.part",delete=False)
        self.temp=Path(p.name);p.close()
        self.rawlog=zipfile.ZipFile(self.temp,"w",compression=zipfile.ZIP_STORED)
        self.logit_catalog=[];self.seen={}
        self.capture_resource_start=observe_process()
    def _free(self,next_bytes=0):
        available=shutil.disk_usage(self.temp.parent).free
        if available<self.reserve+next_bytes:
            raise RuntimeError(f"Native archive paused at protected reserve: {available} free, {self.reserve} reserve, {next_bytes} pending.")
    def append_tensor(self,i,l,stage,name,array,native):
        a=np.ascontiguousarray(array)
        dt=a.dtype;b=a.tobytes(order="C")
        digest=hashlib.sha256(b).hexdigest()
        if digest not in self.seen:
            bb=a.view(np.uint8).reshape(-1,dt.itemsize).T.copy().tobytes()
            c=zlib.compress(bb,level=4)
            key=f"native_logits/blobs/{digest}.zlib"
            self._free(len(c)+16384)
            self.rawlog.writestr(key,c)
            self.seen[digest]=(key,len(c))
        key,n=self.seen[digest]
        return {"entry":key,"shape":list(a.shape),"dtype":dt.str,"torch_dtype":native,"native_sha256":digest,
                "raw_bytes":len(b),"compressed_bytes_shared":n,"decode_idx":i,"tensor_ordinal":l,
                "stage":stage,"key":name,"encoder":"byte_shuffle_aos_to_soa_then_zlib"}
    def decode(self,item):
        i=super().decode(item)
        h=STATE["histories"];p=STATE["pending"]
        if not p or h is None:raise RuntimeError("Decoder event has no preserved native output")
        dt=time.perf_counter()
        pp=[self.append_tensor(i,j,*data) for j,data in enumerate(p)]
        self.logit_catalog.append({"decode_idx":i,"click_histories_xy_sign":h,"tensors":pp,
                                   "lossless_capture_write_s":time.perf_counter()-dt})
        STATE["pending"].clear();STATE["histories"]=None
        return i
    def save(self,path):
        assert len(self.logit_catalog)==len(self.data["decodes"]) and not STATE["pending"]
        path.parent.mkdir(parents=True,exist_ok=True)
        self.data["mask_count"]=len(self.masks)
        self.data["mask_byte_stride"]=len(self.masks[0])
        self.data["mask_kind"]="Binary actual prediction at the evaluated image dimensions."
        self.data["logits_record"]={"schema":FORMAT,"index":"native_logits/index.json",
                       "tensor_count":sum(len(x["tensors"]) for x in self.logit_catalog),
                       "unique_tensors":len(self.seen),"lossless":True,
                       "mask_input":"SAM actual selected native proposal is indexed; full candidate stack retained. Joint model logits precede crop-resize/sigmoid/flip averaging.",
                       "timing_scope":"Capture runs include logits host transfer. Use a separate profiler for benchmark timing.",
                       "cpu_max_rss_platform_units":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        self.data["archive_resource_provenance"]=finalize(self.capture_resource_start,self.data,path,
            {"native_capture.py":Path(__file__)})
        catalog=json.dumps(self.logit_catalog,separators=(",",":")).encode()
        metrics=json.dumps(self.data,allow_nan=False,separators=(",",":")).encode()
        self._free(len(catalog)+len(metrics)+sum(map(len,self.masks))+65536)
        self.rawlog.writestr("native_logits/index.json",catalog)
        self.rawlog.writestr("metrics.json",metrics,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
        self.rawlog.writestr("mask_packbits.bin",b"".join(self.masks),compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
        self.rawlog.close()
        if path.exists():raise FileExistsError(path)
        with self.temp.open("rb") as f:os.fsync(f.fileno())
        self.temp.replace(path)

def check(path):
    n=0;bits=0
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        idx=json.loads(z.read("native_logits/index.json"))
        q=json.loads(z.read("metrics.json"))
        assert len(idx)==len(q["decodes"]) and q["logits_record"]["lossless"]
        seen=set()
        for d in idx:
            for t in d["tensors"]:
                if t["entry"] in seen:continue
                chunk=zlib.decompress(z.read(t["entry"]));dt=np.dtype(t["dtype"])
                canonical=np.frombuffer(chunk,dtype=np.uint8).reshape(dt.itemsize,-1).T.copy().tobytes()
                assert len(canonical)==t["raw_bytes"]
                assert hashlib.sha256(canonical).hexdigest()==t["native_sha256"]
                n+=1;bits+=len(canonical);seen.add(t["entry"])
        return dict(tensors=n,native_tensor_bytes=bits,archive_bytes=Path(path).stat().st_size,trajectory_count=len(q["trajectories"]))
def run():
    trajectory.SAM=CaptureSAM
    trajectory.ISegm=CaptureISegm
    trajectory.FrameOutput=CaptureFrame
    for v in models.MODEL_INFO.values():
        v["capture_mode"]=FORMAT
        v["capture_source_sha256"]=common.sha(Path(__file__))
    trajectory.run()
if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--verify":
        print(json.dumps(check(Path(sys.argv[2]))))
    else:run()

