"""Bound working memory of lossless native archives for large benchmark inputs."""
from __future__ import annotations
import hashlib, json, math, os, shutil, tempfile, time, zipfile, zlib, sys
from pathlib import Path
import numpy as np
from . import common, native_capture, trajectory
from .native_archive_provenance import finalize
from .atomic_native_seal import seal_no_replace
from .common import calc_iou,correction_seed

CHUNK = 1<<20

class StreamingFrame(native_capture.CaptureFrame):
    """Disk-backed bitpack spool, never hold all full-resolution masks in RAM.

    The final ZIP uses exactly the original mask_packbits schema. Both incomplete
    spools remain available on failure. A completed temporary is closed after
    its exact contents have been incorporated into the sealed original copy.
    """
    def __init__(self,frame,metadata):
        super().__init__(frame,metadata)
        # Temporary is intentionally on the same volume as the native archive.
        self.mask_spool=tempfile.NamedTemporaryFile(dir=self.temp.parent,suffix=".mask-zlib.part",delete=False)
        self.mask_spool_path=Path(self.mask_spool.name)
        self.mask_compress=zlib.compressobj(level=3)
        self.count=0
        self._free()

    def _free(self,next_bytes=0):
        avail=shutil.disk_usage(self.temp.parent).free
        if avail < self.reserve+next_bytes:
            raise RuntimeError(f"Native archive paused to preserve disk reserve: {avail} free, {self.reserve} reserve, {next_bytes} proposed.")

    def append_tensor(self,i,j,stage,name,array,native):
        # The compressed blob should never exceed its uncompressed input by
        # more than a small zlib bound. Same protected reserve for every blob.
        self._free(array.nbytes+16384)
        return super().append_tensor(i,j,stage,name,array,native)

    def mask_ref(self,m):
        packed=np.packbits(m,axis=None); raw=memoryview(packed)
        h=hashlib.sha256(raw).hexdigest()
        if h not in self.mask_ix:
            self._free(len(packed)+16384)
            self.mask_spool.write(self.mask_compress.compress(raw))
            self.mask_ix[h]=self.count
            self.count+=1
        return self.mask_ix[h],h

    def save(self,path):
        record=self.data
        assert len(self.logit_catalog)==len(record["decodes"]) and not native_capture.STATE["pending"]
        if path.exists():raise FileExistsError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.parent.stat().st_dev!=self.temp.parent.stat().st_dev:
            raise RuntimeError("Spool and sealed frame must share a volume. Use verified private transfer after sealing.")
        self.mask_spool.write(self.mask_compress.flush())
        self.mask_spool.flush()
        os.fsync(self.mask_spool.fileno())
        self.mask_spool.close()
        record["mask_count"]=self.count
        record["mask_byte_stride"]=math.ceil(math.prod(record["frame"]["shape"])/8)
        record["mask_kind"]="Exact full-resolution binary masks; disk-backed bit packing."
        record["logits_record"]={"schema":native_capture.FORMAT,"index":"native_logits/index.json",
               "tensor_count":sum(len(x["tensors"]) for x in self.logit_catalog),
               "unique_tensors":len(self.seen),"lossless":True,
               "mask_input":"All SAM native proposals, scores and chosen index. Joint models: actual native head/crop/subcall outputs before resizing.",
               "timing_scope":"This serial streaming run preserves intermediate outputs. Use the synchronized wall-control benchmark for hardware claims.",
               "capture_policy":"Streaming lossless bitpack spool; exact matching reader."}
        record["archive_resource_provenance"]=finalize(self.capture_resource_start,record,path,
            {"native_capture.py":Path(native_capture.__file__),"stream_native.py":Path(__file__),
             "atomic_native_seal.py":Path(sys.modules[seal_no_replace.__module__].__file__)})
        catalog=json.dumps(self.logit_catalog,separators=(",",":")).encode()
        metrics=json.dumps(record,allow_nan=False,separators=(",",":")).encode()
        self._free(len(catalog)+len(metrics)+65536)
        self.rawlog.writestr("native_logits/index.json",catalog)
        self.rawlog.writestr("metrics.json",metrics,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
        d=zlib.decompressobj()
        bytes_written=0
        zi=zipfile.ZipInfo("mask_packbits.bin")
        zi.compress_type=zipfile.ZIP_DEFLATED
        # Stream the format-compatible member. The ZIP retains the original bitpacking.
        with self.mask_spool_path.open("rb") as source, self.rawlog.open(zi,"w",force_zip64=True) as sink:
            for block in iter(lambda:source.read(CHUNK),b""):
                while block:
                    p=d.decompress(block,CHUNK);block=d.unconsumed_tail
                    self._free(len(p)+16384)
                    sink.write(p)
                    bytes_written+=len(p)
            p=d.flush();self._free(len(p)+16384);sink.write(p);bytes_written+=len(p)
        if bytes_written!=record["mask_count"]*record["mask_byte_stride"] or not d.eof:
            raise ValueError("Mask spool was incomplete or has unexpected size")
        self.rawlog.close()
        seal_no_replace(self.temp,path)
        # Keep this losslessly compressed source spool on disk for now. A
        # verified-destination receipt is required before any retention action.

def sam_serial(model,img,gt,ok,frame,out,rules,max_k):
    """Only one active full-resolution prediction: first click and cache reuse."""
    assert model.batch_size==1,"Large-image streaming uses serial evaluation, not parity replay for batched baselines"
    out.data["timing"]=model.load(img)
    for j,pt in enumerate(frame["points"]):
        xy=tuple((*pt,1))
        (first,),t=model.step_batch([[xy]],None)
        init_decode=out.decode(t)
        for policy,rep in rules:
            mask,logits,score=first
            hist=[xy];closed=None
            tr=trajectory.start(hist,policy,rep,j)
            trajectory.note(tr,1,hist,calc_iou(mask,gt,ok),mask,init_decode,score,out)
            for k in range(2,max_k+1):
                ss=correction_seed(frame,j,policy,rep,k)
                ts=time.perf_counter()
                if not closed:new,closed=trajectory.pick_corrective(gt,mask,ok,hist,policy,ss)
                sim=time.perf_counter()-ts
                dec=None
                if not closed:
                    hist.append(new)
                    ((mask,logits,score),),timing=model.step_batch([hist],[logits])
                    dec=out.decode(timing)
                trajectory.note(tr,k,hist,calc_iou(mask,gt,ok),mask,dec,score,out,closed,sim,ss)
            out.data["trajectories"].append(tr)
