"""Compare actual P4 probabilities and native logits across isolated stacks."""
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import torch
from paaeval.common import ROOT,INPUT,ARCHIVES,atomic_json,read_images,sha
from paaeval.p4_local_sidecar import LocalPolicy, _optional_ext_guard
def vec(raw):
    return hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
def run(mode):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    src=sorted((ROOT/"results/optional_native_smoke_p4/sam2-tiny-cpu/original_coco").glob("*.zip"))[0]
    with zipfile.ZipFile(src) as z:
        m=json.loads(z.read("metrics.json"));packed=z.read("mask_packbits.bin")
    row=m["frame"]
    with zipfile.ZipFile(INPUT/ARCHIVES[row["dataset"]]) as z:
        im,gt,valid=read_images(z,row)
    matched=next(q for q in m["trajectories"] if q["steps"][1]["new_click"] is not None)
    start=matched["steps"][0]; bit=m["mask_byte_stride"];i=start["mask_idx"];candidate=packed[i*bit:(i+1)*bit]
    assert hashlib.sha256(candidate).hexdigest()==start["mask_sha256"]
    pred=np.unpackbits(np.frombuffer(candidate,np.uint8),count=gt.size).reshape(gt.shape).astype(bool)
    next_click=matched["steps"][1]["new_click"]
    sign=next_click[2]
    gt0=np.asarray(im)
    err=(gt & ~pred & valid) if sign else (pred & ~gt & valid)
    actual={}
    def preserve(t):actual.update({"head":vec(t.detach().cpu().contiguous().numpy()),"head_shape":list(t.shape),"head_dtype":str(t.dtype)})
    with torch.inference_mode():
        if mode=="direct":
            _optional_ext_guard()
            from paaeval.clickability import make
            q=make("cpu",preserve)(gt0,gt,err)
        else:
            from mmcv.runner import BaseModule
            assert BaseModule is not None
            w=LocalPolicy("cpu",preserve)
            try:q=w(gt0,gt,err)
            finally:w.close()
    import mmcv
    return {"same_frozen_previous_mask_sha256":start["mask_sha256"],"sealed_smoke_source_archive_sha256":sha(src),
         "signed_error_hash":vec(np.packbits(err,axis=None)),"normalized_map_hash":vec(q),
         "checked_rgb_sha256":row["rgb_sha256"],"prediction_shape":list(q.shape),"parent_mmc_version":mmcv.__version__,**actual}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["direct","isolated"])
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    out=run(a.mode);atomic_json(a.output,out)
    print(a.mode,out,flush=True)
if __name__=="__main__":main()
