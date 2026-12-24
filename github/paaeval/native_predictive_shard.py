"""Fresh predictive-native output; prior model runs and archives are not transcoded."""
from __future__ import annotations
import argparse, hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
from . import common,models,native_capture,stream_native,trajectory
from .native_codec import pack,checked,BASE

class PredictiveFrame(stream_native.StreamingFrame):
    def append_tensor(self,i,l,stage,name,array,native_dtype):
        a=np.ascontiguousarray(array)
        dt=a.dtype;b=a.tobytes(order="C");h=hashlib.sha256(b).hexdigest()
        if h not in self.seen:
            self._free(a.nbytes+16384)
            p=pack(a)
            dest=f"native_logits/blobs/{h}.zlib"
            self.rawlog.writestr(dest,p["compressed"])
            self.seen[h]=(dest,len(p["compressed"]),p["encoder"],list(a.shape),dt.str)
        dest,sz,fmt,shape,kind=self.seen[h]
        if fmt!=BASE and (shape!=list(a.shape) or kind!=a.dtype.str):
            # Same bytes under another interpretation still need an exact
            # compatible index. Store independently; no reshape by guessing.
            dest=f"native_logits/blobs/{h}-{i}-{l}.zlib"
            from zlib import compress
            raw=a.view(np.uint8).reshape(-1,dt.itemsize).T.copy().tobytes()
            self._free(len(raw)+16384)
            compressed=compress(raw,4);sz=len(compressed);fmt=BASE
            self.rawlog.writestr(dest,compressed)
        return {"entry":dest,"shape":list(a.shape),"dtype":dt.str,"torch_dtype":native_dtype,"native_sha256":h,
                "raw_bytes":len(b),"compressed_bytes_shared":sz,"decode_idx":i,"tensor_ordinal":l,
                "stage":stage,"key":name,"encoder":fmt}

def verify(path):
    total=0;unique={};bytes0=0;format_counts={}
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError("CRC failure")
        dims=json.loads(z.read("metrics.json"))["frame"]["shape"]
        sequences=json.loads(z.read("native_logits/index.json"))
        for event in sequences:
            for k in event["tensors"]:
                total+=1;rhs=(k["entry"],k["dtype"],tuple(k["shape"]))
                if rhs in unique:
                    assert unique[rhs]==k["native_sha256"];continue
                a=checked(z.read(k["entry"]),k)
                assert a.nbytes==k["raw_bytes"]
                unique[rhs]=k["native_sha256"];bytes0+=a.nbytes
                fmt=k.get("encoder",BASE);format_counts[fmt]=format_counts.get(fmt,0)+1
    return {"archive_checksum":common.sha(path),"manifest_mask_resolution":dims,
            "native_candidates_checked":total,"unique_indexed_views":len(unique),
            "exact_raw_unique_bytes":bytes0,"formats_checked":format_counts}

def main():
    if len(sys.argv)==3 and sys.argv[1]=="--verify":
        print(json.dumps(verify(Path(sys.argv[2]))))
        return
    for v in models.MODEL_INFO.values():
        v["storage_note"]="All native logits; optionally picks exact per-tensor byte/vertical predictor, no dtype or support change."
        v["capture_source_sha256"]=common.sha(__file__)
    trajectory.SAM=native_capture.CaptureSAM
    trajectory.ISegm=native_capture.CaptureISegm
    trajectory.FrameOutput=PredictiveFrame
    # Do not change the actual batching schedule or numerical model state on
    # a run to improve compression. Format only follows trajectory outputs.
    trajectory.run()
if __name__=="__main__":main()
