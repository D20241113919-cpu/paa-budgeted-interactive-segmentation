"""Recompute real masks' IoU and corrective pixels from committed bundles."""
import argparse,hashlib,json,math,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import ROOT, INPUT, ARCHIVES, calc_iou, pick_corrective, read_images, correction_seed, seed, atomic_json, sha
def audit(paths,specimen_count):
    summary=[];rr={}
    try:
        for p in paths:
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None
                m=json.loads(z.read("metrics.json"))
                packed=z.read("mask_packbits.bin")
            row=m["frame"]; ds=row["dataset"]
            if ds not in rr:rr[ds]=zipfile.ZipFile(INPUT/ARCHIVES[ds])
            im,gt,v=read_images(rr[ds],row)
            assert row["shape"]==list(gt.shape)
            assert hashlib.sha256(f"{gt.shape[0]}x{gt.shape[1]}:".encode()+np.asarray(im).tobytes()).hexdigest()==row["rgb_sha256"]
            n=math.prod(gt.shape)
            length=m["mask_byte_stride"]
            assert length==math.ceil(n/8) and len(packed)==m["mask_count"]*length
            groups=defaultdict(list)
            for r in m["trajectories"]:groups[r["policy"]].append(r)
            trajectories=[]
            for pol,series in groups.items():
                planned=sorted(series,key=lambda r:seed("audit-trajectories-v1",pol,r["seed"],r["start_index"]))[:specimen_count]
                trajectories.extend(planned)
            steps=0; checked_corrections=0
            for r in trajectories:
                h=[]; previous=None; previous_reason=None
                for q in r["steps"]:
                    k=q["k"]
                    offset=q["mask_idx"]*length
                    b=packed[offset:offset+length]
                    assert hashlib.sha256(b).hexdigest()==q["mask_sha256"]
                    m0=np.unpackbits(np.frombuffer(b,dtype=np.uint8),count=n).reshape(gt.shape).astype(bool)
                    assert abs(q["iou"]-calc_iou(m0,gt,v))<=1e-12
                    if k>1:
                        expected_seed=correction_seed(row,r["start_index"],r["policy"],r["seed"],k)
                        assert q["prng_step_seed"]==expected_seed
                        if r["policy"] in ("P1","P2","P3") and previous_reason is None:
                            should,why=pick_corrective(gt,previous,v,h,r["policy"],expected_seed)
                            assert (q["new_click"] or None)==(list(should) if should is not None else None)
                            assert q["closed"]==why
                            checked_corrections+=1
                        if previous_reason is not None:
                            assert np.array_equal(previous,m0) and q["closed"]==previous_reason
                    if q["new_click"] is not None:h.append(q["new_click"])
                    assert len(h)==q["actual_clicks"]
                    previous=m0
                    previous_reason=q["closed"]
                    steps+=1
            summary.append({"dataset":ds,"id":row["id"],"model":m["meta"]["model"],
                            "full_archive_sha256":sha(p),"crc":"pass","recalculated_masks":steps,
                            "recomputed_corrections":checked_corrections,"protocol_replay":"pass"})
    finally:
        for z in rr.values():z.close()
    return summary
def main():
    p=argparse.ArgumentParser()
    p.add_argument("roots",nargs="+",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--per-rule",type=int,default=1)
    p.add_argument("--per-model-dataset",type=int,default=1)
    a=p.parse_args();part=defaultdict(list)
    for root in a.roots:
        for q in root.rglob("*.zip"):
            part[root,q.parent.parent.name,q.parent.name].append(q)
    paths=[]
    for v in part.values():paths.extend(sorted(v,key=lambda p:seed("audit-frame-v1",p.name))[:a.per_model_dataset])
    summary=audit(paths,a.per_rule)
    atomic_json(a.output,{"audited_archive_count":len(summary),"records":summary,"selection":"Stable hash before reading outcomes; all archive bytes CRC-verified and selected mask paths recomputed."})
    print("VERIFIED",len(summary),"archives",sum(q["recalculated_masks"] for q in summary),"evaluated masks",sum(q["recomputed_corrections"] for q in summary),"state-dependent corrections")
if __name__=="__main__":main()

