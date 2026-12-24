"""Benchmark using observed native outputs; never rewrites or casts archives."""
from __future__ import annotations
import argparse,collections,hashlib,json,zipfile,zlib
from pathlib import Path
import numpy as np
from paaeval.common import sha,atomic_json

def shuffled(a):
    return a.view(np.uint8).reshape(-1,a.dtype.itemsize).T.copy().tobytes()
def unshuffle(c,dtype,shape):
    x=np.frombuffer(zlib.decompress(c),dtype=np.uint8)
    return x.reshape(dtype.itemsize,-1).T.copy().view(dtype).reshape(shape)
def add_delta(a,axis):
    z=a.copy()
    dst=[slice(None)]*a.ndim;src=dst.copy(); dst[axis]=slice(1,None);src[axis]=slice(0,-1)
    np.subtract(a[tuple(dst)],a[tuple(src)],out=z[tuple(dst)])
    return z
def decode_delta(a,axis):
    return np.add.accumulate(a,axis=axis,dtype=a.dtype)
def shrink(path,level):
    totals=collections.Counter(); nt=0; nt_delta=0; outputs=collections.Counter()
    with zipfile.ZipFile(path) as z:
        events=json.loads(z.read("native_logits/index.json"))
        variants={}; last={}; chosen_depth={}; seen=set()
        for event in events:
            # No cross-frame references. History parent for selected trajectory
            # is observed, not guessed from IoU. Use batched facts only when batch=1.
            histories=event["click_histories_xy_sign"]
            history=tuple(tuple(w) for w in histories[0]) if len(histories)==1 else None
            for native in event["tensors"]:
                d=native["native_sha256"];dt=np.dtype(native["dtype"]);shape=native["shape"]
                blob=z.read(native["entry"]);a=unshuffle(blob,dt,shape)
                assert sha_bytes(a)==d
                sig=(native["stage"],native["key"],tuple(shape),dt.str)
                par=last.get((history[:-1],sig)) if history is not None else None
                if history is not None:last[(history,sig)]=d
                if d in seen:continue
                seen.add(d);nt+=1
                variants[d]=a.copy()
                base=zlib.compress(shuffled(a),level)
                options={"independent":len(base)}
                out_baseline_add=0
                if dt.itemsize in (1,2,4,8) and a.ndim>=2:
                    ret=np.dtype("<u"+str(dt.itemsize))
                    y=a.view(ret)
                    for name,axis in [("horizontal_predict",a.ndim-1),("vertical_predict",a.ndim-2)]:
                        if a.shape[axis]<=1:continue
                        delta=add_delta(y,axis);comp=zlib.compress(shuffled(delta),level)
                        exact=decode_delta(unshuffle(comp,ret,shape),axis).view(dt)
                        assert sha_bytes(exact)==d
                        options[name]=len(comp)
                    if par in variants and chosen_depth.get(par,0)<3:
                        q=variants[par].view(ret)
                        if q.shape==y.shape:
                            difference=np.bitwise_xor(y,q)
                            c=zlib.compress(shuffled(difference),level)
                            exact=np.bitwise_xor(unshuffle(c,ret,shape),q).view(dt)
                            assert sha_bytes(exact)==d
                            # Include actual metadata cost of referencing a parent digest.
                            options["parent_XOR_plus_ref"]=len(c)+72
                            nt_delta+=1
                best=min(options,key=lambda k:(options[k],k))
                chosen_depth[d]=1+chosen_depth.get(par,0) if best=="parent_XOR_plus_ref" else 0
                outputs[best]+=1; totals["archive_actual_unique_blobs"]+=len(blob)
                totals["byte_shuffle_zlib_single"]+=len(base);totals["verified_predictive_selected"]+=options[best]+4
                totals["original_raw_unique_bytes"]+=a.nbytes
    return {"file":str(path),"archive_SHA256":sha(path),"unique_tensors":nt,"paired_parent_tested":nt_delta,
            "exact_lossless_verified_per_candidate":True,"decisions":dict(outputs),"bytes":dict(totals),
            "savings_over_observed_blob_payload_pct":100*(1-totals["verified_predictive_selected"]/totals["archive_actual_unique_blobs"])}
def sha_bytes(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+");p.add_argument("--output",type=Path,required=True);p.add_argument("--level",type=int,default=4)
    a=p.parse_args();rows=[]
    for u in a.paths:
        q=shrink(u,a.level);print(q["unique_tensors"],round(q["savings_over_observed_blob_payload_pct"],3),u,flush=True);rows.append(q)
        atomic_json(a.output,{"scope":"Codec test only. Every observed native candidate is recoverable byte-for-byte; the original complete archived samples were not rewritten.",
                             "parent_XOR_chain_limit":3,"comparisons":rows})
if __name__=="__main__":main()
