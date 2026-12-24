"""Catalog inference shards; compare, but never overwrite scientific records."""
import argparse,hashlib,json,zipfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from .common import sha,atomic_json

def read(f):
    with zipfile.ZipFile(f) as z:
        q=json.loads(z.read("metrics.json"))
    m=q["meta"]; x=q["frame"]
    key=(m["model"],x["dataset"],x["id"],x["rgb_sha256"],x["annotation_encoded_sha256"])
    data={}
    for t in q["trajectories"]:
        tag=(t["policy"],t["seed"],tuple(t["first_click"]))
        if tag in data:raise ValueError("Duplicate trajectory")
        data[tag]={v["k"]:v for v in t["steps"]}
    return key,dict(f=f,sha=sha(f),meta=m,data=data,has_native=bool(q.get("logits_record",{}).get("lossless")),frame=x)

def diff(one,two):
    a,b=one["data"],two["data"]
    shared=set(a)&set(b)
    q={"shared_trajectories":len(shared),"steps_compared":0,"mask_hash_mismatches":0,
       "coordinate_or_terminal_mismatches":0,"max_abs_iou_diff":0.,"mismatches":[]}
    for key in sorted(shared):
        for t in sorted(set(a[key])&set(b[key])):
            x=a[key][t];y=b[key][t]
            q["steps_compared"]+=1
            v=abs(x["iou"]-y["iou"]);q["max_abs_iou_diff"]=max(q["max_abs_iou_diff"],v)
            masks=x["mask_sha256"]!=y["mask_sha256"]
            clicks=x["new_click"]!=y["new_click"] or x["actual_clicks"]!=y["actual_clicks"] or x["closed"]!=y["closed"]
            q["mask_hash_mismatches"]+=int(masks);q["coordinate_or_terminal_mismatches"]+=int(clicks)
            if masks or clicks or v:
                q["mismatches"].append({"trajectory":key,"nominal_round":t,"abs_iou_delta":v,
                                        "binary_prediction_differs":masks,"actual_click_or_terminal_differs":clicks})
    different=bool(q["mismatches"])
    if not q["steps_compared"]:state="no_shared_steps"
    elif different:state="independent_versions_keep_both"
    elif set(a)!=set(b):state="identical_overlap_only"
    elif one["sha"]==two["sha"]:state="byte_identical"
    else:state="equal_checked_masks_iou_and_clicks_different_archive"
    q["status"]=state
    return q

def main():
    p=argparse.ArgumentParser();p.add_argument("roots",type=Path,nargs="+");p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    groups=defaultdict(list)
    for r in args.roots:
        for fn in sorted(r.rglob("*.zip")):
            try:k,t=read(fn)
            except (zipfile.BadZipFile,KeyError):
                raise ValueError(f"Invalid or non-experiment archive at {fn}")
            groups[k].append(t)
    statuses=defaultdict(int)
    result=[]
    for g,L in sorted(groups.items()):
        c=[]
        for a,b in combinations(L,2):
            q=diff(a,b)
            statuses[q["status"]]+=1
            c.append({"file_a":str(a["f"]),"file_b":str(b["f"]),"file_a_sha":a["sha"],"file_b_sha":b["sha"],
                      "device_a":a["meta"]["device"],"device_b":b["meta"]["device"],
                      "torch_a":a["meta"]["torch"],"torch_b":b["meta"]["torch"],**q})
        result.append({"case_key":g,"archives":[{"file":str(t["f"]),"sha":t["sha"],"has_native_logits":t["has_native"],
                                                "scientific_records":len(t["data"])} for t in L],"comparisons":c})
    atomic_json(args.output,{"case_groups":len(groups),"comparisons_by_status":dict(statuses),
       "scope":"Immutable archive index and overlap comparison. Never delete/replace or designate mixed-device records as exact replicas if differences exist.","records":result})
    print("COMPARED",len(groups),"case groups",dict(statuses))
if __name__=="__main__":main()

