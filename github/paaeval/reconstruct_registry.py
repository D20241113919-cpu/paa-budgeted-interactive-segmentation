"""Rebuild frozen manifests from publisher records without bundling their clicks.

A recipe carries author-selected metadata and first-click ordinals in a
SHA-256-pinned official CSV. No individual coordinates or subject attributes
are written to the recipe. Only the reconstructed private manifest contains
coordinates.
"""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
from .common import ROOT,INPUT,EXPECTED_INPUT,atomic_json,sha

NAME={"original_coco":"COCO","reserved_coco":"COCO","davis":"DAVIS",
      "berkeley":"Berkeley","grabcut":"GrabCut"}

def _key(row):
    if row["dataset"] not in NAME:
        raise ValueError("This public-source recipe excludes supplemental sources that require separate rights review.")
    return NAME[row["dataset"]],row["id"]

def _clip(p,n):return min(n-1,max(0,round(p)))
def map_xy(raw,shape):
    x,y,ow,oh=map(int,raw)
    h,w=shape
    if min(ow,oh)<=0 or not (0<=x<ow and 0<=y<oh):return None
    return _clip((x+.5)*w/ow-.5,w),_clip((y+.5)*h/oh-.5,h)

def raw_click_groups(click_path,keys):
    q=defaultdict(list)
    with Path(click_path).open(encoding="utf-8",newline="") as f:
        for x in csv.DictReader(f):
            key=x["dataset"],x["image_stem"]
            if x["click_type"]=="first" and key in keys:
                q[key].append(tuple(int(x[k]) for k in ("x","y","w","h")))
    return q

def _read_verified(click_path,keys,digest):
    actual=sha(click_path)
    if actual!=digest:raise ValueError(f"Unexpected official first-click CSV revision: {actual}")
    return raw_click_groups(click_path,keys)

def encode(original,click_path,expected):
    original=Path(original);contents=json.loads(original.read_text())
    raw=_read_verified(click_path,{_key(r) for r in contents["records"]},expected)
    meta=[]
    for r in contents["records"]:
        group=raw[_key(r)];pos={}
        for j,o in enumerate(group):
            v=map_xy(o,r["shape"])
            if v is not None:pos.setdefault(v,j)
        out={}
        for n,v in r.items():
            if n=="points":
                missing=[z for z in v if tuple(z) not in pos]
                if missing:raise ValueError(f"Required recorded clicks are absent: {r['id']}")
                out["official_group_first_click_ordinals"]=[pos[tuple(z)] for z in v]
            else:out[n]=v
        meta.append(out)
    payload={k:meta if k=="records" else v for k,v in contents.items()}
    return {"schema":"paa-official-source-registry-recipe-v1","original_click_table_sha256":expected,
            "expected_reconstructed_sha256":sha(original),
            "notes":"Record keys are from public benchmark files; selection is reproducible without bundling actual recorded click coordinates.",
            "manifest_without_coords":payload}

def rebuild(recipe,click_path,out_path):
    q=json.loads(Path(recipe).read_text());out_path=Path(out_path)
    if q["schema"]!="paa-official-source-registry-recipe-v1":raise ValueError("Unknown manifest-reconstruction format")
    src=q["manifest_without_coords"]
    raw=_read_verified(click_path,{_key(r) for r in src["records"]},q["original_click_table_sha256"])
    rows=[]
    for r in src["records"]:
        o={}
        for n,v in r.items():
            if n=="official_group_first_click_ordinals":
                m=raw[_key(r)]
                if any(i<0 or i>=len(m) for i in v):raise ValueError("Bad first-click source ordinal")
                p=[map_xy(m[i],r["shape"]) for i in v]
                if any(x is None for x in p):raise ValueError("Unexpected invalid first click")
                o["points"]=[list(x) for x in p]
            else:o[n]=v
        rows.append(o)
    payload={k:rows if k=="records" else v for k,v in src.items()}
    import hashlib
    # Match common.atomic_json canonical formatting, including the newline and
    # insertion order. Verify before any write to a reconstruction destination.
    exact=(json.dumps(payload,allow_nan=False,separators=(",",":"))+"\n").encode()
    if hashlib.sha256(exact).hexdigest()!=q["expected_reconstructed_sha256"]:
        raise ValueError("Restored metadata and official clicks do not reproduce the frozen manifest")
    if out_path.exists():
        if sha(out_path)!=q["expected_reconstructed_sha256"]:raise FileExistsError(out_path)
        return len(rows)
    atomic_json(out_path,payload)
    return len(rows)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("mode",choices=["encode","rebuild"])
    a.add_argument("input",type=Path);a.add_argument("output",type=Path)
    a.add_argument("--clicks",type=Path,default=INPUT/"clicks.csv")
    obj=a.parse_args()
    if obj.mode=="encode":
        atomic_json(obj.output,encode(obj.input,obj.clicks,EXPECTED_INPUT["inputs/clicks.csv"]))
        print(obj.output,sha(obj.output))
    else:print("VERIFIED REGISTERED INPUTS",rebuild(obj.input,obj.clicks,obj.output),sha(obj.output))
if __name__=="__main__":main()
