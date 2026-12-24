"""Metadata-only worker ownership checks; no outcome, file deletion or remote changes."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .common import ROOT,sha
def load_manifest(p):
    q=json.loads(Path(p).read_text())
    all_frames={(r["dataset"],r["id"]):r for r in q["records"]}
    if len(all_frames)!=len(q["records"]):raise ValueError("duplicate canonical frame")
    return all_frames
def validate(manifest,plan):
    if plan["manifest_sha256"]!=sha(manifest): raise ValueError("Wrong frozen registry hash")
    frames=load_manifest(manifest)
    owner={}
    for claim in plan["active_gpu_claims"]:
        k=(claim["dataset"],claim["id"])
        if k in owner or k not in frames:raise ValueError(f"Duplicate or unknown reserved frame: {k}")
        if frames[k]["rgb_sha256"]!=claim["rgb_sha256"]:raise ValueError(f"Registry content mismatch: {k}")
        owner[k]=claim["worker"]
    for key in plan["not_counted_calibration"]:
        if tuple(key[:2]) in owner:raise ValueError("Calibration is not another formal output accession")
        if tuple(key[:2]) not in frames:raise ValueError("Unknown calibration")
    return owner
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--registry",type=Path,default=ROOT/"data_manifests/frozen_panel.json")
    p.add_argument("--claims",type=Path,required=True); p.add_argument("--cpu-cli",action="store_true")
    s=p.parse_args();q=validate(s.registry,json.loads(s.claims.read_text()))
    for (ds,ix),m in q.items():print(ds+"/"+ix if s.cpu_cli else f"{m} {ds}/{ix}")
if __name__=="__main__":main()
