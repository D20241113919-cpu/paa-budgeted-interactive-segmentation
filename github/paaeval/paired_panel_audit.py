"""Dataset-specific frozen-cluster/overlap sensitivity, independent of results."""
from __future__ import annotations
import argparse,json
from collections import defaultdict
from pathlib import Path
from .common import ROOT,atomic_json,seed,sha
FAMILY={"original_coco":"coco","reserved_coco":"coco","davis":"davis","berkeley":"classic","grabcut":"classic","tetris":"tetris"}
def audit(manifest):
    q=json.loads(manifest.read_text()); rows=q["records"]
    by_domain=defaultdict(list);images=defaultdict(list)
    for r in rows:
        case=(r["dataset"],r["id"])
        by_domain[r["dataset"]].append(r);images[r["rgb_sha256"]].append(case)
    overlap_cases=[]
    for rgb,cases in sorted(images.items()):
        if len(cases)>1:overlap_cases.append({"cases":cases,"source_rgb_sha256":rgb})
    if any(len({FAMILY[c[0]] for c in z["cases"]})!=1 for z in overlap_cases):
        raise ValueError("Cross-family exact source match; remove from pilot only using an outcome-blind registry rule before proceeding.")
    one_ref=[]
    for target,parts in sorted(by_domain.items()):
        R=[]
        for r in parts:
            keep=min((z for z in images[r["rgb_sha256"]] if z[0]==target),key=lambda x:seed("duplicate-target-chooser",*x))
            if (target,r["id"])!=keep:R.append({"duplicate_record":r["id"],"kept_record_for_averaged_sensitivity":keep[1]})
        one_ref.append({"dataset":target,"pending_descriptive_sensitivity_only":R,
                         "note":"No records removed from primary inference, archived outcomes or deployment plans."})
    choices=[
        {"dataset":w["dataset"],"record":w["id"],"declared_inherited_offmask_start_indices":w["outside_gt_recorded_starts"]}
        for w in rows if w.get("outside_gt_recorded_starts")]
    return {"manifest_sha256":sha(manifest),"all_main_records_retained":len(rows),"pixel_equal_groups":overlap_cases,
            "per_dataset_dedup_sensitivity":one_ref,"fixed_offmask_starts":choices,
            "caution":"One true RGB with more than one target provides several valid object-specific test cases, not independent photographs. Any unique-photo sensitivity is a separately labeled estimand, never a screened primary dataset."}
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--manifest",type=Path,default=ROOT/"data_manifests/frozen_panel.json")
    a.add_argument("--output",type=Path,required=True);w=a.parse_args()
    o=audit(w.manifest);atomic_json(w.output,o)
    print("PANEL AUDIT",o["all_main_records_retained"],len(o["pixel_equal_groups"]),len(o["fixed_offmask_starts"]))
if __name__=="__main__":main()
