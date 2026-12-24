"""Check timing-vs-core design dependence without reading any predictions."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from paaeval.common import ROOT, sha

EXPECTED_PRIMARY = "2e9304cbaa8e159f2a1005f04d984e0be3bd2566b26160e8ecfe5dd6500d3339"
EXPECTED_TIMING = "0545b4e3a2ade1f1c16491bf07da72066338fceb00e15627a8771d1606654393"
FAMILY = {"original_coco":"coco", "reserved_coco":"coco", "davis":"davis",
          "berkeley":"classic", "grabcut":"classic"}

def audit(primary, timing):
    a=primary["records"]
    b=timing["records"]
    a_index={(x["dataset"],x["id"]):x for x in a}
    b_index={(x["dataset"],x["id"]):x for x in b}
    if len(a)!=467 or len(a_index)!=len(a) or len(b)!=30 or len(b_index)!=len(b):
        raise ValueError("wrong input panel cardinality")
    if not b_index.keys() <= a_index.keys() or Counter(x["dataset"] for x in b)!=dict.fromkeys(FAMILY,6):
        raise ValueError("timing rows are not the fixed expected subset")
    for k,p in b_index.items():
        q=a_index[k]
        same=("rgb_sha256","annotation_encoded_sha256","image_encoded_sha256","stratum","shape")
        bpoints={tuple(x) for x in p["points"]}
        if any(p[k]!=q[k] for k in same) or len(bpoints)!=2 or not bpoints <= {tuple(x) for x in q["points"]}:
            raise ValueError(f"metadata / two timed starts do not match frozen core registry: {k[0]}")
    entry_hashes={x["rgb_sha256"] for x in b}
    groups={(x["dataset"],x["stratum"]) for x in a if x["rgb_sha256"] in entry_hashes}
    extra=[x for k,x in a_index.items() if x["rgb_sha256"] in entry_hashes and k not in b_index]
    raw={}
    for d in sorted(FAMILY):
        formal=[x for x in a if d==x["dataset"]]
        subsets=[x for x in formal if (d,x["stratum"]) not in groups]
        match=[x for x in formal if (x["dataset"],x["id"]) in b_index]
        src=[x for x in b if FAMILY[x["dataset"]]!=FAMILY[d]]
        q={x["rgb_sha256"] for x in formal}
        src_overlap=sum(x["rgb_sha256"] in q for x in src)
        if src_overlap:
            raise ValueError("cross-family timing-pilot leakage")
        raw[d]={"formal_rows":len(formal), "formal_strata":len({r["stratum"] for r in formal}),
            "timing_rows_subset_of_formal":len(match),
            "nontiming_record_aliases_exact_rgb":sum(x["dataset"]==d for x in extra),
            "timing_pilot_cross_family_source_rows_eligible":len(src),
            "timing_pilot_source_rows_with_any_exact_main_target_rgb":src_overlap,
            "descriptive_rows_if_touching_strata_excluded":len(subsets),
            "descriptive_strata_if_touching_strata_excluded":len({r["stratum"] for r in subsets})}
    return dict(scope="Metadata-only overlap and prospective sensitivity design. No inference or panel exclusion performed.",
       timing_rows_subset_of_main=len(b), timing_start_points_subset_of_main=sum(len(x["points"]) for x in b),
       distinct_timing_decoded_rgb=len(entry_hashes), additional_primary_aliases=len(extra),
       entire_touching_strata_cardinality=len(groups),
       remaining_primary_records_if_touching_strata_excluded=sum(x["descriptive_rows_if_touching_strata_excluded"] for x in raw.values()),
       existing_primary_lock_unchanged=True,
       label="Timing-panel evidence is a workload subpanel, not an independent replication of core accuracy. Primary outcome panels, locked pilot family exclusions and all existing results remain intact.",
       caution="Any added sensitivity would remove whole touching strata (including exact source-RGB aliases) without model-outcome exclusions. It changes the finite-panel estimand and is not a new hold-out benchmark or proof of unseen training inputs.",
       by_domain=raw)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary",type=Path,default=ROOT/"data_manifests/frozen_panel.json")
    p.add_argument("--timing",type=Path,default=ROOT/"data_manifests/timing_panel.json")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    observed=sha(a.primary),sha(a.timing)
    if observed!=(EXPECTED_PRIMARY,EXPECTED_TIMING):
        raise ValueError(f"unrecognized frozen manifest digests: {observed}")
    q=audit(json.loads(a.primary.read_text()),json.loads(a.timing.read_text()))
    q["manifest_sha256"]={"primary":observed[0], "timing":observed[1]}
    data=json.dumps(q,indent=2,sort_keys=True,allow_nan=False).encode()+b"\n"
    with a.output.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if a.output.read_bytes()!=data:raise OSError("audit readback mismatch")
    print(a.output,sha(a.output),q["timing_rows_subset_of_main"],q["additional_primary_aliases"],q["remaining_primary_records_if_touching_strata_excluded"])

if __name__=="__main__":
    main()
