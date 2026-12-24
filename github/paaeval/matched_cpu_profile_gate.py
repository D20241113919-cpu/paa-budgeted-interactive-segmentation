"""Verify the four actual P1 CPU profiles before measured-cost replay.

This independently checks every planned measured cache/start/repeat slot. It
never replaces, edits or extrapolates an incomplete timing profile. Running
this step neither launches inference nor analyzes model selection.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from .common import ROOT, ROUNDS, EXPECTED_INPUT, sha

MANIFEST_SHA256 = "0545b4e3a2ade1f1c16491bf07da72066338fceb00e15627a8771d1606654393"
MODEL_WEIGHTS = {
    "sam2-tiny": ("model.safetensors_sha256", "weights/sam2-tiny/model.safetensors"),
    "sam2-small": ("model.safetensors_sha256", "weights/sam2-small/model.safetensors"),
    "simpleclick": ("weights_sha256", "weights/cocolvis_vit_base.pth"),
    "ritm": ("weights_sha256", "weights/coco_lvis_h18_itermask.pth"),
}
BASE_STAGES = ("wall_s", "preprocessing_s", "prompt_preparation_s",
               "postprocessing_s", "correction_s")
CACHE = ("cold","warm")

def nonnegative(v):
    return type(v) in (int,float) and math.isfinite(v) and v >= 0

def check_profile(q, registry, expected_model):
    h = q["meta"]
    if (h["model"],h["device"],h["policy"],h["reps"],h["threads"]) != (expected_model,"cpu","P1",2,3):
        raise ValueError("model, timing device, P1, repeat or thread control differs")
    if h["manifest_sha256"] != MANIFEST_SHA256 or h["gpu"] is not None:
        raise ValueError("wrong paired registered workload / unexpected GPU claim")
    label, where = MODEL_WEIGHTS[expected_model]
    if h["predictor"].get(label) != EXPECTED_INPUT[where]:
        raise ValueError("different pretrained checkpoint")
    if not all(isinstance(h.get(k),str) and h[k].strip()
               for k in ("python","torch","machine","os","scipy","pillow","dtype")):
        raise ValueError("missing execution-environment field")
    expected = {(r["dataset"],r["id"]):r for r in registry}
    if len(expected) != 30:
        raise ValueError("wrong registry coverage expectation")
    seen = set()
    kpaths, states = 0, 0
    model_has_encoder = expected_model.startswith("sam2-")
    used_physics = ("image_encoder_s","prompt_decoder_s") if model_has_encoder else ("joint_predictor_s",)
    not_applicable = ("joint_predictor_s",) if model_has_encoder else ("image_encoder_s","prompt_decoder_s")
    allowed = {(c,r,j) for c in CACHE for r in range(2) for j in range(2)}
    for fr in q["rows"]:
        key = fr["dataset"],fr["id"]
        if key in seen or key not in expected:
            raise ValueError("repeated or nonregistered timed case")
        seen.add(key)
        want = expected[key]
        if fr["stratum"] != want["stratum"] or fr["starts"] != want["points"] or len(fr["starts"]) != 2:
            raise ValueError("timing did not use the same two registered human starts")
        arms = {}
        for z in fr["records"]:
            c,r,j = slot = z["condition"],z["rep"],z["start"]
            if slot not in allowed or slot in arms or z["scope"]!="profile" or z["policy"]!="P1":
                raise ValueError("missing or duplicate actual measured P1 cache/start/repeat slot")
            if tuple(x["k"] for x in z["steps"]) != ROUNDS:
                raise ValueError("requires all five measured horizons on one path")
            prev = None
            for x in z["steps"]:
                if any(not nonnegative(x[k]) for k in BASE_STAGES+used_physics):
                    raise ValueError("negative, nonfinite, or inapplicable measured timing field")
                if any(x[k] is not None for k in not_applicable):
                    raise ValueError("fabricated stage for model that does not expose that timing stage")
                if (not nonnegative(x["iou"]) or x["iou"]>1 or type(x["actual_clicks"]) is not int
                    or not 1<=x["actual_clicks"]<=x["k"] or type(x["internal_calls"]) is not int
                    or not 1<=x["internal_calls"] or x["peak_gpu_memory_bytes"] is not None):
                    raise ValueError("invalid metric, physical-click or resource metadata")
                if prev is not None and any(x[k]+1e-12 < prev[k] for k in BASE_STAGES+used_physics+("actual_clicks","internal_calls")):
                    raise ValueError("cumulative stage/actual counts decreased along one trajectory")
                prev = x
                states += 1
            if z["steps"][0]["wall_s"] <= 0:
                raise ValueError("not an actual positive first-horizon measurement")
            arms[slot] = z["steps"]
            kpaths += 1
        if set(arms)!=allowed:raise ValueError("partially timed photos cannot count")
        for r in range(2):
            for j in range(2):
                if any(abs(a["iou"]-b["iou"])>1e-6 or a["actual_clicks"]!=b["actual_clicks"]
                       for a,b in zip(arms["cold",r,j], arms["warm",r,j],strict=True)):
                    raise ValueError("measured cache conditions disagree in IoU or actual click count")
    coverage = Counter(d for d,k in seen)
    return dict(eligible_completed_photo_rows=len(seen), required_photo_rows=len(expected),
                complete=set(expected)==seen, cache_start_repeat_paths=kpaths, measured_horizons=states,
                photo_count_by_domain=dict(sorted(coverage.items())),
                mode="Same two registered human starts, cold/warm and two physical repeats per complete case.",
                hardware_scope="CPU 3-thread workload. Actual concurrent load is not controlled / identical hardware causality not asserted.",
                observed_environment={k:h[k] for k in ("python","torch","machine","os","scipy","pillow","dtype")})

def build(manifest, profile_dir):
    if sha(manifest)!=MANIFEST_SHA256:
        raise ValueError("unverified matched workload manifest")
    registry=json.loads(manifest.read_text())["records"]
    by_model={}
    for m in MODEL_WEIGHTS:
        p=profile_dir/(m+"-cpu-matched.json")
        if p.is_symlink():
            raise ValueError("do not substitute even a relative symlink for a profile")
        if not p.is_file():
            by_model[m]={"complete":False, "required_photo_rows":len(registry), "state":"not present"}
            continue
        raw=p.read_bytes() # stable even when producer replaces the existing on-disk snapshot
        record=check_profile(json.loads(raw),registry,m)
        record["observed_file_sha256"]=hashlib.sha256(raw).hexdigest()
        by_model[m]=record
    complete=all(x["complete"] for x in by_model.values())
    admissible_order=[m for m in MODEL_WEIGHTS] if complete else []
    return dict(schema="paa-four-model-cpu-profile-gate-v1", timing_manifest_SHA256=MANIFEST_SHA256,
        state="four measured profiles structurally ready for matched CPU cost replay" if complete
              else "do not analyze the four-model CPU profile until every registered case has physically run",
        complete_profiles=complete, fixed_profile_order=admissible_order, by_model=by_model,
        gpu_raw_scope="No CPU profile can satisfy CUDA evidence. Existing T4 summaries, original T4 raw retrieval, and any new GPU profile require separate review.",
        equivalence_scope="Cache consistency uses recorded IoU and actual click counts only; this is not equality of binary masks or a hardware-only causal comparison.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=ROOT/"data_manifests/timing_panel.json")
    p.add_argument("--profile-dir",type=Path,default=ROOT/"results/measured")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--require-complete",action="store_true")
    x=p.parse_args()
    report=build(x.manifest,x.profile_dir)
    raw=json.dumps(report,indent=2,sort_keys=True,allow_nan=False).encode()+b"\n"
    with x.output.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if x.output.read_bytes()!=raw:raise OSError("timing gate readback mismatch")
    print(x.output,sha(x.output),{m:d.get("eligible_completed_photo_rows",0) for m,d in report["by_model"].items()})
    if x.require_complete and not report["complete_profiles"]:raise SystemExit(4)

if __name__=="__main__":
    main()
