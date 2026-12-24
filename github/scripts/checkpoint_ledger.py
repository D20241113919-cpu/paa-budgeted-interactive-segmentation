"""Immutable references for live runs. Does not gather raw data into the snapshot."""
from __future__ import annotations
import argparse,hashlib,json,shutil,zipfile
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
from paaeval.common import ROOT,sha
GROUPS=(
 ("primary_formal","results/formal"),
 ("focal_full_native","results/formal_native_focal"),
 ("focal_native_smoke","results/optional_native_smoke/focalclick-cpu"),
 ("p4_core_native_smoke","results/optional_native_smoke_p4"),
 ("p4_full_native","results/formal_native_p4"),
 ("tetris_native_smoke","results/tetris_native_smoke"),
)
CONTROL=("data_manifests/frozen_panel.json","data_manifests/timing_panel.json",
         "data_manifests/provenance_audit.json","data_manifests/tetris_panel.json",
         "configs/primary_protocol.json","configs/simpleclick_cuda_claims.json",
         "reports/tetris_120_inputs_verified_PRIVATE.json","reports/native_focal_first_two_verified.json",
         "reports/PAA_T4_TIMING_SUMMARY.csv","reports/PAA_T4_PROFILE_AUDIT.md",
         "reports/predictive_lossless_3model_actual.json","reports/PAA_T4_TIMING_ENV_PROVENANCE_PRIVATE.json")
HARD={"policy":3700000000,"tetris_smoke":3300000000}
def live():
    stats=shutil.disk_usage(ROOT);time=datetime.now(timezone.utc).isoformat()
    ledger=[];problem=[];sealed=defaultdict(Counter);seen=set()
    for k,d in GROUPS:
        for p in sorted((ROOT/d).rglob("*.zip")):
            before=p.stat()
            try:
                with zipfile.ZipFile(p) as z:
                    bad=z.testzip()
                    if bad:raise ValueError(f"CRC failure: {bad}")
                    q=json.loads(z.read("metrics.json"))
                    row=q["frame"];meta=q["meta"];id=(k,meta["model"],meta["device"],row["dataset"],row["id"])
                    if id in seen:raise ValueError("Duplicate result in same scope")
                    if any(len(r["steps"])!=meta["max_clicks"] for r in q["trajectories"]):raise ValueError("missing intermediate state")
                h=sha(p)
                after=p.stat()
                if after.st_mtime_ns!=before.st_mtime_ns or after.st_size!=before.st_size:
                    raise ValueError("on-disk archive changed during verification")
                native="logits_record" in q
                ledger.append({"group":k,"model":meta["model"],"device":meta["device"],"dataset":row["dataset"],"frame_id":row["id"],
                    "archive_ref":p.relative_to(ROOT).as_posix(),"sha256":h,"bytes":after.st_size,"manifest_sha256":meta["manifest_sha256"],
                    "first_starts":len(row["points"]),"paths":len(q["trajectories"]),"mask_states":sum(len(r["steps"]) for r in q["trajectories"]),
                    "native_logits_present":native,"crc":"pass", "native_index":q.get("logits_record"),
                    "p4_secondary_native_present":"p4_policy_output_index" in q})
                s=sealed[(k,meta["model"],meta["device"])]
                s["committed_archives"]+=1;s["paths"]+=len(q["trajectories"]);s["native_archives"]+=int(native)
                seen.add(id)
            except (zipfile.BadZipFile,ValueError,KeyError,OSError) as e:
                problem.append({"group":k,"path":p.relative_to(ROOT).as_posix(),"issue":type(e).__name__,"label":"not counted; keep original"})
    partials=[]
    for f in sorted((ROOT/"tmp").glob("*.part")):
        if f.is_file():
            partials.append({"reference":f.relative_to(ROOT).as_posix(),"size_at_capture_bytes":f.stat().st_size,"count_as_completed":False})
    d=shutil.disk_usage(ROOT)
    return {"capture_start_utc":time,"capture_end_utc":datetime.now(timezone.utc).isoformat(),
            "scope":"Author-only operational ledger. All frames counted from committed CRC-checked files, no raw file is copied, no partial result is counted.",
            "control_fingerprints":{name:sha(ROOT/name) for name in CONTROL if (ROOT/name).is_file()},
            "disk_start_free_bytes":stats.free,"disk_end_free_bytes":d.free,"total_volume_bytes":d.total,"reserved_floors_bytes":HARD,
            "sealed_summary":[{"group":q[0],"model":q[1],"device":q[2],**s} for q,s in sorted(sealed.items())],
            "committed_checksums":ledger,"observed_partial_files_not_counted":partials,"issues":problem,
            "sequencing":"Continue already running CPU arms under space monitoring. P4 strict archive blocked by measured space; not dropped. TETRIS optional native smoke is separate from the independently verified 120 prepared cases. Historical gap recovery is queued later."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    j=live()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.output,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        idx=json.dumps(j,allow_nan=False,indent=2).encode()+b"\n"
        z.writestr("PAA_Live_Archive_Ledger_PRIVATE.json",idx)
        z.writestr("README.txt","This is metadata and cryptographic references, not a copy of raw model files. Continue monitoring the actual outputs. No research completion claim.\n")
        z.writestr("LEDGER_SHA256.txt",hashlib.sha256(idx).hexdigest()+"\n")
    with zipfile.ZipFile(a.output) as z:
        assert z.testzip() is None and json.loads(z.read("PAA_Live_Archive_Ledger_PRIVATE.json"))["committed_checksums"]==j["committed_checksums"]
    print("VERIFIED",a.output,a.output.stat().st_size,sha(a.output),len(j["committed_checksums"]),len(j["issues"]),j["disk_end_free_bytes"])
    print(json.dumps(j["sealed_summary"],sort_keys=True))
if __name__=="__main__":main()
