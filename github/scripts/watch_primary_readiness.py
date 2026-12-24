"""Local read-only run watcher, with explicit full-panel analysis guard."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from paaeval.common import ROOT,atomic_json,sha

FORMAL=ROOT/"results/formal"
MANIFEST=ROOT/"data_manifests/frozen_panel.json"
CURRENT=ROOT/"reports/PAA_Primary_Readiness_Live_PRIVATE.json"
EXPECTED=("sam2-tiny","sam2-small","ritm","simpleclick")
def check(rows):
    sizes={}
    for label in EXPECTED:
        root=FORMAL/(label+"-cpu")
        observed=set()
        for x in rows:
            y=root/x["dataset"]/(x["id"].replace("/","_")+".zip")
            if y.is_file() and not y.is_symlink() and y.stat().st_size>0:
                observed.add((x["dataset"],x["id"]))
        sizes[label]=len(observed)
    return {"exact_manifest_expected_images_per_model":len(rows),"sealed_by_filename_pending_analysis_audit":sizes,
        "all_primary_paths_present":all(n==len(rows) for n in sizes.values()),
        "free_bytes":shutil.disk_usage(ROOT).free}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    p.add_argument("--run-analysis-after-full",action="store_true")
    p.add_argument("--floor",type=int,default=3300000000)
    a=p.parse_args()
    raw=json.loads(MANIFEST.read_text())
    rows=raw["records"];assert len({(r["dataset"],r["id"]) for r in rows})==467
    pinned=sha(MANIFEST)
    with (ROOT/"tmp/readiness_watch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev=None
        while True:
            assert sha(MANIFEST)==pinned
            now=datetime.now(timezone.utc).isoformat()
            q=check(rows)
            q.update({"utc":now,"scope":"readiness/sealed-file count, not raw-archive completeness or scientific result",
                      "manifest_sha256":pinned,"native_completeness_unverified":True,"reserve_bytes":a.floor,
                      "state":"waiting"})
            out=ROOT/"results/final_analysis"
            if q["free_bytes"]<a.floor:
                q["state"]="space floor, no extra analysis launched; core workers untouched"
            elif out.exists():
                q["state"]="analysis directory already exists; do not duplicate or replace"
            elif q["all_primary_paths_present"]:
                q["state"]="full expected paths present; require genuine content/pair verification"
            atomic_json(CURRENT,q)
            stamp=(q["state"],tuple(q["sealed_by_filename_pending_analysis_audit"].items()))
            if prev!=stamp:print(now,stamp,q["free_bytes"],flush=True)
            prev=stamp
            if q["all_primary_paths_present"] and q["free_bytes"]>=a.floor and a.run_analysis_after_full and not out.exists():
                env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
                with (ROOT/"logs/auto_primary_full_analysis.log").open("x") as f:
                    result=subprocess.run([sys.executable,"-m","paaeval.analyze","--result-root",str(FORMAL),"--manifest",str(MANIFEST),
                                       "--output",str(out),"--draws","4000","--bootstrap","500","--flat"],
                                       cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
                q["analysis_exit_status"]=result.returncode
                q["state"]="primary analysis ran; inspect verified results and incomplete raw archival" if not result.returncode else "analysis failed coverage/invariant gate; manual inspection required"
                atomic_json(CURRENT,q)
                return
            if not a.watch or out.exists():return
            time.sleep(180)
if __name__=="__main__":main()
