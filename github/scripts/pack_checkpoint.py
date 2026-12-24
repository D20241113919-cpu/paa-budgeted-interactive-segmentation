"""Build separate code-candidate and owner-only snapshots with explicit allowlists."""
from __future__ import annotations
import argparse,gzip,hashlib,json,zipfile,platform
from datetime import datetime,timezone
from pathlib import Path
from paaeval.common import ROOT,atomic_json,sha

CODE=("README.md","requirements.txt","requirements-replay.txt","environment.yml","LICENSE","CITATION.cff",
      "data_manifests/ASSET_PROVENANCE.md","permitted_derived_data/README.md","configs/primary_protocol.json",
      "scripts/restore_public.sh","scripts/tetris_prefetch.py","scripts/rclicks_cpu_compat.py",
      "scripts/pack_checkpoint.py","scripts/reproduce.sh","scripts/plan_private_external_shard.py","scripts/run_focal_native_capture.py",
      "scripts/run_p4_native_capture.py","scripts/run_p4_full_native_policy.py","scripts/run_tetris_stream_native.py",
      "scripts/run_p4_with_isolated_joint_model.py","scripts/verify_p4_process_isolation.py","tests/test_p4_local_packet.py",
      "scripts/private_shard_transfer.py","scripts/restore_optional.sh","reports/PAIRED_ALLOCATION_FRONTIER.md",
      "tests/test_paired_inference.py","tests/test_native_codec.py",
      "notebooks/PAA_Public_Source_Colab_Starter.ipynb","scripts/benchmark_predictive_lossless.py",
      "scripts/checkpoint_ledger.py","scripts/watch_primary_readiness.py","scripts/followon_cpu_profiles.sh",
      "scripts/make_public_colab_starter.py","tests/test_sensitivity.py","tests/test_panel_diagnostics.py","tests/test_analysis_resume.py",
      "scripts/calibrate_zstd_native_bits.py","scripts/verify_start_checkpoint_actual_archive.py",
      "scripts/summarize_trace_commissioning.py","scripts/audit_trace_outcome_distinctions.py",
      "tests/test_core.py","tests/test_stream_archive.py","tests/test_registry_recipe.py",
      "data_manifests/frozen_panel.recipe.json","data_manifests/timing_panel.recipe.json")
PRIVATE_SEED=("data_manifests/frozen_panel.json","data_manifests/timing_panel.json",
              "data_manifests/provenance_audit.json","data_manifests/tetris_panel.json",
              "results/legacy_optimization_replay.json","results/current_verified/run_coverage.json",
              "results/current_verified/click_level_metrics.csv.gz",
              "logs/clean_replay.log","logs/original_reproduction.log",
              "logs/allocation_unit_v2.log")
FULL_INPUT_BLACKLIST=(".safetensors",".pth",".pt",".jpeg",".jpg",".bmp",".npz")
def pack(args):
    source=[ROOT/f for f in CODE] + sorted((ROOT/"paaeval").glob("*.py"))
    source=[p for p in source if p.is_file()]
    out=ROOT/"artifacts";out.mkdir(exist_ok=True)
    note="""
# Data release checkpoint

This code candidate has no photos, raw input masks, pretrained weights, private editor correspondence, or owner-only prediction archives. No actual click coordinates appear in the recipes: matching row ordinals in the pinned official CSV reconstruct the full/frozen and timing manifests on a separately authorized evaluator. Exact original manifest SHA-256 values are enforced. Third-party terms and final release authorization remain required.

The GitHub ZIP is a packaging checkpoint, not an external publication and not a claim that all formal experiments are complete.
""".strip()
    path=out/"PAA_GitHub_Code_Candidate_Working.zip"
    with zipfile.ZipFile(path.with_suffix(".part"),"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in source:
            assert p.suffix not in FULL_INPUT_BLACKLIST
            z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr("RELEASE_CHECKPOINT.md",note)
        z.writestr("CODE_SHA256.txt","".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in source))
        for d in ("figures","notebooks","results"):
            z.writestr(f"{d}/README.md","Final public artifacts for this directory are added after verification, rights review, and author approval.\n")
    path.with_suffix(".part").replace(path)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert not any(n.startswith("inputs/") or n.startswith("weights/") for n in z.namelist())
    print(path.name,len(source),path.stat().st_size,sha(path))
    if not args.private:return
    p2=out/"PAA_Owner_Only_Run_Checkpoint.zip"
    candidates=[ROOT/f for f in PRIVATE_SEED]
    for r in ("smoke_v2","smoke_optional","smoke_p4","formal"):
        root=ROOT/"results"/r
        if root.is_dir():
            candidates+=sorted(root.rglob("*.zip"))
            candidates+=sorted(root.rglob("run_metadata.json"))
    candidates+=[p for p in (ROOT/"logs").glob("*.log")
                if p.name.startswith(("formal_","smoke_","legacy_","tetris_prefetch_"))]
    candidates=[p for p in dict.fromkeys(candidates) if p.is_file()]
    manifest=[]
    if sum(p.stat().st_size for p in candidates)>1024*1024*350:
        raise ValueError("Use per-model archive shards after the 350 MiB snapshot limit.")
    with zipfile.ZipFile(p2.with_suffix(".part"),"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in candidates:
            ref=p.relative_to(ROOT).as_posix()
            assert not (ref.startswith("inputs/") or ref.startswith("weights/") or ref.startswith("original_submission/"))
            z.write(p,ref)
            manifest.append([ref,p.stat().st_size,sha(p)])
        z.writestr("OWNER_ONLY_README.txt","Private: contains benchmark-derived observations and model predictions. Not publicly licensed as a bundle. Incomplete live-run snapshot. Final manuscripts and external submission are not included.")
        z.writestr("SNAPSHOT.json",json.dumps({"captured_utc":datetime.now(timezone.utc).isoformat(),"files":manifest},indent=2))
    p2.with_suffix(".part").replace(p2)
    with zipfile.ZipFile(p2) as z:
        assert z.testzip() is None
    print(p2.name,len(candidates),p2.stat().st_size,sha(p2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--private",action="store_true");pack(p.parse_args())

