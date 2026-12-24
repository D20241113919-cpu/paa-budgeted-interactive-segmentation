"""Pre-analysis completeness for separately labeled PAA extensions.

Read committed metadata only. Never infer a missing case or promote a smoke
record to formal evidence. A true verdict is an eligibility prerequisite, not
a scientific effect, complete tensor/CRC verification, or permission to publish.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

from .common import ROOT, RULES, SEEDS, correction_seed, sha

PRIMARY = ("sam2-tiny", "sam2-small", "simpleclick", "ritm")
PANELS = {
    "primary": ("frozen_panel.json", 467, "2e9304cbaa8e159f2a1005f04d984e0be3bd2566b26160e8ecfe5dd6500d3339"),
    "tetris": ("tetris_panel.json", 120, "7867da8b4911eefdb757eea1fa1f5aa77acd344b05d5928e80ad8b15b10400f8"),
}
ARMS = {
    "focal": ("primary", ("focalclick",), RULES),
    "p4": ("primary", PRIMARY, tuple(("P4", s) for s in SEEDS)),
    "tetris": ("tetris", PRIMARY, RULES),
}


def aligned_case(q, row, model, manifest_sha, rules, members):
    """Reject one missing fixed start/seed/horizon even on a right manifest."""
    meta, frame = q["meta"], q["frame"]
    if meta["model"] != model or meta["manifest_sha256"] != manifest_sha:
        raise ValueError("wrong model or pinned manifest (smokes often use a different manifest)")
    if frame != row or len(frame["points"]) != 5:
        raise ValueError("not the exact five-start frozen row (including shape and input hashes)")
    if meta["max_clicks"] != 10 or tuple(map(tuple, meta["policies"])) != rules:
        raise ValueError("wrong interaction length, policy or fixed correction seeds")
    if meta["device"] not in ("cpu", "cuda"):
        raise ValueError("unexpected evaluation device")
    stride = math.ceil(math.prod(row["shape"]) / 8)
    count = q["mask_count"]
    if type(count) is not int or count <= 0 or q["mask_byte_stride"] != stride or members.get("mask_packbits.bin") != stride * count:
        raise ValueError("missing or inconsistent packed predicted masks")
    native = q.get("logits_record") or {}
    if native.get("lossless") is not True or native.get("index") != "native_logits/index.json" or not members.get(native["index"]):
        raise ValueError("native predictor index absent (not a claim of checksum validation)")
    kinds = {p for p, _ in rules}
    if kinds == {"P4"} and (q.get("p4_policy_output_index") != "native_logits/p4_policy_index.json"
                            or not members.get("native_logits/p4_policy_index.json")):
        raise ValueError("P4 clickability model's native index absent")

    required = {(p, s, j) for p, s in rules for j in range(5)}
    seen, first = set(), {}
    n_p4, active, carried = 0, 0, 0
    height, width = row["shape"]
    for t in q["trajectories"]:
        p, s, i = (t["policy"], t["seed"], t["start_index"])
        if (p, s, i) not in required or (p, s, i) in seen:
            raise ValueError("unregistered or repeated trajectory")
        seen.add((p, s, i))
        wanted = [*row["points"][i], 1]
        if t["first_click"] != wanted or len(t["steps"]) != 10:
            raise ValueError("wrong fixed first click or fewer than ten saved steps")
        history, terminal, prev = set(), None, None
        for k, step in enumerate(t["steps"], 1):
            ref = step["mask_idx"]
            if (step["k"] != k or type(ref) is not int or not 0 <= ref < count
                or not math.isfinite(step["iou"]) or not 0 <= step["iou"] <= 1):
                raise ValueError("invalid horizon, packed mask reference, or IoU")
            if step["prng_step_seed"] != (None if k == 1 else correction_seed(row, i, p, s, k)):
                raise ValueError("different correction RNG identity")
            if step["closed"] is not None:
                if (prev is None or step["decode_idx"] is not None or step["new_click"] is not None
                    or step["mask_sha256"] != prev["mask_sha256"] or step["iou"] != prev["iou"]
                    or (terminal is not None and terminal != step["closed"])):
                    raise ValueError("terminal state altered or generated a new prediction")
                terminal = step["closed"]
                carried += 1
            else:
                idx, xy = step["decode_idx"], step["new_click"]
                if terminal is not None or type(idx) is not int or not 0 <= idx < len(q["decodes"]):
                    raise ValueError("active state did not reference a real predictor call")
                x, y, sign = xy
                if not (0 <= x < width and 0 <= y < height and sign in (0, 1)) or (x, y) in history:
                    raise ValueError("invalid/repeated click coordinates")
                history.add((x, y))
                active += 1
                if k == 1:
                    init = (step["mask_sha256"], step["iou"])
                    if xy != wanted or first.setdefault(i, init) != init:
                        raise ValueError("initial prediction not shared across policies/seeds")
                elif p == "P4":
                    n_p4 += 1
            if step["actual_clicks"] != len(history):
                raise ValueError("cumulative actual-click count is inconsistent")
            prev = step
    if seen != required or len(first) != 5:
        raise ValueError("a fixed trajectory/start is absent")
    if kinds == {"P4"} and (n_p4 != q.get("p4_policy_outputs")):
        raise ValueError("not every active P4 correction has a native call reference")
    return {"paths": len(seen), "active_prediction_states": active,
            "terminal_carried_states": carried, "p4_required_native_events": n_p4}


def index_snapshots(mode, roots, registry_dir):
    panel, expected_models, rules = ARMS[mode]
    registry_name, required_count, manifest_sha = PANELS[panel]
    manifest = registry_dir / registry_name
    if manifest.is_symlink() or sha(manifest) != manifest_sha:
        raise ValueError("unrecognized frozen extension registry")
    rows = json.loads(manifest.read_text())["records"]
    wanted = {(row["dataset"], row["id"]): row for row in rows}
    if len(wanted) != required_count or len(rows) != required_count:
        raise ValueError("wrong extension panel count")
    for root in roots:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("extension roots must be real existing directories")
    archives = [(root, p) for root in roots for p in sorted(root.rglob("*.zip"))]
    source_records, refused, seen = [], [], set()
    found = Counter()
    by_domain = Counter(row["dataset"] for row in rows)
    for root, p in archives:
        try:
            if p.is_symlink():
                raise ValueError("symlink in candidate result directory")
            stat = p.stat()
            with zipfile.ZipFile(p) as f:
                names = {i.filename: i.file_size for i in f.infolist()}
                if len(names) != len(f.infolist()) or not 0 < names.get("metrics.json", 0) < 8_000_000:
                    raise ValueError("unsafe or missing complete metrics member")
                metric_bytes = f.read("metrics.json") # verifies this member's CRC
                q = json.loads(metric_bytes)
            frame = q["frame"]
            case = frame["dataset"], frame["id"]
            m = q["meta"]["model"]
            key = m, *case
            if m not in expected_models or case not in wanted:
                raise ValueError("not an extension model / case on this pinned panel")
            evidence = aligned_case(q, wanted[case], m, manifest_sha, rules, names)
            after = p.stat()
            if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError("candidate changed while checking")
            if key in seen:
                raise ValueError("ambiguous duplicate scientific cell (select its authorized source explicitly)")
            seen.add(key)
            found[m, case[0]] += 1
            source_records.append({"model": m, "dataset": case[0], "frame_id": case[1],
                                   "metrics_sha256": hashlib.sha256(metric_bytes).hexdigest(),
                                   "file_bytes": stat.st_size, "device": q["meta"]["device"], **evidence})
        except (ValueError, TypeError, KeyError, OSError, IndexError, zipfile.BadZipFile) as e:
            # Keep refusal diagnostics private; never touch or move source files.
            refused.append({"candidate": p.relative_to(root).as_posix(), "reason": str(e)})
    counts = {m: {d: {"eligible_metadata_cases": found[m, d], "required_cases": n}
                  for d, n in sorted(by_domain.items())} for m in expected_models}
    complete = all(item["eligible_metadata_cases"] == item["required_cases"]
                   for by_model in counts.values() for item in by_model.values()) and not refused
    return {"schema": "paa-extension-metadata-readiness-v1", "extension": mode,
            "capture_utc": datetime.now(timezone.utc).isoformat(), "registry_sha256": manifest_sha,
            "scope": "Readiness of this extension's output metadata only. Match primary controls, full CRC and tensor digest verification, and approved custody before analysis. No outcomes computed.",
            "complete_metadata_only": complete, "registries_not_inference": len(rows),
            "cohort_note": "Independent extension only; excluded from core coverage. Focal and P4 comparisons additionally require verified matched primary files; TETRIS needs separately identified source-only pilot cases for prospective allocation.",
            "counts": counts, "refused": refused, "evidence": source_records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=ARMS, required=True)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--registry-dir", type=Path, default=ROOT / "data_manifests")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    result = index_snapshots(args.mode, args.roots, args.registry_dir)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    with args.output.open("xb") as out:
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())
    if args.output.read_bytes() != payload:
        raise OSError("Extension snapshot readback did not match")
    print(args.mode, "eligible", len(result["evidence"]), "rejected", len(result["refused"]),
          "formal metadata complete", result["complete_metadata_only"])
    if args.require_complete and not result["complete_metadata_only"]:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
