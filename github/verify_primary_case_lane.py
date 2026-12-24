"""Read-only validator for one pinned primary mask-only CPU model lane."""
import argparse
from collections import Counter
import hashlib
import json
import math
import re
import stat
import sys
import zipfile
from pathlib import Path

MANIFEST = "2e9304cbaa8e159f2a1005f04d984e0be3bd2566b26160e8ecfe5dd6500d3339"
DOMAINS = ("original_coco", "reserved_coco", "davis", "berkeley", "grabcut")
COUNTS = (120, 120, 77, 100, 50)
PYTHON_PIN = "3.12.16"
SEEDS = (0, 103, 1201, 88433, 20261217)
RULES = [("P1", 0)] + [(p, s) for p in ("P2", "P3") for s in SEEDS]
TOOLS = {
    "common.py": "bf93d6a05d1ee116201fbf0aaad5434423b8978d2eb58aae35c6ed89f75a630d",
    "models.py": "406fbf181b8164b71a8768dedb0c8f8060cf245e1579f2953fd6c335cf64bb66",
    "trajectory.py": "5bc277b97c46226cc05d7a9ae984d2270be5469210c3052a2884ff02f9619782",
}
SETTINGS = {
    "sam2-tiny": (3, 8, "model.safetensors_sha256", "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7"),
    "sam2-small": (2, 8, "model.safetensors_sha256", "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60"),
    "ritm": (2, 1, "weights_sha256", "5f69cfce354d1507e3850bfc39ee7057c8dd27b6a4910d1d2dc724916b9ee32b"),
    "simpleclick": (2, 1, "weights_sha256", "4c8472e21cdfed6d05301f14f5c6a244f21b453a59a8aee52238dc7b12223f4a"),
}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def regular(path):
    require(stat.S_ISREG(path.lstat().st_mode), "not a regular non-symlink file")


def sha_file(path):
    regular(path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def strict_json(raw):
    def pairs(items):
        d = {}
        for k, v in items:
            require(k not in d, "duplicate JSON key")
            d[k] = v
        return d
    def reject(val):
        raise ValueError("non-finite JSON value: " + val)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def expected_core(model):
    threads, batch, _, _ = SETTINGS[model]
    return dict(schema="paa-v1-raw", model=model, manifest_sha256=MANIFEST,
                policies=[list(x) for x in RULES], max_clicks=10, batch_size=batch,
                device="cpu", torch="2.15.0+cpu", python=PYTHON_PIN, machine="x86_64",
                threads=threads, toolchain=TOOLS, CUDA=None, GPU=None)


def check_metadata(path, model):
    regular(path)
    require(path.stat().st_size <= 1_000_000, "oversized run metadata")
    obj = strict_json(path.read_bytes())
    _, _, key, weight = SETTINGS[model]
    require(obj["core"] == expected_core(model), "run metadata differs from pinned original CPU settings")
    require(obj["predictor"].get(key) == weight, "run metadata has wrong pinned predictor weight")
    return sha_file(path)


def key(row):
    return row["dataset"] + "/" + row["id"]


def archive_rel(row):
    return row["dataset"] + "/" + row["id"].replace("/", "_") + ".zip"


def load_registry(path):
    require(sha_file(path) == MANIFEST, "manifest SHA-256 does not match the pinned original")
    rows = strict_json(path.read_bytes())["records"]
    need = dict(zip(DOMAINS, COUNTS))
    require(dict(Counter(r["dataset"] for r in rows)) == need, "wrong frozen domain counts")
    groups = [[r for r in rows if r["dataset"] == d] for d in DOMAINS]
    order = [g[j] for j in range(max(COUNTS)) for g in groups if j < len(g)]
    require(len({key(r) for r in order}) == len({archive_rel(r) for r in order}) == sum(COUNTS),
            "duplicate manifest or canonical filename")
    for r in order:
        require(len(r["points"]) == 5 and len(r["shape"]) == 2 and
                all(type(x) is int and x >= 1 for x in r["shape"]), "wrong frozen shape/starts")
    return order


def simulation_seed(frame, start, policy, rep, k):
    d = frame["dataset"]
    legacy = {"original_coco": "coco-pair-eval-v1", "reserved_coco": "coco-pair-eval-transfer-v1",
              "davis": "davis-sealed-v1"}
    query = ((legacy[d], "correction", frame["id"], start)
             if k == 2 and policy == "P2" and rep == 0 and d in legacy else
             ("paa-multiround-v1", d, frame["id"], start, policy, rep, k))
    return int.from_bytes(hashlib.sha256(":".join(map(str, query)).encode()).digest()[:8], "big")


def check_archive(path, frame, model):
    regular(path)
    before = path.stat()
    h, w = frame["shape"]
    stride = (h * w + 7) // 8
    with zipfile.ZipFile(path) as z:
        require(sorted(z.namelist()) == ["mask_packbits.bin", "metrics.json"],
                "not exactly a canonical two-member mask ZIP")
        require(z.getinfo("metrics.json").file_size <= 8_000_000, "oversized metrics JSON")
        q = strict_json(z.read("metrics.json"))  # reading to EOF enforces CRC
        require(q["frame"] == frame, "saved frame/starts/image/annotation identity differs")
        require(q["meta"] == expected_core(model), "wrong model, manifest, CPU, pins or build mode")
        n = q["mask_count"]
        require(type(n) is int and 1 <= n <= 550 and q["mask_byte_stride"] == stride and
                z.getinfo("mask_packbits.bin").file_size == n * stride, "inconsistent packed mask length")
        masks = []
        with z.open("mask_packbits.bin") as f:
            for _ in range(n):
                b = f.read(stride)
                require(len(b) == stride, "truncated packed mask")
                if h*w % 8:
                    require(not b[-1] & ((1 << (8-h*w%8))-1), "nonzero packed-mask padding bits")
                masks.append(hashlib.sha256(b).hexdigest())
            require(f.read(1) == b"", "unexpected extra mask bytes/invalid CRC")
        require(len(set(masks)) == n, "noncanonical duplicate mask payload")
    decodes = q["decodes"]
    require(type(decodes) is list and len(decodes) > 0, "missing prediction records")
    trajectories = q["trajectories"]
    expected = {(j, p, s) for j in range(5) for p, s in RULES}
    labels, used, first = set(), set(), {}
    for tr in trajectories:
        j, p, s = tr["start_index"], tr["policy"], tr["seed"]
        label = (j, p, s)
        require(type(j) is int and type(s) is int and label in expected and label not in labels,
                "duplicate or wrong start/policy/seed")
        labels.add(label)
        point = [*frame["points"][j], 1]
        require(tr["first_click"] == point and len(tr["steps"]) == 10, "incomplete ten-click path")
        history, prior = set(), None
        for k, step in enumerate(tr["steps"], 1):
            ix, di, closed = step["mask_idx"], step["decode_idx"], step["closed"]
            require(step["k"] == k and type(ix) is int and 0 <= ix < n and
                    step["mask_sha256"] == masks[ix], "incorrect click index or mask SHA")
            used.add(ix)
            iou = step["iou"]
            require(type(iou) in (int,float) and math.isfinite(iou) and 0 <= iou <= 1, "bad IoU")
            new = step["new_click"]
            if k == 1:
                require(step["prng_step_seed"] is None and new == point and not closed,
                        "first click does not match the frozen start")
                initial = (step["mask_sha256"], iou)
                require(j not in first or first[j] == initial, "same start has different first prediction")
                first[j] = initial
            else:
                require(step["prng_step_seed"] == simulation_seed(frame, j, p, s, k),
                        "wrong exact correction seed")
            if closed:
                require(closed in {"perfect_on_valid_pixels", "all_errors_already_clicked"} and prior is not None
                        and di is None and new is None and step["mask_sha256"] == prior["mask_sha256"]
                        and iou == prior["iou"] and (not prior["closed"] or closed == prior["closed"]),
                        "invalid terminal carry")
            else:
                require((prior is None or not prior["closed"]) and type(di) is int and 0 <= di < len(decodes)
                        and type(new) is list and len(new) == 3 and all(type(x) is int for x in new),
                        "invalid prediction/click record")
                x, y, sign = new
                require(0 <= x < w and 0 <= y < h and sign in (0,1) and (x,y) not in history,
                        "repeated/out-of-shape click")
                history.add((x,y))
            require(step["actual_clicks"] == len(history), "wrong actual interaction count")
            prior = step
    require(labels == expected and len(trajectories) == 55 and used == set(range(n)),
            "wrong complete 55-path coverage or unindexed mask bytes")
    fp = sha_file(path)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), "archive changed during audit")
    return fp


def validate(manifest, model, lanes):
    rows = load_registry(manifest)
    rel_rows = {archive_rel(r): r for r in rows}
    domain_set = set(DOMAINS)
    candidates = {}
    problems, metadata = [], []
    for lane in lanes:
        require(lane.is_dir() and lane.resolve() == lane.absolute(), "case lane must exist and not traverse a symlink")
        receipt = lane / "run_metadata.json"
        try:
            metadata.append({"path": str(receipt), "sha256": check_metadata(receipt, model)})
            verified_meta = True
        except (ValueError, OSError, KeyError, TypeError) as e:
            problems.append({"path": str(receipt), "reason": str(e)})
            verified_meta = False
        for d in sorted(lane.iterdir()):
            if d.name == "run_metadata.json":
                continue
            if d.name not in domain_set or d.is_symlink() or not d.is_dir():
                problems.append({"path": str(d), "reason": "foreign, partial or unexpected lane entry"})
                continue
            for path in sorted(d.iterdir()):
                rel = path.relative_to(lane).as_posix()
                if rel not in rel_rows:
                    problems.append({"path": str(path), "reason": "foreign or noncanonical case filename"})
                    continue
                candidates.setdefault(rel, []).append((path, verified_meta))
    valid, absent, unusable = {}, [], []
    for j, row in enumerate(rows, 1):
        case = {"ordinal": j, "case": key(row)}
        found = candidates.get(archive_rel(row), ())
        if not found:
            absent.append(case)
            continue
        if len(found) != 1:
            unusable.append({**case, "reason": "duplicate candidate archives; isolate exact approved original"})
            continue
        path, meta_ok = found[0]
        try:
            require(meta_ok, "unverified run metadata for candidate lane")
            valid[key(row)] = {"ordinal": j, "archive_sha256": check_archive(path, row, model)}
        except (ValueError, OSError, KeyError, TypeError, OverflowError, RuntimeError, zipfile.BadZipFile) as e:
            unusable.append({**case, "reason": str(e)})
    return {
        "model": model, "manifest_sha256": MANIFEST, "planned_cases": len(rows),
        "scope": "Verified mask/metrics bytes and recorded provenance only; no native logits, source IOU recalculation, or inference.",
        "metadata": metadata, "verified_cases": valid,
        "archive_not_found": absent, "archives_found_but_failed_verification": unusable,
        "scope_problems": problems, "complete": len(valid) == len(rows) and not (problems or unusable),
    }


def main(argv=None):
    global PYTHON_PIN
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model", choices=tuple(SETTINGS), required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--lane", type=Path, action="append",
                   help="Canonical private model-cpu directory with domain folders and original run_metadata.json. Repeat for disjoint candidate lanes.")
    g.add_argument("--no-lanes-inventory", action="store_true", help="Register no supplied candidate lanes; not proof of permanent absence")
    p.add_argument("--python-version", default="3.12.16", type=str, help="Exact observed 3.12 patch; explicit changed runtime is not original parity")
    a = p.parse_args(argv)
    if not re.fullmatch(r"3\.12\.[0-9]+",a.python_version):p.error("expected a precise 3.12 patch version")
    PYTHON_PIN=a.python_version
    try:
        report = validate(a.manifest, a.model, a.lane or [])
        report["expected_runtime"] = expected_core(a.model)
        report["no_candidate_lanes_supplied"] = bool(a.no_lanes_inventory)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(json.dumps({"fatal": str(e), "complete": False}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 2 if report["scope_problems"] or report["archives_found_but_failed_verification"] else (
        0 if report["complete"] else 1)


if __name__ == "__main__":
    raise SystemExit(main())

