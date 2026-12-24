"""I/O, seeds, and correction primitives. Original inputs stay read-only."""
from __future__ import annotations
import hashlib, io, json, os, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/"inputs"
BASE=ROOT/"baseline"/"repro"
ARCHIVES={"original_coco":"coco_mval.zip","reserved_coco":"coco_mval.zip",
          "davis":"davis.zip","berkeley":"berkeley.zip","grabcut":"grabcut.zip"}
ROUNDS=(1,2,3,5,10)
SEEDS=(0,103,1201,88433,20261217)
RULES=(("P1",0),)+tuple((p,s) for p in ("P2","P3") for s in SEEDS)
EXPECTED_INPUT={
    "inputs/coco_mval.zip":"86829703329f28a11ebc93619bc5786752a8cdbd29f70bf5df264054d8f3712d",
    "inputs/davis.zip":"55c6062ba6e5ca375d632941f7ce7f789db4cd49543180a5fc9e8e8815421699",
    "inputs/berkeley.zip":"1fdafe037a331a88fc8f4d87c2090bbfb42318d8cdda9f263e8f43c2c7f4c2a7",
    "inputs/grabcut.zip":"15b031ac8ac02fa33da6be3155bba49e1e5e160918d57c134b800151d0a93b4d",
    "inputs/clicks.csv":"5ce02e05f7f5517501a0a70e2cc64b77f7c5a0a3b13e34570bbb33406c8be3af",
    "weights/cocolvis_vit_base.pth":"4c8472e21cdfed6d05301f14f5c6a244f21b453a59a8aee52238dc7b12223f4a",
    "weights/coco_lvis_h18_itermask.pth":"5f69cfce354d1507e3850bfc39ee7057c8dd27b6a4910d1d2dc724916b9ee32b",
    "weights/sam2-tiny/config.json":"860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce",
    "weights/sam2-tiny/model.safetensors":"48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
    "weights/sam2-small/config.json":"97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9",
    "weights/sam2-small/model.safetensors":"0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60",
    **{f"weights/sam2-{v}/preprocessor_config.json":"6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d"
       for v in ("tiny","small")},
}
def sha(p):
    with open(p,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def verify(relative):
    digest=sha(ROOT/relative)
    if relative in EXPECTED_INPUT and digest != EXPECTED_INPUT[relative]:
        raise ValueError(f"SHA mismatch: {relative}: {digest}")
    return digest
def seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str,parts)).encode()).digest()[:8],"big")
def atomic_json(path,d):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",suffix=".part",delete=False) as f:
        json.dump(d,f,allow_nan=False,separators=(",",":")); f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        temporary=f.name
    os.replace(temporary,path)
def zip_paths(z,dir_name,ext):
    return {Path(n).stem:n for n in z.namelist()
            if f"/{dir_name}/" in n and Path(n).suffix.lower() in ext}
def read_images(z,row):
    image=Image.open(io.BytesIO(z.read(row["image"]))).convert("RGB")
    mask=np.asarray(Image.open(io.BytesIO(z.read(row["mask"]))))
    if row["dataset"] in ("berkeley","grabcut"):
        # Reference RITM/RClicks decoder: BGR channel 0, 128 ignored,
        # >128 foreground. PIL RGB blue is the identical palette conversion.
        y=np.asarray(Image.open(io.BytesIO(z.read(row["mask"]))).convert("RGB"))[:,:,2]
        valid=y!=128
        gt=y>128
    else:
        gt=(mask.max(-1) if mask.ndim==3 else mask)>0
        valid=np.ones_like(gt)
    if gt.shape != image.size[::-1] or not (gt&valid).any() or not ((~gt)&valid).any():
        raise ValueError(f"Invalid mask for {row['dataset']}/{row['id']}")
    return image,gt,valid
def calc_iou(mask,gt,valid):
    intersection=np.count_nonzero(mask & gt & valid)
    union=np.count_nonzero((mask | gt) & valid)
    return intersection / max(1,union)
def pick_corrective(gt,mask,valid,history,policy,s):
    """Use identical error-sign selection; random support differs only within that sign.

    Distances measured on the full error component; prior clicks excluded from
    candidacy, not punched out before the distance transform. Positive wins
    equal maxima, matching the prior experiment.
    """
    errors=((mask & ~gt)&valid,(gt & ~mask)&valid)
    if not any(e.any() for e in errors):
        return None,"perfect_on_valid_pixels"
    d=[distance_transform_edt(np.pad(e,1))[1:-1,1:-1] for e in errors]
    for x,y,_ in history:
        for a in d:a[y,x]=0
    sign=int(d[1].max()>=d[0].max())
    w=d[sign].ravel()
    peak=w.max()
    if peak==0:
        return None,"all_errors_already_clicked"
    if policy=="P1":
        idx=w.argmax()
    elif policy=="P2":
        ids=np.flatnonzero(w>=max(1,peak*.5))
        idx=np.random.default_rng(s).choice(ids,p=w[ids]/w[ids].sum())
    elif policy=="P3":
        ids=np.flatnonzero(w>0)
        idx=np.random.default_rng(s).choice(ids)
    else:
        raise ValueError(policy)
    y,x=np.unravel_index(idx,gt.shape)
    assert errors[sign][y,x] and (x,y) not in {(h[0],h[1]) for h in history}
    return (int(x),int(y),sign),None
def correction_seed(row,j,policy,rep,k):
    # Historically frozen first correction for P2, retained on original domains.
    legacy={"original_coco":"coco-pair-eval-v1","reserved_coco":"coco-pair-eval-transfer-v1","davis":"davis-sealed-v1"}
    if k==2 and policy=="P2" and rep==0 and row["dataset"] in legacy:
        return seed(legacy[row["dataset"]],"correction",row["id"],j)
    return seed("paa-multiround-v1",row["dataset"],row["id"],j,policy,rep,k)

