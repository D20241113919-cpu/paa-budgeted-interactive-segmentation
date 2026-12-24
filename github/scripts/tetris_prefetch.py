"""TETRIS's public validation archive, with bounded on-demand HTTP ZIP reads.

The archive is larger than the local workspace free space; range reads avoid a
second 6.8 GB copy. Source filenames can contain demographic fields: generated
private outputs use opaque IDs; the source path crosswalk is never a public item.
"""
from collections import defaultdict,OrderedDict
from pathlib import Path
import argparse,csv,fcntl,hashlib,io,json,os,re,shutil,tempfile,time,zipfile
import urllib.request
import cv2
import numpy as np
from PIL import Image
from paaeval.common import ROOT,INPUT,seed,atomic_json
from paaeval.manifest import normalized_clicks
TOTAL=6809018368
URL="https://drive.usercontent.google.com/download?id=1iJgohY1XBSnY-kRUoaRZJlu0HZbyHcyK&export=download&confirm=t"
class RangeFile(io.RawIOBase):
    def __init__(self,url=URL,size=TOTAL):
        self.url=url;self.size=size;self.i=0;self.cache=OrderedDict(); self.block=131072
        self.validator=None;self.read_bytes=0;self.nget=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.i
    def seek(self,off,whence=0):
        if whence==1:off=self.i+off
        if whence==2:off=self.size+off
        if off<0:raise OSError("negative range")
        self.i=off;return off
    def _get(self,b,e):
        # Require the exact advertised range; do not treat an ignored Range
        # request as a full-archive download.
        headers={"Range":f"bytes={b}-{e-1}","Accept-Encoding":"identity","Cache-Control":"no-cache"}
        err=None
        for _ in range(3):
            try:
                q=urllib.request.Request(self.url,headers=headers)
                with urllib.request.urlopen(q,timeout=40) as x:
                    if x.status!=206 or x.headers.get("Content-Range")!=f"bytes {b}-{e-1}/{self.size}":
                        raise OSError(f"Wrong range response: {x.status} {x.headers.get('Content-Range')}")
                    et=x.headers.get("ETag")
                    if self.validator is None:self.validator=et
                    elif et and et!=self.validator:raise OSError("TETRIS archive changed during read")
                    val=x.read(e-b+1)
                    if len(val)!=e-b:raise OSError("Truncated range")
                    self.read_bytes+=len(val);self.nget+=1
                    return val
            except OSError as exc:err=exc;time.sleep(1)
        raise RuntimeError(f"Failed official TETRIS range {b}–{e}: {err}")
    def read(self,n=-1):
        end=self.size if n<0 else min(self.size,self.i+n)
        if end<=self.i:return b""
        b=self.i;self.i=end
        if end-b>=self.block:
            return self._get(b,end)
        chunk=[];k=b
        while k<end:
            start=(k//self.block)*self.block
            stop=min(self.size,start+self.block)
            if start not in self.cache:self.cache[start]=self._get(start,stop)
            self.cache.move_to_end(start)
            while len(self.cache)>12:self.cache.popitem(last=False)
            chunk.append(self.cache[start][k-start:min(end,stop)-start])
            k=stop
        return b"".join(chunk)
def encode_img(im,suffix):
    okw,data=cv2.imencode(suffix,im)
    if not okw:raise ValueError("Image encode failed")
    return data.tobytes()
def resize_codes(mask, target, tile_rows=32):
    # Same interpolation and overwrite order as the original reference:
    # ascending packed RGB codes, binary 0/1 input, OpenCV linear target.
    h,w=mask.shape[:2]
    vals=set()
    for i in range(0,h,tile_rows):
        m=mask[i:i+tile_rows]
        c=m[...,2].astype(np.int32)
        c |= m[...,1].astype(np.int32) << 8
        c |= m[...,0].astype(np.int32) << 16
        vals.update(np.unique(c).tolist())
    dst=np.zeros(target[::-1],np.int32)
    for c in sorted(x for x in vals if x):
        bgr=(int(c>>16),int((c>>8)&255),int(c&255))
        m=cv2.inRange(mask,bgr,bgr)
        m//=np.uint8(255)
        out=cv2.resize(m,target,interpolation=cv2.INTER_LINEAR)
        del m
        dst[out!=0]=c
    return dst

def compare_resize_reference():
    rng=np.random.default_rng(20261217)
    for shape,target in [((67,94),(61,45)),((23,55),(9,20)),((19,20),(12,9))]:
        palette=np.array([[0,0,0],[5,18,206],[1,0,0],[200,7,1],[0,255,7]],np.uint8)
        m=palette[rng.integers(len(palette),size=shape)]
        cc=m[...,2].astype(np.int32)|(m[...,1].astype(np.int32)<<8)|(m[...,0].astype(np.int32)<<16)
        old=np.zeros(target[::-1],np.int32)
        for c in np.unique(cc):
            if c:
                r=cv2.resize((cc==c).astype(np.uint8),target,interpolation=cv2.INTER_LINEAR)
                old=np.where(r,int(c),old)
        assert np.array_equal(old,resize_codes(m,target)),(shape,target)
    print("Prior and low-memory label-resize implementations are exactly equal on test fixtures",flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--size",type=int,default=120)
    a.add_argument("--inventory-only",action="store_true")
    a.add_argument("--verify-memory-invariants",action="store_true")
    a.add_argument("--virtual-only",action="store_true",help="Verify and register individual prepared input shards without assembling a second copy.")
    u=a.parse_args()
    if u.verify_memory_invariants:
        compare_resize_reference();return
    lock=None
    if not u.inventory_only:
        INPUT.mkdir(parents=True,exist_ok=True)
        lock=(INPUT/".tetris_assembly.lock").open("a")
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError("Another TETRIS input preparer already holds the scoped assembly lock") from exc
        # A validated existing case registry should be audited, not recreated.
        ready=ROOT/"data_manifests/tetris_panel.json"
        if ready.is_file():
            latest=json.loads(ready.read_text())
            if len(latest["records"])!=u.size:
                raise FileExistsError("Existing frozen TETRIS panel has a different size; preserve it and create a distinct protocol.")
            if all((INPUT/"tetris_asset_checkpoints"/(row["id"]+".zip")).is_file() for row in latest["records"]):
                print("ALREADY PREPARED",u.size,"Use paaeval.tetris_shards to revalidate it without a network request",flush=True)
                return
    cv2.setNumThreads(1)
    val=ROOT/"source/rclicks/datasets/TETRIS_val.txt"
    train=ROOT/"source/rclicks/datasets/TETRIS_train.txt"
    stable=lambda v:{Path(s.strip()).stem if Path(s.strip()).suffix.lower() in (".jpg",".jpeg",".png") else s.strip() for s in v.read_text().splitlines() if s.strip()}
    val_set=stable(val);tr_set=stable(train)
    print("read published splits",len(tr_set),len(val_set),"overlap",len(tr_set&val_set),flush=True)
    if tr_set&val_set:raise ValueError("Author train/validation lists overlap")
    click=defaultdict(lambda:defaultdict(list))
    with open(INPUT/"clicks.csv") as fh:
        for r in csv.DictReader(fh):
            if r["dataset"]=="TETRIS" and r["click_type"]=="first":
                click[r["image_stem"]][r["object_stem"]].append(tuple(int(r[x]) for x in ("x","y","w","h")))
    src=RangeFile()
    with zipfile.ZipFile(src) as z:
        images={Path(n).stem:n for n in z.namelist() if "images" in Path(n).parts and Path(n).suffix.lower() in (".jpg",".jpeg",".png")}
        masks={Path(n).stem:n for n in z.namelist() if "masks" in Path(n).parts and Path(n).suffix.lower()==".png"}
        k=set(images)&set(masks)&set(click)&val_set
        if not k:raise ValueError(dict(images=len(images),masks=len(masks),valid=len(val_set),clicks=len(click)))
        print("INDEXED",len(images),len(masks),len(k),"validation images paired to RClicks first click records",flush=True)
        if u.inventory_only:return
        subset=INPUT/"tetris_subset.zip"
        partial_dir=INPUT/"tetris_asset_checkpoints"
        partial_dir.mkdir(exist_ok=True)
        out=[];rejects=[]
        dims={}
        for lp in sorted((ROOT/"logs").glob("tetris_prefetch_v*.log")):
            for match in re.finditer(r"^DECODED \d+ ([0-9a-f]{20}) shape \((\d+), (\d+)\)$",lp.read_text(),re.M):
                dims[match[1]]=[int(match[2]),int(match[3])]
        reserve=3300000000
        if shutil.disk_usage(partial_dir).free<reserve:
            raise RuntimeError("TETRIS prefetch paused at space reserve before opening another case")
        candidates=sorted(k,key=lambda n:seed("paa-tetris-validation-v1",n))
        for n in candidates:
            anon=hashlib.sha256(("paa-tetris-image-v1/"+n).encode()).hexdigest()[:20]
            f=partial_dir/(anon+".zip")
            if f.exists():
                with zipfile.ZipFile(f) as q:
                    if q.testzip() is not None:raise ValueError(f"Corrupt checkpoint {anon}")
                    obj=json.loads(q.read("metadata.json"))
                    if obj["id"]!=anon or obj["image"] not in q.namelist() or obj["mask"] not in q.namelist():
                        raise ValueError(f"Bad checkpoint keys {anon}")
                if anon in dims:obj.setdefault("native_image_shape",dims[anon])
                if "native_image_shape" in obj:
                    obj.setdefault("changed_resolution",obj["native_image_shape"]!=obj["shape"])
                out.append(obj)
                if len(out)>=u.size:break
                continue
            ip,mp=images[n],masks[n]
            print("READ",len(out)+1,anon,"compressed bytes",z.getinfo(ip).compress_size,z.getinfo(mp).compress_size,flush=True)
            if shutil.disk_usage(partial_dir).free<reserve:
                raise RuntimeError("TETRIS prefetch paused at disk reserve; previous atomic entries unchanged")
            picraw=z.read(ip)
            maskraw=z.read(mp)
            im=cv2.imdecode(np.frombuffer(picraw,dtype=np.uint8),cv2.IMREAD_COLOR)
            if im is None:raise ValueError(f"Cannot decode official public image {anon}")
            H,W=im.shape[:2]
            target=tuple(round(s*min(1,2048/max(H,W))) for s in (W,H))
            if target!=(W,H): im=cv2.resize(im,target,interpolation=cv2.INTER_LINEAR)
            m=cv2.imdecode(np.frombuffer(maskraw,dtype=np.uint8),cv2.IMREAD_COLOR)
            if m is None or m.shape[:2]!=(H,W):raise ValueError("TETRIS image and mask dimensions differ")
            print("DECODED",len(out)+1,anon,"shape",(H,W),flush=True)
            if target!=(W,H):
                resized=resize_codes(m,target)
            else:
                resized=m[...,2].astype(np.int32)
                resized|=m[...,1].astype(np.int32) << 8
                resized|=m[...,0].astype(np.int32) << 16
            del m
            chosen=None
            # Restrict to an author-specified first-click target where supplied;
            # at one target per image, choose stable hash rank, not performance.
            for targetname,vv in sorted(click[n].items(),key=lambda z:seed("paa-tetris-object-v1",n,z[0])):
                exact=None if not targetname else int(targetname)
                gt=(resized>0 if exact is None else resized==exact)
                if not gt.any() or gt.all():continue
                clicks=normalized_clicks(vv,*target)
                on=[xy for xy in clicks if gt[xy[1],xy[0]]]
                if len(on)<5:continue
                points=sorted(on,key=lambda xy:seed("paa-tetris-validation-click",anon,*xy))[:5]
                chosen=(targetname,gt,points)
                break
            if chosen is None:
                rejects.append(anon)
                continue
            pic=encode_img(im,".png") if target!=(W,H) else picraw
            image=f"anonymized/images/{anon}"+(".png" if target!=(W,H) else Path(images[n]).suffix.lower())
            mask=f"anonymized/masks/{anon}.png"; g=chosen[1]
            row={"dataset":"tetris","source":anon,"id":anon,"image":image,"mask":mask,
                 "points":chosen[2],"shape":list(g.shape),"native_image_shape":[H,W],
                 "changed_resolution":target!=(W,H),"source_split":"RClicks TETRIS val, training-listed frames excluded",
                 "gt_area":float(g.mean()),"historical":"optional extension",
                 "image_encoded_sha256":hashlib.sha256(picraw).hexdigest(),
                 "annotation_encoded_sha256":hashlib.sha256(maskraw).hexdigest(),
                 "rgb_sha256":hashlib.sha256(f"{g.shape[0]}x{g.shape[1]}:".encode()+im[...,::-1].tobytes()).hexdigest()}
            tmp=f.with_suffix(".part")
            with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as q:
                q.writestr(image,pic);q.writestr(mask,encode_img((g*255).astype(np.uint8),".png"))
                q.writestr("metadata.json",json.dumps(row))
            tmp.replace(f);out.append(row)
            print("FROZEN",len(out),u.size,"net MB",round(src.read_bytes/1024**2,2),flush=True)
            if len(out)>=u.size:break
        if len(out)<u.size:raise ValueError("Insufficient eligible official val inputs")
        out.sort(key=lambda r:(r["gt_area"],seed("tetris-area-tie",r["id"])))
        for i,row in enumerate(out):
            row["stratum"]=f"tetris-area-{i//3:03d}"
        need=sum((partial_dir/(z["id"]+".zip")).stat().st_size for z in out)
        assemble=not u.virtual_only and not subset.exists() and shutil.disk_usage(partial_dir).free>=reserve+need
        if assemble:
            temporary=tempfile.NamedTemporaryFile(dir=subset.parent,prefix="tetris-assembled-",suffix=".part",delete=False)
            tp=Path(temporary.name);temporary.close()
            with zipfile.ZipFile(tp,"w",compression=zipfile.ZIP_STORED) as final:
                for row in out:
                    with zipfile.ZipFile(partial_dir/(row["id"]+".zip")) as q:
                        for n in (row["image"],row["mask"]):final.writestr(n,q.read(n))
            with tp.open("rb") as z:os.fsync(z.fileno())
            if subset.exists():raise FileExistsError("An immutable archive already occupies the intended destination")
            tp.replace(subset)
        audit={"schema":"paa-tetris-validation-v1","records":out,"source_zip_bytes":TOTAL,
               "source_zip_validator":src.validator,"ids_are_opaque":True,
               "prepared_storage_mode":"verified individual shards with an assembled copy" if assemble else "verified individual shards only; no extra copies required",
               "population":"Published validation split only; one randomly hash-ranked eligible target per photo and first fixed number of photos. No validation image used to choose conclusions.",
               "resampling_protocol":"Cap only optional TETRIS input long edge at 2048, bilinear image and respective binary object-mask support. Reported native output refers to a model's mask logits before postprocessing; full evaluation masks use the declared processed input dimensions. Original source bytes identified by hashes.",
               "num_candidates_paired":len(candidates),"excluded_before_model_for_start_eligibility":len(rejects)}
        atomic_json(ROOT/"data_manifests/tetris_panel.json",audit)
        print("TETRIS COMPLETE",len(out),subset.stat().st_size if subset.exists() else "no assembly copy",flush=True)
if __name__=="__main__":main()

