"""Low-space read-only view of checkpointed public-input TETRIS files."""
import argparse,hashlib,json,os,zipfile
from pathlib import Path
import numpy as np
from .common import ROOT,INPUT,sha,atomic_json,read_images
class VirtualTetris:
    def __init__(self,root=None):
        self.root=root or INPUT/"tetris_asset_checkpoints"
        self.z=None;self.key=None
    def read(self,name):
        k=Path(name).stem
        if len(k)!=20 or any(c not in "0123456789abcdef" for c in k):
            raise ValueError("Only opaque registered shard paths are accepted")
        if k!=self.key:
            self.close()
            self.z=zipfile.ZipFile(self.root/(k+".zip"))
            self.key=k
        return self.z.read(name)
    def close(self):
        if self.z is not None:self.z.close()
        self.z=None;self.key=None
    def __enter__(self):return self
    def __exit__(self,*etc):self.close()
def audit(output):
    fn=ROOT/"data_manifests/tetris_panel.json"
    mf=json.loads(fn.read_text())
    all_cases=mf["records"]
    assert len(all_cases)==120 and len({r["id"] for r in all_cases})==120
    assert all(len(x["points"])==5 and x["source_split"].startswith("RClicks TETRIS val") for x in all_cases)
    records=[]
    with VirtualTetris() as z:
        for part in all_cases:
            im,gt,valid=read_images(z,part)
            w,h=im.size
            assert gt.shape==(h,w) and [h,w]==part["shape"] and max(h,w)<=2048
            rgb=hashlib.sha256(f"{h}x{w}:".encode());rgb.update(np.asarray(im).tobytes())
            assert part["rgb_sha256"]==rgb.hexdigest(),str(part["id"])
            assert all(gt[y,x] for x,y in part["points"])
            records.append({"opaque_id":part["id"],"rgb_sha256":rgb.hexdigest(),"file_sha256":sha(z.root/(part["id"]+".zip"))})
    try:
        with zipfile.ZipFile(INPUT/"tetris_subset.zip") as z:
            # Compare exact bytes with each independently verified read path.
            with VirtualTetris() as small:
                for part in all_cases:
                    for n in (part["image"],part["mask"]):assert z.read(n)==small.read(n)
            assert len(z.namelist())==240
        aggregate={"status":"verified all entries byte-identical to individual shards","sha256":sha(INPUT/"tetris_subset.zip")}
    except (OSError,zipfile.BadZipFile,AssertionError,KeyError) as e:
        aggregate={"status":"failed verification; preserve for audit and use checked individual shards","error_class":type(e).__name__}
    atomic_json(output,{"scope":" official validation inputs, not predictions. No raw coordinates/paths in this audit index.",
                        "total_inputs_verified":len(records),"manifest_sha256":sha(fn),"aggregate_archive":aggregate,"rows":records})
    print("TETRIS VERIFIED",len(records),aggregate,flush=True)
def main():
    a=argparse.ArgumentParser();a.add_argument("--output",type=Path,required=True);b=a.parse_args();audit(b.output)
if __name__=="__main__":main()
