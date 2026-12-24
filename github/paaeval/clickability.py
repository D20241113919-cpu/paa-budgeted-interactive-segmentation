"""RClicks probability model on the same error sign as P1/P2/P3.

Uses author's SegNeXt weights and preprocessing. All remaining-pixel fallback
events are explicit; no fake substitute scores are generated.
"""
import copy, io, sys, types
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from . import common,trajectory,models
from .optional import enable_optional
FILE=Path("weights/clickability_model.pth")
PIN="e20bf7636198545331a9d383b77e42107e97ea09"
def make(device,native_observer=None):
    r=common.ROOT/"source"/"rclicks"
    path=r/"rclicks"/"rclicks"
    networks=types.ModuleType("rclicks_core_for_paa")
    networks.__path__=[str(path)]
    sys.modules[networks.__name__]=networks
    sys.path[:0]=[str(r/"mmsegmentation"),str(r/"transalnet")]
    from rclicks_core_for_paa.nets import SegNeXtSaliency
    from rclicks_core_for_paa.utils import padding,unpadding
    import albumentations as alb
    dev=torch.device(device)
    torch.manual_seed(20261217)
    net=SegNeXtSaliency().to(dev).eval()
    with torch.no_grad():net(torch.rand(1,3,100,100,device=dev),torch.rand(1,2,100,100,device=dev))
    w=torch.load(common.ROOT/FILE,map_location="cpu",weights_only=True)
    net.load_state_dict(w,strict=True)
    if native_observer is not None:
        def hook(_m,_inputs,outputs):
            if not isinstance(outputs,dict) or "output" not in outputs:raise RuntimeError("Cannot capture actual RClicks raw head output")
            native_observer(outputs["output"])
        net.encoder_decoder.register_forward_hook(hook)
    norm=alb.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225],max_pixel_value=1.)
    def p_map(im,gt,err):
        src=padding(norm(image=im.astype(np.float32)/255.)["image"])
        frame=torch.from_numpy(np.transpose(src[None,:,:,:],(0,3,1,2))).to(dev)
        k=np.stack([padding(gt.astype(np.float32)),padding(err.astype(np.float32))])[None,...]
        m=torch.from_numpy(k).to(dev)
        ret=unpadding(net(frame,m)["instances"],im.shape)[0,0]
        r=ret.cpu().numpy()
        if not np.isfinite(r).all():raise ValueError("RClicks probability predictor produced nonfinite outputs")
        lo=r.min(); width=r.max()-lo
        return (r-lo)/width if width>0 else np.zeros_like(r)
    return p_map
def run(p4_packet_observer=None,policy_factory=None):
    enable_optional()
    opt="cpu"
    if "--device" in sys.argv:opt=sys.argv[sys.argv.index("--device")+1]
    raw={}
    def capture(v):raw["tensor"]=v.detach().cpu().contiguous()
    p_map=(policy_factory or make)(opt,capture if p4_packet_observer is not None else None)
    current={}
    orig=trajectory.read_images
    def read_images(z,row):
        im,gt,v=orig(z,row)
        current["rgb"]=np.asarray(im)
        return im,gt,v
    trajectory.read_images=read_images
    def pick(gt,mask,valid,h,p,s):
        if p!="P4":return common.pick_corrective(gt,mask,valid,h,p,s)
        errors=[(mask & ~gt)&valid,(gt & ~mask)&valid]
        if not any(e.any() for e in errors):return None,"perfect_on_valid_pixels"
        ds=[distance_transform_edt(np.pad(e,1))[1:-1,1:-1] for e in errors]
        for x,y,_ in h:
            for d in ds:d[y,x]=0
        sign=int(ds[1].max()>=ds[0].max())
        eligible=ds[sign]>0
        if not eligible.any():return None,"all_errors_already_clicked"
        p_map_values=p_map(current["rgb"],gt,errors[sign])
        q=p_map_values.ravel()
        weights=np.where(eligible.ravel(),q,0.).astype(np.float64)
        fallback=bool(weights.sum()==0)
        if fallback:
            # Log exact fallback-state counts (no ineligible point).
            print("P4_ZERO_PROBABILITY",len(h)+1,flush=True)
            weights=eligible.ravel().astype(np.float64)
        ii=np.random.default_rng(s).choice(weights.size,p=weights/weights.sum())
        y,x=np.unravel_index(ii,gt.shape)
        picked=(int(x),int(y),sign)
        if p4_packet_observer is not None:
            p4_packet_observer(raw.pop("tensor"),p_map_values,h,s,picked,errors[sign],fallback)
        return picked,None
    trajectory.pick_corrective=pick
    trajectory.RULES=tuple(("P4",x) for x in common.SEEDS)
    # Include proof of the exact optional checkpoint as well as core predictor.
    for a in models.MODEL_INFO.values():
        a["p4_source_revision"]=PIN
        a["p4_weights_sha256"]=common.sha(common.ROOT/FILE)
        a["p4_note"]="Published RClicks SegNeXt click-map normalized and truncated to the shared admissible error sign. Terminal carryover and zero-mass fallback recorded separately."
    try:
        trajectory.run()
    finally:
        if hasattr(p_map,"close"):p_map.close()
if __name__=="__main__":run()

