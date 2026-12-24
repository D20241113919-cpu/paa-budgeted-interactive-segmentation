"""P4 extension: preserve genuine SegNeXt head logits as well as predictor logits."""
import hashlib, importlib.util, json, os, types
import numpy as np
from paaeval import clickability,common,native_capture,stream_native,trajectory
import mmcv.utils.ext_loader as ext
case={}
def _configure_in_process_optional_loader():
    raw_loader=ext.load_ext
    try:found=importlib.util.find_spec("mmcv._ext")
    except ImportError:found=None
    if not found:
        def lazy(name,funcs):
            try:return raw_loader(name,funcs)
            except ModuleNotFoundError as e:
                if e.name!="mmcv."+name:raise
                namespace=types.SimpleNamespace()
                for f in funcs:
                    def absent(*a,_op=f,**kw):
                        raise RuntimeError("Native optional operator actually needed: "+_op)
                    setattr(namespace,f,absent)
                return namespace
        ext.load_ext=lazy
class CaptureP4(stream_native.StreamingFrame):
    def __init__(self,frame,metadata):
        super().__init__(frame,metadata); self.policy_events=[]; case["frame"]=self
    def policy(self,head,prob,history,seed,click,err,fallback):
        raw=[]
        native_capture.tensor(raw,"RClicks native SegNeXt head",head,"pre_resize_normalization_logits")
        event=len(self.policy_events)
        items=[self.append_tensor(event,k,*v) for k,v in enumerate(raw)]
        for k in items:k["policy_event_idx"]=k.pop("decode_idx")
        self.policy_events.append(dict(event_idx=event,actual_previous_history=[list(h) for h in history],
             seed=seed,selected=list(click),uniform_zero_mass_fallback=fallback,
             signed_error_mask_packbits_sha256=hashlib.sha256(np.packbits(err,axis=None)).hexdigest(),
             normalized_sampling_plane_sha256=hashlib.sha256(np.ascontiguousarray(prob)).hexdigest(),
             normalized_sampling_plane_shape=list(prob.shape),native_tensors=items))
    def save(self,path):
        self.data["p4_policy_output_index"]="native_logits/p4_policy_index.json"
        self.data["p4_policy_outputs"]=len(self.policy_events)
        # Filter terminal carried states; only newly selected corrections call SegNeXt.
        expect=sum(1 for q in self.data["trajectories"] for k in q["steps"][1:] if k["new_click"] is not None)
        if expect!=len(self.policy_events):raise ValueError(f"Expected {expect} P4 model calls; captured {len(self.policy_events)}")
        self.rawlog.writestr("native_logits/p4_policy_index.json",json.dumps(self.policy_events,separators=(",",":")))
        super().save(path)
        case.clear()
def record(*a):case["frame"].policy(*a)
if __name__=="__main__":
    _configure_in_process_optional_loader()
    trajectory.SAM=native_capture.CaptureSAM
    trajectory.ISegm=native_capture.CaptureISegm
    trajectory.FrameOutput=CaptureP4
    trajectory.do_sam=stream_native.sam_serial
    clickability.run(record)
