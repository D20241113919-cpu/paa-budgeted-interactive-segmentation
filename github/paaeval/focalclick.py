"""Additional official FocalClick family adapter with recurrent crop state."""
from __future__ import annotations
import copy,sys
import numpy as np
import torch
from . import models,common,trajectory
from .optional import enable_optional
NAME="focalclick"
WEIGHT="weights/focal_cocolvis_b0s2.pth"
SHA="98611f3424d030f02a8250c7d183fca73f1b4af25331daaac9976bfb9b90b599"
PIN="d61a76b2c88c56106e97d505ce41d16aa2535021"
class FocalClick(models.ISegm):
    def __init__(self,name,device,bs=1):
        if name!=NAME:
            super().__init__(name,device,bs);return
        models.Model.__init__(self,name,device,bs)
        sys.path.insert(0,str(common.ROOT/"source/focal"))
        w=torch.load(common.ROOT/WEIGHT,map_location="cpu",weights_only=True)
        if set(w) >= {"config","state_dict"}:
            print("FocalClick model entry:",w["config"]["class"],flush=True)
        else:
            raise ValueError("Unrecognized official checkpoint schema")
        from isegm.utils.serialization import load_model
        from isegm.inference.clicker import Click,Clicker
        from isegm.inference.predictors import get_predictor
        self.Click,self.Clicker=Click,Clicker
        self.get_predictor=get_predictor
        net=load_model(w["config"])
        net.load_state_dict(w["state_dict"],strict=True);net.to(self.device).eval()
        if not net.with_prev_mask:raise ValueError("Wrong FocalClick recurrent checkpoint")
        self.net=net;self.threshold=.49
        self.zoom=dict(target_size=400,expansion_ratio=1.4)
        self.predictor=get_predictor(net,"FocalClick",self.device,infer_size=256,prob_thresh=.49,
                                     zoom_in_params=self.zoom,focus_crop_r=1.4)
        self.forward_calls=0
        self.hook=net.register_forward_hook(self._count)
        self.info.update({"weights_sha256":common.verify(WEIGHT),
                          "configuration":"SegFormer B0-S2 official COCO+LVIS; native FocalPredictor; crop inference size 256, target/focus crop factor 1.4; previous probability mask and click history preserved."})
    def load(self,image,dataset=None):
        if self.name!=NAME:return super().load(image,dataset)
        n=600 if dataset=="davis" else 400
        if n!=self.zoom["target_size"]:
            self.zoom=dict(target_size=n,expansion_ratio=1.4)
            self.predictor=self.get_predictor(self.net,"FocalClick",self.device,prob_thresh=.49,zoom_in_params=self.zoom,infer_size=256,focus_crop_r=1.4)
        self.image=np.asarray(image).copy()
        return {"image_preprocessing_s":0.,"image_encoder_s":None,"separated_image_encoder":False}
def main():
    enable_optional()
    common.EXPECTED_INPUT[WEIGHT]=SHA
    models.MODEL_INFO[NAME]={"family":"FocalClick SegFormer B0-S2","pin":PIN,"threshold":.49,"train":"COCO+LVIS (author weights)"}
    trajectory.ISegm=FocalClick
    trajectory.run()
if __name__=="__main__":main()

