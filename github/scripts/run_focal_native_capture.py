"""FocalClick full-policy lossless capture; smoke vs formal is determined by CLI."""
import sys
from paaeval import trajectory, native_capture, common, models
def run():
    if "--model" in sys.argv and sys.argv[sys.argv.index("--model")+1]=="focalclick":
        from paaeval.focalclick import FocalClick,NAME,WEIGHT,PIN,SHA
        common.EXPECTED_INPUT[WEIGHT]=SHA
        models.MODEL_INFO[NAME]={"family":"FocalClick SegFormer B0-S2","pin":PIN,"threshold":.49,
                                 "train":"COCO+LVIS (author checkpoint)","capture_mode":native_capture.FORMAT}
        class CaptureFocal(FocalClick):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw)
                self.net.register_forward_hook(self._core)
                refine=self.net.refine
                def run(*args,**kwargs):
                    out=refine(*args,**kwargs)
                    for name in ("instances_refined","instances_coarse"):
                        native_capture.tensor(native_capture.STATE["pending"],"FocalClick refiner",out[name],name)
                    return out
                self.net.refine=run
                self.info["logit_capture"]="Coarse segmentator and actual refinement output tensors before resize/fusion, stored losslessly."
            def _core(self,m,x,out):
                native_capture.tensor(native_capture.STATE["pending"],"FocalClick native segmentator",out["instances"],"instances")
            def step(self,h,**kw):
                if native_capture.STATE["pending"]:raise RuntimeError("preceding native call not committed")
                native_capture.STATE["histories"]=[list(map(list,h))]
                return super().step(h,**kw)
        trajectory.ISegm=CaptureFocal
    else:
        trajectory.ISegm=native_capture.CaptureISegm
    trajectory.SAM=native_capture.CaptureSAM
    trajectory.FrameOutput=native_capture.CaptureFrame
    trajectory.run()
if __name__=="__main__":run()

