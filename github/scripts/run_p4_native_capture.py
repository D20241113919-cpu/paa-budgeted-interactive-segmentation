"""P4 SegNeXt legacy inference adapter with lossless segmentation-logit archival."""
import importlib.util
import types
import mmcv.utils.ext_loader as ext
from paaeval import clickability,native_capture,trajectory
native=ext.load_ext
missing=[]
def lazy(name,funcs):
    try:return native(name,funcs)
    except ModuleNotFoundError as error:
        if error.name!="mmcv."+name:raise
        stub=types.SimpleNamespace()
        for f in funcs:
            def unavailable(*args,_op=f,**kwargs):
                raise RuntimeError("Unimplemented MMCV optional op called: "+_op)
            setattr(stub,f,unavailable);missing.append(f)
        return stub
try:
    found=importlib.util.find_spec("mmcv._ext")
except ImportError:found=None
if not found:ext.load_ext=lazy
trajectory.SAM=native_capture.CaptureSAM
trajectory.ISegm=native_capture.CaptureISegm
trajectory.FrameOutput=native_capture.CaptureFrame
clickability.run()
print("Imported optional API symbols without execution:",len(set(missing)),flush=True)

