"""Allow MMSEG to import unused optional custom GPU ops with mmcv-lite.

This adapter does NOT implement or emulate a missing op. Any actual use
raises a hard error and invalidates the run; native PyTorch SegNeXt inference
remains unchanged. Prefer a real matched MMCV build where installed.
"""
import importlib.util
import types
import mmcv.utils.ext_loader as ext
from paaeval import clickability
native=ext.load_ext
missing=[]
def lazy(name,funcs):
    try:
        return native(name,funcs)
    except ModuleNotFoundError as error:
        if error.name!="mmcv."+name:
            raise
        stub=types.SimpleNamespace()
        for f in funcs:
            def unavailable(*args,_op=f,**kwargs):
                raise RuntimeError("Required real MMCV op does not exist: "+_op)
            setattr(stub,f,unavailable)
            missing.append(f)
        return stub
try:
    found=importlib.util.find_spec("mmcv._ext")
except ImportError:
    found=None
if not found:
    ext.load_ext=lazy
print("Using mmcv-lite with unused native imports tracked:",not bool(found),flush=True)
clickability.run()
print("Optional ops that were requested for import but have no execution implementation:",len(set(missing)),flush=True)

