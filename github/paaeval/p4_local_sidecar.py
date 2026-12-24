"""Local two-process compatibility broker for the authorized P4 benchmark.

Only structured numeric arrays use anonymous pipes. No network, pickle,
arbitrary commands, third-party I/O or benchmark fallback scores are used.
"""
from __future__ import annotations
import contextlib,hashlib,importlib.util,io,os,struct,subprocess,sys,types
from pathlib import Path
import numpy as np
from .common import ROOT,sha
MAX=64*1024*1024
P4_SHA="487beaddd351cd7045170234b0e719e111e80f73ab7055c523fde70b21f96960"
ALLOWED=frozenset(("opcode","image","target","error","prob","native","ready"))

def put(out,**arrays):
    if not arrays or set(arrays)-ALLOWED:raise ValueError("Unknown IPC payload")
    p=io.BytesIO();np.savez(p,**arrays)
    buf=p.getbuffer()
    if len(buf)>MAX:raise ValueError("Refusing unexpectedly large local array frame")
    for data in (memoryview(struct.pack("<Q",len(buf))),buf):
        at=0
        while at<len(data):
            written=out.write(data[at:])
            if not written:raise EOFError("Local P4 array output pipe closed")
            at+=written
    out.flush()

def _exact(stream,n):
    d=bytearray(n);v=memoryview(d);where=0
    while where<n:
        got=stream.readinto(v[where:])
        if not got:raise EOFError("P4 worker pipe closed mid-frame")
        where+=got
    return d

def get(stream,allow_eof=False):
    first=stream.read(8)
    if not first and allow_eof:return None
    if len(first)!=8:
        if not first:raise EOFError("P4 worker has no output; see its private stderr")
        first+=bytes(_exact(stream,8-len(first)))
    n=struct.unpack("<Q",first)[0]
    if not 0<n<=MAX:raise ValueError("Invalid local P4 array size")
    blob=_exact(stream,n)
    import zipfile
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if len(z.infolist())>len(ALLOWED) or sum(f.file_size for f in z.infolist())>MAX:
            raise ValueError("Unexpected array frame expansion")
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        if set(z.files)-ALLOWED:raise ValueError("Unknown array fields")
        return {f:z[f] for f in z.files}

def _optional_ext_guard():
    import mmcv.utils.ext_loader as ext
    base=ext.load_ext
    try:found=importlib.util.find_spec("mmcv._ext")
    except ImportError:found=None
    if found:return
    def lazy(name,funcs):
        try:return base(name,funcs)
        except ModuleNotFoundError as e:
            if e.name!="mmcv."+name:raise
            m=types.SimpleNamespace()
            for f in funcs:
                def unavailable(*a,_op=f,**k):raise RuntimeError("Actually required missing MMCV op: "+_op)
                setattr(m,f,unavailable)
            return m
    ext.load_ext=lazy

class LocalPolicy:
    def __init__(self,device,observer):
        local_env=os.environ.get("PAA_P4_CHILDPATH")
        if not local_env:raise RuntimeError("Supply the isolated, verified P4 MMO/MMCV2 Python path")
        log_name=os.environ.get("PAA_P4_CHILD_LOG","logs/p4_policy_sidecar_local.log")
        log_path=(ROOT/log_name).resolve()
        if ROOT.resolve() not in log_path.parents:raise ValueError("Sidecar log must remain inside this workspace")
        log_path.parent.mkdir(exist_ok=True)
        env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),local_env)),PYTHONDONTWRITEBYTECODE="1",
                 OMP_NUM_THREADS=os.environ.get("PAA_P4_POLICY_THREADS","1"))
        self.log=log_path.open("ab",buffering=0)
        self.prev=None;self.observer=observer
        self.p=subprocess.Popen([sys.executable,"-m","paaeval.p4_local_sidecar","--worker",device,"raw" if observer else "map"],
                 cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,bufsize=0)
        try:
            q=get(self.p.stdout)
            if int(q["ready"][0])!=1:raise RuntimeError("P4 process did not initialize")
        except BaseException:
            self.close()
            raise
    def __call__(self,img,target,error):
        if self.prev is None or self.prev[0] is not img or self.prev[1] is not target:
            put(self.p.stdin,opcode=np.array([1],np.int8),image=np.ascontiguousarray(img),target=np.ascontiguousarray(target))
            if int(get(self.p.stdout)["ready"][0])!=1:raise ValueError("P4 frame was not accepted")
            self.prev=img,target
        put(self.p.stdin,opcode=np.array([2],np.int8),error=np.ascontiguousarray(error))
        q=get(self.p.stdout);out=q["prob"]
        if out.shape!=error.shape or not np.isfinite(out).all():raise ValueError("Wrong P4 probability shape")
        if self.observer is not None:
            import torch
            self.observer(torch.from_numpy(q["native"]))
        return out
    def close(self):
        if self.p.stdin is not None:self.p.stdin.close()
        if self.p.stdout is not None:self.p.stdout.close()
        try:self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.terminate();self.p.wait(timeout=10)
        self.log.close()

def worker(device,archive_logits):
    pipe=sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        torch.set_num_threads(max(1,int(os.environ.get("PAA_P4_POLICY_THREADS","1"))))
        torch.set_num_interop_threads(1)
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("No actual CUDA for optional policy")
        _optional_ext_guard()
        import mmcv
        print("RClicks P4 sidecar actual MMCV",mmcv.__version__, "device",device, file=sys.stderr,flush=True)
        from .clickability import make,FILE
        if sha(ROOT/FILE)!=P4_SHA:raise ValueError("Not the pinned published RClicks weights")
        old={}
        def capture(t):old["raw"]=t.detach().cpu().contiguous().numpy()
        f=make(device,capture if archive_logits else None)
        image=target=None
        put(pipe,ready=np.array([1],np.int8))
        with torch.inference_mode():
            while q:=get(sys.stdin.buffer,allow_eof=True):
                opcode=int(q["opcode"][0])
                if opcode==1:
                    image=q["image"];target=q["target"]
                    if image.dtype!=np.uint8 or image.shape!=(*target.shape,3) or target.dtype!=np.bool_:
                        raise ValueError("Malformed immutable public-input image and reference mask")
                    put(pipe,ready=np.array([1],np.int8))
                elif opcode==2:
                    err=q["error"]
                    if image is None or err.dtype!=np.bool_ or err.shape!=target.shape:
                        raise ValueError("No corresponding correct signed previous-mask error")
                    pr=f(image,target,err)
                    if archive_logits:put(pipe,prob=pr,native=old.pop("raw"))
                    else:put(pipe,prob=pr)
                else:raise ValueError("Unknown sidecar opcode")
if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":raise SystemExit("Use a locally verified authorized optional worker")
    worker(sys.argv[2],sys.argv[3]=="raw")
