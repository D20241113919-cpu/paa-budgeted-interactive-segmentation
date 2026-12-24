"""Bounded bit-exact storage test on existing native logits; never rewrite data."""
from __future__ import annotations
import argparse,collections,ctypes as ct,ctypes.util,hashlib,json,time,zipfile
from pathlib import Path
import numpy as np
from paaeval.common import atomic_json,sha
from paaeval.native_codec import checked,pack

U=ct.c_size_t
class Zstd:
    def __init__(self):
        soname=ctypes.util.find_library('zstd')
        if not soname:raise RuntimeError('Local libzstd unavailable')
        lib=ct.CDLL(soname)
        for name,types,ret in [
            ('ZSTD_compressBound',[U],U),('ZSTD_compress',[ct.c_void_p,U,ct.c_void_p,U,ct.c_int],U),
            ('ZSTD_decompress',[ct.c_void_p,U,ct.c_void_p,U],U),('ZSTD_isError',[U],ct.c_uint),
            ('ZSTD_versionString',[],ct.c_char_p)]:
            v=getattr(lib,name);v.argtypes=types;v.restype=ret
        self.lib=lib;self.version=lib.ZSTD_versionString().decode()
    def compress(self,b,level):
        out=ct.create_string_buffer(self.lib.ZSTD_compressBound(len(b)))
        n=self.lib.ZSTD_compress(out,len(out),b,len(b),level)
        if self.lib.ZSTD_isError(n):raise ValueError('Zstd error')
        return out.raw[:n]
    def decompress(self,e,size):
        out=ct.create_string_buffer(size)
        n=self.lib.ZSTD_decompress(out,size,e,len(e))
        if self.lib.ZSTD_isError(n) or n!=size:raise ValueError('Zstd expanded wrong size')
        return out.raw

def transform(x,mode):
    z=x
    if mode=='vertical_delta_uint':
        order=x.dtype.byteorder
        if order not in ('<','>'):order='<' if np.little_endian else '>'
        y=x.view(np.dtype(order+f'u{x.dtype.itemsize}'))
        z=y.copy();np.subtract(y[...,1:,:],y[...,:-1,:],out=z[...,1:,:])
    return z.view(np.uint8).reshape(-1,x.dtype.itemsize).T.copy().tobytes()
def untransform(b,t,mode):
    d=t.dtype; x=np.frombuffer(b,np.uint8).reshape(d.itemsize,-1).T.copy().view(d).reshape(t.shape)
    if mode=='vertical_delta_uint':
        endian=d.byteorder
        if endian not in ('<','>'):endian='<' if np.little_endian else '>'
        kind=np.dtype(endian+f'u{d.itemsize}')
        x=np.add.accumulate(x.view(kind),axis=-2,dtype=np.dtype(f'u{d.itemsize}')).astype(kind,copy=False).view(d)
    return x

def sample(z,limit):
    events=json.loads(z.read('native_logits/index.json'))
    unique={}
    for e in events:
        for v in e['tensors']:
            if v['raw_bytes']>=64_000 and 4<=np.dtype(v['dtype']).itemsize<=8:
                unique.setdefault(v['entry'],v)
    a=list(unique.values())
    if len(a)<=limit:return a
    return [a[i] for i in np.linspace(0,len(a)-1,limit,dtype=int)]

def measure(p,lib,limit,level):
    out=[];counts=collections.Counter();t0=time.perf_counter()
    with zipfile.ZipFile(p) as z:
        tested=sample(z,limit)
        for t in tested:
            blob=z.read(t['entry']);x=checked(blob,t)
            options={'zlib_pretested_byte_or_delta':len(pack(x)['compressed'])}
            timings={}
            spatial=(['vertical_delta_uint'] if x.ndim>=2 and x.shape[-2]>1 and x.dtype.itemsize in (1,2,4,8) else [])
            for mode in ['byte_planes']+spatial:
                b=transform(x,mode);started=time.perf_counter()
                enc=lib.compress(b,level);timings[mode]=time.perf_counter()-started
                got=untransform(lib.decompress(enc,len(b)),x,mode)
                assert hashlib.sha256(got.tobytes()).hexdigest()==t['native_sha256']
                options['zstd_'+mode]=len(enc)+24 # planned independent format header/manifest allowance
            best=min(options,key=options.get);counts[best]+=1
            out.append(dict(native_sha256=t['native_sha256'],original_nbytes=x.nbytes,stored_zlib_bytes=len(blob),
                            selected=best,selected_bytes=options[best],independent_zlib_reference=options['zlib_pretested_byte_or_delta'],
                            tested_sizes=options,encoding_s=timings))
    return dict(archive_sha256=sha(p),archive_name=p.name,tested=len(out),selected_encoding_counts=dict(counts),
                storage_sums={a:sum(r[a] for r in out) for a in ('original_nbytes','stored_zlib_bytes','selected_bytes','independent_zlib_reference')},
                all_candidate_options_bitroundtripped=True,elapsed_s=time.perf_counter()-t0,measurements=out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archives',type=Path,nargs='+');p.add_argument('--level',type=int,default=5)
    p.add_argument('--max-candidates',type=int,default=12);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();z=Zstd(); rows=[]
    for f in a.archives:
        r=measure(f,z,a.max_candidates,a.level); rows.append(r)
        atomic_json(a.output,dict(scope='Engineering-only calibration using evenly spaced existing exact native tensor indexes; not a forecast of whole-model storage, and no archive has been changed.',zstd_version=z.version,level=a.level,archives=rows))
        print(f.name,r['tested'],r['selected_encoding_counts'],r['storage_sums'],flush=True)
