"""Lossless modular predictor for new native tensors, compatible with v1 readers here."""
from __future__ import annotations
import hashlib,zlib
import numpy as np
BASE="byte_shuffle_aos_to_soa_then_zlib"
ROW="uint_vertical_delta_then_byte_shuffle_zlib"
def _bytes(x):
    return x.view(np.uint8).reshape(-1,x.dtype.itemsize).T.copy().tobytes()
def pack(a,level=4):
    a=np.ascontiguousarray(a)
    v=zlib.compress(_bytes(a),level)
    result=dict(encoder=BASE,compressed=v)
    if a.ndim>=2 and a.shape[-2]>1 and a.dtype.itemsize in (1,2,4,8):
        order=a.dtype.byteorder
        if order not in ("<",">"):order="<" if np.little_endian else ">"
        y=a.view(np.dtype(order+"u"+str(a.dtype.itemsize)))
        b=y.copy()
        np.subtract(y[...,1:,:],y[...,:-1,:],out=b[...,1:,:])
        c=zlib.compress(_bytes(b),level)
        if len(c)+32<len(v):result=dict(encoder=ROW,compressed=c)
    return result
def unpack(encoded,shape,dtype,encoder):
    dt=np.dtype(dtype)
    n=int(np.prod(shape,dtype=np.int64))
    u=np.frombuffer(zlib.decompress(encoded),np.uint8)
    if u.size!=n*dt.itemsize:raise ValueError("Native tensor decompression length mismatch")
    a=u.reshape(dt.itemsize,-1).T.copy().view(dt).reshape(shape)
    if encoder==BASE:return a
    if encoder==ROW:
        order=dt.byteorder
        if order not in ("<",">"):order="<" if np.little_endian else ">"
        kind=np.dtype(order+"u"+str(dt.itemsize))
        w=a.view(kind)
        if a.ndim<2 or a.shape[-2]<2:raise ValueError("Invalid original shape for a vertical predictor")
        # NumPy ufunc accumulation can choose native output even for a big-
        # endian input. Accumulate the integer values first and explicitly
        # recover the recorded byte order before viewing the original dtype.
        v=np.add.accumulate(w,axis=-2,dtype=np.dtype("u"+str(dt.itemsize)))
        return v.astype(kind,copy=False).view(dt)
    raise ValueError(f"Unrecognized native format: {encoder}")
def checked(encoded,meta):
    result=unpack(encoded,meta["shape"],meta["dtype"],meta.get("encoder",BASE))
    h=hashlib.sha256(result.tobytes(order="C")).hexdigest()
    if h!=meta["native_sha256"]:raise ValueError("Native tensor SHA-256 mismatch")
    return result
