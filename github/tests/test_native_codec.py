import hashlib,unittest
import numpy as np
from paaeval.native_codec import BASE,ROW,pack,checked
class NativeCodec(unittest.TestCase):
    def test_preserves_every_original_bit_and_endian(self):
        rng=np.random.default_rng(6)
        for dt in ("<f4",">f4","<i8",">u2"):
            for shape in ((1,3,67,57),(2,2),(1,9)):
                v=rng.integers(0,90,size=shape).astype(dt)
                raw=np.ascontiguousarray(v).tobytes()
                p=pack(v)
                out=checked(p["compressed"],dict(encoder=p["encoder"],shape=shape,dtype=v.dtype.str,native_sha256=hashlib.sha256(raw).hexdigest()))
                self.assertEqual(out.tobytes(),raw)
    def test_real_vertical_structure_can_select_predictor(self):
        rng=np.random.default_rng(45)
        v=np.broadcast_to(rng.integers(0,2**31,size=133,dtype=np.uint32)[None,:],(143,133)).copy()
        v+=np.arange(143,dtype=np.uint32)[:,None]
        p=pack(v)
        self.assertEqual(p["encoder"],ROW)
