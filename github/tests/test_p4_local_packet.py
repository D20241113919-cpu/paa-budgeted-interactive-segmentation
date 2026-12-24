import io,unittest
import numpy as np
from paaeval.p4_local_sidecar import put,get
class LocalPacket(unittest.TestCase):
    def test_exact_public_array_fixture_without_pickle(self):
        x=np.random.default_rng(4).random((2,3),dtype=np.float32)
        out=io.BytesIO()
        put(out,prob=x,native=x.view(np.uint32))
        out.seek(0)
        p=get(out)
        self.assertEqual(p["prob"].tobytes(),p["native"].tobytes())
        self.assertIsNone(get(out,allow_eof=True))
        with self.assertRaises(ValueError):put(io.BytesIO(),bad=np.zeros((3,)))
    def test_eof_is_not_default_value(self):
        with self.assertRaises(EOFError):get(io.BytesIO(b"\xff"))
