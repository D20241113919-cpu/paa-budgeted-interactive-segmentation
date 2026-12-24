import hashlib,json,os,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
try:
    import torch
except ImportError as e:
    raise unittest.SkipTest("PyTorch-native archive round-trip is part of the raw-reconstruction environment.") from e
from paaeval.native_capture import check, STATE, tensor
from paaeval.stream_native import StreamingFrame

class StreamArchive(unittest.TestCase):
    def test_real_lossless_format(self):
        with tempfile.TemporaryDirectory() as dest, patch.dict(os.environ,{"PAA_NATIVE_LOGITS_SCRATCH":dest,"PAA_NATIVE_MIN_FREE_BYTES":"1000000"}):
            f=StreamingFrame({"shape":[72,51]}, {})
            pred=np.random.default_rng(6).integers(2,size=(72,51)).astype(bool)
            n=pred.copy()
            n[0,0]^=True
            pending=STATE["pending"]
            self.assertFalse(pending)
            tensor(pending,"unit",torch.randn(3,2,12),"native_proposals")
            STATE["histories"]=[[[2,4,1]]]
            f.decode({"test":True})
            self.assertEqual(f.mask_ref(pred)[0],0)
            self.assertEqual(f.mask_ref(n)[0],1)
            self.assertEqual(f.mask_ref(pred)[0],0)
            x=Path(dest)/"test.zip"
            f.save(x)
            with zipfile.ZipFile(x) as z:
                self.assertEqual(z.read("mask_packbits.bin"),np.packbits(pred).tobytes()+np.packbits(n).tobytes())
                self.assertEqual(json.loads(z.read("metrics.json"))["mask_count"],2)
            self.assertEqual(check(x)["tensors"],1)
            self.assertTrue(f.mask_spool_path.exists())
