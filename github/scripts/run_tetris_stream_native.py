"""Run the frozen held-out TETRIS manifest without batching full-image masks."""
from paaeval import trajectory,models,native_capture,stream_native,common
from paaeval.optional import enable_optional
import os,types,zipfile
from pathlib import Path
from paaeval.tetris_shards import VirtualTetris
if __name__=="__main__":
    enable_optional()
    if os.environ.get("PAA_TETRIS_VIRTUAL","1")=="1":
        def zip_or_shards(p,*a,**kw):
            if Path(p).resolve()==(common.INPUT/"tetris_subset.zip").resolve():
                return VirtualTetris()
            return zipfile.ZipFile(p,*a,**kw)
        trajectory.zipfile=types.SimpleNamespace(ZipFile=zip_or_shards)
    for m in models.MODEL_INFO.values():
        m["capture_mode"]=native_capture.FORMAT
        m["capture_source_sha256"]=common.sha(native_capture.__file__)
        m["stream_source_sha256"]=common.sha(stream_native.__file__)
        m["keep_mask_spool_until_reconciled"]=True
    trajectory.SAM=native_capture.CaptureSAM
    trajectory.ISegm=native_capture.CaptureISegm
    trajectory.FrameOutput=stream_native.StreamingFrame
    trajectory.do_sam=stream_native.sam_serial
    trajectory.run()
