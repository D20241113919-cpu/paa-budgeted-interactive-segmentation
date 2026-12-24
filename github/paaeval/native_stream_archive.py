"""Standard lossless native blob encoding with disk-backed full mask spooling."""
from __future__ import annotations
import sys
from pathlib import Path
from . import common,models,native_capture,stream_native,trajectory

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--verify':
        import json
        print(json.dumps(native_capture.check(Path(sys.argv[2]))))
    else:
        trajectory.SAM=native_capture.CaptureSAM
        trajectory.ISegm=native_capture.CaptureISegm
        trajectory.FrameOutput=stream_native.StreamingFrame
        for v in models.MODEL_INFO.values():
            v['capture_mode']=native_capture.FORMAT
            v['capture_source_sha256']=common.sha(Path(__file__))
        trajectory.run()
