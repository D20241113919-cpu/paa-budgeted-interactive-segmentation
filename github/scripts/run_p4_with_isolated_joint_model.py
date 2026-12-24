"""Keep joint model MMCV1 separate from the fixed official P4 MMCV2 worker.

This launcher supports old joint models without importing P4's dependency stack
in their inference process. Test one real path after private archive capacity
is available; it must not be counted as a formal result without a sealed frame.
"""
import os,shutil,sys
from pathlib import Path
from paaeval import clickability,common,native_capture,trajectory
from paaeval.p4_local_sidecar import LocalPolicy
from scripts.run_p4_full_native_policy import CaptureP4,record
if __name__=="__main__":
    if "--model" not in sys.argv:raise ValueError("Specify the frozen SimpleClick or RITM model")
    m=sys.argv[sys.argv.index("--model")+1]
    if m not in ("simpleclick","ritm"):raise ValueError("P4 isolated joint launcher only supports the two core joint models")
    reserve=int(os.environ.get("PAA_NATIVE_MIN_FREE_BYTES","3700000000"))
    if shutil.disk_usage(common.ROOT).free<reserve:
        raise RuntimeError("No joint P4 inference started: measured private-space floor has not cleared.")
    os.environ["PAA_NATIVE_MIN_FREE_BYTES"]=str(reserve)
    trajectory.ISegm=native_capture.CaptureISegm
    trajectory.FrameOutput=CaptureP4
    clickability.run(record,policy_factory=LocalPolicy)
