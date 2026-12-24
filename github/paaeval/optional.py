"""Optional extra checkpoint and optional held-out TETRIS adapters.
No monkeypatches to the saved primary source or existing run files.
"""
from __future__ import annotations
import argparse,copy,sys
import numpy as np
import torch
from . import common,models,trajectory
MODEL_LARGE={
 "family":"SAM 2.1","pin":"7ca4132850350806b09800d538cce2fa4cd5e6db","threshold":0.0,
 "train":"SA-V and licensed/internal training data per model card; exhaustive overlap not auditable"}
LARGE_HASH={
 "weights/sam2-large/config.json":"00446988cf4d617118d2d347eabe2c46aebed744628facdd540508be30b69ec3",
 "weights/sam2-large/model.safetensors":"dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230",
 "weights/sam2-large/preprocessor_config.json":"6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d",
}
def enable_optional():
    # Owner withdrew SAM Large for storage reasons. Do not register it for execution.
    common.ARCHIVES["tetris"]="tetris_subset.zip"
    import paaeval.timing as ti
    ti.ARCHIVES=common.ARCHIVES
def do():
    enable_optional()
    trajectory.run()
if __name__=="__main__":do()

