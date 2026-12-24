"""Constructed structural fixtures; no measurements, models, or results."""
from copy import deepcopy
import unittest

from paaeval.common import ROUNDS
from paaeval.matched_cpu_profile_gate import (
    BASE_STAGES, CACHE, EXPECTED_INPUT, MANIFEST_SHA256, MODEL_WEIGHTS, check_profile,
)

def fixture(model, observed):
    n = 30
    registry = [{"dataset":"fixture", "id":str(i), "stratum":"software-verification",
                 "points":[[0,0],[1,1]]} for i in range(n)]
    digest_key, weight_path = MODEL_WEIGHTS[model]
    header={"model":model,"device":"cpu","policy":"P1","reps":2,"threads":3,
            "manifest_sha256":MANIFEST_SHA256, "gpu":None,
            "predictor":{digest_key:EXPECTED_INPUT[weight_path]},
            **{key:"fixture—not an experiment" for key in
                ("python","torch","machine","os","scipy","pillow","dtype")}}
    sources=[]
    sam=model.startswith("sam2-")
    for r in registry[:observed]:
        series=[]
        for cache in CACHE:
            for rep in range(2):
                for start in range(2):
                    vals=[]
                    for horizon in ROUNDS:
                        vals.append({**dict.fromkeys(BASE_STAGES,0.005*horizon),
                           "k":horizon,"iou":0.1,"actual_clicks":horizon,
                           "internal_calls":horizon,"peak_gpu_memory_bytes":None,
                           "image_encoder_s":0.001 if sam else None,
                           "prompt_decoder_s":0.001*horizon if sam else None,
                           "joint_predictor_s":None if sam else 0.002*horizon})
                    series.append({"scope":"profile","condition":cache,"rep":rep,
                                   "policy":"P1","start":start,"steps":vals})
        sources.append({"dataset":r["dataset"],"id":r["id"],"stratum":r["stratum"],
                        "starts":r["points"],"records":series})
    return registry, {"meta":header,"rows":sources}

class MeasuredGateTest(unittest.TestCase):
    def test_requires_all_distinct_matches(self):
        r,q=fixture("simpleclick",30)
        c=check_profile(q,r,"simpleclick")
        self.assertTrue(c["complete"])
        self.assertEqual(c["measured_horizons"],1200)
        q["rows"].pop()
        self.assertFalse(check_profile(q,r,"simpleclick")["complete"])
        q["rows"].append(q["rows"][0])
        with self.assertRaisesRegex(ValueError,"repeated or nonregistered"):
            check_profile(q,r,"simpleclick")

    def test_stage_and_cache_controls(self):
        r,q=fixture("sam2-tiny",1)
        partial=check_profile(q,r,"sam2-tiny")
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["measured_horizons"],40)
        q0=deepcopy(q)
        q0["rows"][0]["records"][0]["steps"][1]["joint_predictor_s"]=0.1
        with self.assertRaisesRegex(ValueError,"fabricated stage"):
            check_profile(q0,r,"sam2-tiny")
        q0=deepcopy(q)
        q0["rows"][0]["records"][0]["steps"][-1]["iou"]=0.2
        with self.assertRaisesRegex(ValueError,"disagree"):
            check_profile(q0,r,"sam2-tiny")
        q0=deepcopy(q)
        q0["rows"][0]["records"].pop()
        with self.assertRaisesRegex(ValueError,"partially timed"):
            check_profile(q0,r,"sam2-tiny")
