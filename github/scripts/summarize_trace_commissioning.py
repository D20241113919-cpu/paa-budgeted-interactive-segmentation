"""State exact outcomes from the complete two-SAM 30-photo CPU timing trace."""
import argparse,collections,json
from pathlib import Path
from paaeval.common import atomic_json,sha,ROUNDS

def run(src,out):
    q=json.loads(src.read_text())
    assert len(q)==150 and len([x for x in q if x['cap_kind']=='seconds'])==75
    assert {p["clicks"] for p in q}==set(ROUNDS) and all(sorted(p["models"])==["sam2-small","sam2-tiny"] for p in q)
    summary={}
    for cap in ("trajectories","seconds"):
        rows=[p for p in q if p["cap_kind"]==cap]
        res=collections.Counter()
        by=collections.defaultdict(lambda:collections.Counter())
        for x in rows:
            m=x["methods"]["pilot_model_selection"]["metrics"];w=x["methods"]["wide"]["metrics"]
            if "rmse_gaps" not in m or "rmse_gaps" not in w:
                key="pilot_or_wide_infeasible"
            else:
                base=float(m["rmse_gaps"][0])-float(w["rmse_gaps"][0])
                key="pilot_smaller_gap_rmse" if base<-1e-9 else "pilot_larger_gap_rmse" if base>1e-9 else "effectively_tied"
            res[key]+=1;by[x["target"]][key]+=1
        general={}
        for n in rows[0]["methods"]:
            outcomes=[x["methods"][n]["metrics"] for x in rows]
            over=[a["time_budget_overrun_rate"] for a in outcomes if a.get("time_budget_overrun_rate") is not None]
            general[n]={"feasible_comparisons":sum("rmse_gaps" in v for v in outcomes),"total_comparisons":len(rows),
                        "contexts_showing_nonzero_overrun":sum(v>0 for v in over),
                        "mean_overrun_rate_among_replayed_contexts":sum(over)/len(over) if over else None}
        summary[cap]={"pilot_vs_wide_paired_rmse_directions":dict(res),"directions_by_target":dict(by),"methods":general}
    atomic_json(out,{"input_SHA256":sha(src),"scope":"30-photo same CPU timing panel, two SAM checkpoints, P1, two real starts/repeats per photo; resources charged, frozen source families excluded. Retrospective replay using actual component times, not the full model grid or physical runtime trials.",
      "contexts":"Five held-out domains × five endpoints × three caps within each resource regime. Domain/click/cap cells share underlying photos and are not independent.",
      "near_tie_method_scope":"Two models yield one pair, so the weighted choice objective and equal pair-variance objective coincide. This is not an empirical test of weighting across multiple pairs.",
      "results":summary})
    print(json.dumps({c:d["pilot_vs_wide_paired_rmse_directions"] for c,d in summary.items()}))
def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("result",type=Path);a=p.parse_args();run(a.source,a.result)
if __name__=="__main__":main()
