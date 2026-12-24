"""Describe locked two-SAM commissioning outputs; never fit or reschedule."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
from paaeval.common import atomic_json, sha, ROUNDS

METRICS = (
    ('gap_rmse', lambda z: z['rmse_gaps'][0]),
    ('selection_regret', lambda z: z['regret']),
    ('wrong_choice_rate', lambda z: z['wrong_rate']),
    ('practically_wrong_rate', lambda z: z['practical_wrong_rate']),
)

def relation(v, w, tolerance=1e-9):
    if abs(v-w) <= tolerance:
        return 'equal'
    return 'lower' if v < w else 'higher'

def measure(src, output):
    data=json.loads(src.read_text())
    assert len(data)==150
    assert len({(r['target'],r['clicks'],r['cap_kind'],r['cap']) for r in data})==len(data)
    assert {r['clicks'] for r in data}==set(ROUNDS)
    assert all(set(r['models'])=={'sam2-small','sam2-tiny'} for r in data)
    result={}
    for regime in ('trajectories','seconds'):
        rows=[r for r in data if r['cap_kind']==regime]
        assert len(rows)==75
        by_cap=defaultdict(Counter)
        by_endpoint=defaultdict(lambda:{metric:Counter() for metric,_ in METRICS})
        by_group={metric:Counter() for metric,_ in METRICS}
        statuses=Counter()
        over=Counter()
        disagreement=Counter()
        for r in rows:
            prop=r['methods']['pilot_model_selection']['metrics']
            wide=r['methods']['wide']['metrics']
            s='both_planning_feasible' if 'rmse_gaps' in prop and 'rmse_gaps' in wide else (
                'pilot_planning_infeasible' if 'rmse_gaps' not in prop and 'rmse_gaps' in wide else 'other_planning_infeasible')
            statuses[s]+=1
            if regime=='trajectories':
                by_cap[str(r['cap'])][s]+=1
            if regime=='seconds':
                over['replayed']+=1
                for name,arm in [('pilot',prop),('wide',wide)]:
                    v=arm.get('time_budget_overrun_rate')
                    over[f'{name}_any_overrun']+=v is not None and v > 0.
            if s!='both_planning_feasible':
                continue
            signed={}
            for metric,fn in METRICS:
                status=relation(fn(prop),fn(wide))
                by_group[metric][status]+=1
                by_endpoint[str(r['clicks'])][metric][status]+=1
                signed[metric]=status
            disagreement[f"gap_rmse_{signed['gap_rmse']}__regret_{signed['selection_regret']}"]+=1
        result[regime]=dict(statuses=dict(statuses),prior_cap_feasibility=dict(by_cap),metric_directions=by_group,
                           per_endpoint_descriptive_directions=dict(by_endpoint),trace_feasibility=dict(over),
                           rmse_regret_cross=disagreement)
    record=dict(
        immutable_source_SHA256=sha(src),
        scope='Retrospective commissioning replay of existing observed two-SAM CPU timing traces; not primary inference or physically executed deadlines.',
        definitions=dict(gap_rmse='root mean squared estimation error of the paired checkpoint gap',
                         selection_regret='mean-IoU loss from selecting a non-optimal checkpoint on the frozen finite panel',
                         wrong_choice_rate='fraction of draws with regret greater than numerical tie tolerance',
                         practically_wrong_rate='fraction of draws where regret is strictly greater than 0.01 IoU',
                         resource='planning feasibility and measured-trace overrun are distinct; outcome estimates do not certify deadline completion'),
        denominator='75 correlated held-out domain × endpoint × budget configurations per regime, not independent tests or evidence votes; 4,000 paired bounded draws per feasible plan.',
        candidate_count=2,
        near_tie_weighting='The pilot selection and paired-variance plans have a single contrast and thus coincide in this commissioning replay.',
        interpretation='Directional summaries preserve every feasible row and every infeasible row. No alternative planning rule was fitted, no p-value is calculated, and no cross-device allocation claim is made.',
        results=result)
    assert all(r['methods']['wide']['metrics']['draws']==4000 for r in data)
    assert result['trajectories']['statuses']=={'both_planning_feasible':25,'pilot_planning_infeasible':50}
    assert result['seconds']['metric_directions']['gap_rmse']=={'lower':32,'higher':43}
    assert result['seconds']['metric_directions']['selection_regret']=={'lower':34,'higher':29,'equal':12}
    atomic_json(output,record)
    for k,x in result.items():
        print(k, x['statuses'], dict(x['metric_directions']), dict(x['rmse_regret_cross']), sha(output),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    measure(a.source,a.output)
