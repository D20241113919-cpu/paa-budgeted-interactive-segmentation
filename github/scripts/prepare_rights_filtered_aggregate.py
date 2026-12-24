"""Prepare local aggregate results for a later rights review. Never publishes."""
from __future__ import annotations
import argparse,collections,json,zipfile
from pathlib import Path
from paaeval.common import sha,atomic_json

PRIMARY={'sam2-tiny','sam2-small','simpleclick','ritm'}
EXPECTED_DOMAINS={'original_coco','reserved_coco','davis','berkeley','grabcut'}
METRICS={'rmse_iou','rmse_gaps','draws','regret','wrong_rate','practical_wrong_rate','choice_counts','mean_actual_cost',
         'time_budget_overrun_rate','predicted_consumption','allocations','reason','pilot_cost','budget'}
PLAN={'mode','allocations','budget','predicted_consumption','objective','pilot_cost','budget_kind','sampling','reason'}
RELEASE_INPUT_TABLES=('run_coverage.json','round_descriptives.json','budget_comparisons.json','full_panel_diagnostics.json')

def _select(d,keys):return {k:d[k] for k in keys if k in d}
def aggregate_budget(row):
    r=_select(row,('target','model_set','policy','clicks','budget','pilot_trajectories','reference_iou','wide_minus_deep_CI'))
    r['number_of_source_groups']=len(row['pilot_source_strata'])
    r['results']={}
    for m,v in row['results'].items():
        q=dict(metrics=_select(v['metrics'],METRICS),recipe=_select(v['recipe'],PLAN))
        if 'minus_baseline_CI' in v:q['minus_baseline_CI']=v['minus_baseline_CI']
        r['results'][m]=q
    return r

def aggregate_diagnostics(obj):
    records={}
    group_keys={
        'variance':{'target','model_set','policy','round','components','descriptive_component_share'},
        'policy_comparisons':{'target','model_set','round','from_policy','to_policy','rankings','best_set','paired_gaps'},
        'proposed_and_baseline_allocations':{'target','model_set','policy','round','cap','method','image_count','target_trajectory_count','charged_pilot_trajectory_count','status'},
        'wide_vs_deep':{'target','model_set','policy','round','cap','wide_minus_deep_pair_rms_rmse','wide_minus_deep_wrong_rate','wide_minus_deep_selection_regret','pointwise_95pct'},
    }
    for name,keys in group_keys.items():
        records[name]=[_select(x,keys) for x in obj[name]]
    records['scope']=obj['scope'];records['variance_share_note']=obj['variance_share_note']
    return records

def validate_for_staging(source):
    r=source/'completed_panel_analysis_receipt.json'
    if not r.is_file():raise ValueError('Only complete matched results may enter the aggregate candidate.')
    receipt=json.loads(r.read_text())
    if set(receipt['fully_matched_models'])!=PRIMARY or set(receipt['analyzed_domains'])!=EXPECTED_DOMAINS:
        raise ValueError('Full declared four checkpoint / five cohort receipt required.')
    for n in RELEASE_INPUT_TABLES:
        if not (source/n).is_file() or sha(source/n)!=receipt['tables'].get(n):
            raise ValueError('Missing or corrupted traceable source table: '+n)
    return receipt,sha(r)

def make(source,out):
    receipt,proof=validate_for_staging(source)
    coverage=json.loads((source/'run_coverage.json').read_text())['coverage']
    if set(coverage)!=PRIMARY:raise ValueError('Unexpected extra model(s) in the primary coverage')
    for d in coverage.values():
        if set(d)!=EXPECTED_DOMAINS or any(x['images']!=x['expected_images'] for x in d.values()):
            raise ValueError('Incomplete documented coverage is not a release result')
    rows=json.loads((source/'round_descriptives.json').read_text())
    budgets=json.loads((source/'budget_comparisons.json').read_text())
    diag=json.loads((source/'full_panel_diagnostics.json').read_text())
    if len(rows)!=150 or len(budgets)!=450:raise ValueError('Expected registered comparison and horizon counts')
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'run_coverage.json',dict(aggregate_model_domain_coverage=coverage,
        manifest_SHA256=receipt['manifest_SHA256'],private_source_receipt_sha256=proof,
        scope='Aggregate verification only. Full owner-private raw archive and cryptographic per-image ledger are separate.'))
    atomic_json(out/'round_descriptives.json',[
        _select(x,('target','model_set','policy','round','means','model_pairs','variance_components','stratum_count')) for x in rows])
    atomic_json(out/'budget_comparisons.json',[aggregate_budget(x) for x in budgets])
    atomic_json(out/'full_panel_diagnostics.json',aggregate_diagnostics(diag))
    meta=_select(receipt,('manifest_SHA256','fully_matched_models','analyzed_domains','walkthrough_draws','stratum_bootstrap_repeats'))
    meta['evidence_scope']='Proposed aggregate release only from complete verified primary analyses. No measurement training records, raw stored predictions or native logits. Still subject to rights and author review.'
    meta['owner_private_source_receipt_sha256']=proof
    meta['tables']={name:sha(out/name) for name in RELEASE_INPUT_TABLES}
    atomic_json(out/'completed_panel_analysis_receipt.json',meta)
    (out/'READ_ME_RELEASE_REVIEW.txt').write_text(
       'This is a local aggregate-only candidate for rights and author review. No transfer, public GitHub publication or external submission occurred.\n'
       'It excludes image IDs, real click coordinates, segmentation masks, native model predictions, private correspondence, and weights. '
       'The verified upstream acquisition and frozen registry recipes are in the code candidate. No source license is granted by this aggregate pack. '
       'Complete private archive availability must be reported separately.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source-complete-analysis',required=True,type=Path)
    p.add_argument('--staging-output',required=True,type=Path)
    a=p.parse_args();make(a.source_complete_analysis,a.staging_output)
