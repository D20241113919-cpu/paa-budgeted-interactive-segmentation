"""Provenance for new native archives; never backfills missing historical data."""
from __future__ import annotations
import json,platform,resource,time
from datetime import datetime,timezone
from pathlib import Path
from .common import sha

def observe_process():
    u=resource.getrusage(resource.RUSAGE_SELF)
    return dict(utc=datetime.now(timezone.utc).isoformat(),monotonic_offset_s=time.perf_counter(),
                max_rss=int(u.ru_maxrss),cpu_user_seconds=float(u.ru_utime),cpu_kernel_seconds=float(u.ru_stime))

def finalize(from_start,record,output,writer_sources):
    end=observe_process()
    initial={k:v for k,v in from_start.items() if k!='monotonic_offset_s'}
    final={k:v for k,v in end.items() if k!='monotonic_offset_s'}
    metadata=Path(output).parent.parent/'run_metadata.json'
    if metadata.is_file():
        cfg=json.loads(metadata.read_text())
        if cfg.get('core')!=record.get('meta'):
            raise ValueError('Archival runtime metadata does not match the original case protocol')
        pred=cfg.get('predictor') or {}
        hashes={k:v for k,v in pred.items() if k.endswith('_sha256') and isinstance(v,str)}
        proof=dict(verified_against_run_settings_sha256=sha(metadata),
                   predictor_checkpoint_artifacts=hashes,
                   runtime_config_reference='run_metadata.json in the owning model directory')
    else:
        proof=dict(verified_against_run_settings_sha256=None,predictor_checkpoint_artifacts={},
                   runtime_config_reference='Not available to this recording entry point; not proof of a complete run.')
    source={name:sha(path) for name,path in writer_sources.items()}
    elapsed=end['monotonic_offset_s']-from_start['monotonic_offset_s']
    return dict(capture_from_utc=initial['utc'],observed_until_before_atomic_seal_utc=final['utc'],
               capture_to_preseal_wall_s=elapsed,
               host_usage_initial=initial,host_usage_before_seal=final,
               host_usage_cpu_delta_seconds={
                   'user':end['cpu_user_seconds']-from_start['cpu_user_seconds'],
                   'kernel':end['cpu_kernel_seconds']-from_start['cpu_kernel_seconds']},
               units_for_rss='bytes' if platform.system()=='Darwin' else 'KiB' if platform.system()=='Linux' else 'platform ru_maxrss units',
               rss_scope='Process-wide peak observed at the two snapshots; not an independent per-image peak. Capture time includes data retention, not controlled inference latency.',
               native_close_scope='If no genuine next click exists, the archive references prior terminal mask, with no fabricated native forward or measured profile.',
               writer_sources_SHA256=source,**proof)
