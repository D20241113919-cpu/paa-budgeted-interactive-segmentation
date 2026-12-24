#!/usr/bin/env bash
# One entry point. By default only deterministic verification; full compute is explicit.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-saved}"
python="${PAA_PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs
if [[ "$mode" == saved ]]; then
  "$python" -m unittest discover -s tests -v
  if [[ -d results/final_analysis ]] && [[ -f results/final_analysis/completed_panel_analysis_receipt.json ]]; then
    "$python" -m paaeval.make_figures --results results/final_analysis --output figures/replayed --all-policies
  elif [[ -n "${PAA_SAVED_ANALYSIS:-}" ]]; then
    "$python" -m paaeval.make_figures --results "$PAA_SAVED_ANALYSIS" --output figures/replayed --all-policies
  else
    printf '%s\n' "Saved-output package contains no complete frozen final-results receipt; only code and numerical invariants were verified."
  fi
  if [[ -d baseline/repro ]] && [[ -f baseline/repro/verify_release.py ]]; then
    (cd baseline/repro && "$python" verify_release.py)
  fi
  exit 0
fi
if [[ "$mode" == show-reference ]]; then
  "$python" -m json.tool configs/core_cpu_formal_reference.json
  exit 0
fi
case "$mode" in smoke|full-native) ;; *) echo 'usage: bash scripts/reproduce.sh saved|show-reference|smoke|full-native';exit 2;; esac
case "${PAA_DEVICE:-cpu}" in cpu|cuda) ;; *) echo 'Use PAA_DEVICE=cpu or cuda.';exit 2;; esac
: "${PAA_DEVICE:=cpu}" "${PAA_SHARD:=0/1}"
mode_output="results/rebuild-$mode"
if [[ "$mode" == full-native ]]; then
  : "${PAA_ARCHIVE_DESTINATION:?Supply PAA_ARCHIVE_DESTINATION on a verified authorized volume; use per-worker shard and maintain reserve.}"
  : "${PAA_NATIVE_LOGITS_SCRATCH:?Supply PAA_NATIVE_LOGITS_SCRATCH on the same destination volume.}"
  test -d "$PAA_ARCHIVE_DESTINATION"
  test -d "$PAA_NATIVE_LOGITS_SCRATCH"
  test "$(stat -c %d "$PAA_ARCHIVE_DESTINATION")" = "$(stat -c %d "$PAA_NATIVE_LOGITS_SCRATCH")"
  mode_output="$PAA_ARCHIVE_DESTINATION"
  export PAA_NATIVE_MIN_FREE_BYTES="${PAA_NATIVE_MIN_FREE_BYTES:-3221225472}"
fi
printf '%s\n' "Batch process: $mode, hardware $PAA_DEVICE, worker partition $PAA_SHARD."
if [[ "${PAA_ALREADY_RESTORED:-0}" == 1 ]]; then
  "$python" - <<'PY'
from paaeval.common import EXPECTED_INPUT,verify
for f in EXPECTED_INPUT:
    print(f,verify(f))
PY
else
  bash scripts/restore_public.sh
fi
if [[ ! -f data_manifests/frozen_panel.json ]]; then
  "$python" -m paaeval.reconstruct_registry rebuild data_manifests/frozen_panel.recipe.json data_manifests/frozen_panel.json
fi
if [[ ! -f data_manifests/timing_panel.json ]]; then
  "$python" -m paaeval.reconstruct_registry rebuild data_manifests/timing_panel.recipe.json data_manifests/timing_panel.json
fi
if [[ "$mode" == smoke ]]; then extra=(--limit-per-dataset 1 --limit-starts 1);module=paaeval.trajectory
else
  extra=()
  case "${PAA_NATIVE_CODEC:-standard}" in
    standard) module=paaeval.native_stream_archive ;;
    lossless-predictive) module=paaeval.native_predictive_shard ;;
    *) echo 'Unsupported native archive codec' >&2;exit 2 ;;
  esac
fi
models=(sam2-tiny sam2-small simpleclick ritm)
if [[ -n "${PAA_MODEL:-}" ]]; then models=("$PAA_MODEL"); fi
for m in "${models[@]}"; do
  case "$m" in sam2-tiny|sam2-small|simpleclick|ritm) ;; *) echo "Unknown core model: $m";exit 2;; esac
  read -r reference_threads reference_batch < <("$python" - "$m" <<'PYEXEC'
import json,sys
r=json.load(open("configs/core_cpu_formal_reference.json"))["model_reference"][sys.argv[1]]
print(r["threads"],r["inference_batch"])
PYEXEC
)
  if [[ "$mode" == smoke ]]; then reference_batch=1; fi
  if [[ "$PAA_DEVICE" == cuda ]]; then reference_batch=1; fi
  use_threads="${PAA_THREADS:-$reference_threads}"
  use_batch="${PAA_BATCH_SIZE:-$reference_batch}"
  printf 'Observed device setting %s, CPU threads %s, inference batch %s for %s.
' "$PAA_DEVICE" "$use_threads" "$use_batch" "$m"
  "$python" -m "$module" --model "$m" --device "$PAA_DEVICE" --threads "$use_threads" --batch-size "$use_batch" \
    --max-clicks 10 --shard "$PAA_SHARD" --output "$mode_output" "${extra[@]}" 2>&1 | tee -a "logs/rebuild-${mode}-${m}.log"
done
