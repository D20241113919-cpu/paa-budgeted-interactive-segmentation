#!/usr/bin/env bash
# Optional fresh run only. This file is separate from the saved-output replay.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/deps:$PWD"
python -m paaeval.reconstruct_registry rebuild data_manifests/frozen_panel.recipe.json frozen_panel.json
for cfg in sam2-tiny,3,8 sam2-small,2,8 simpleclick,2,1 ritm,2,1; do
 IFS=, read -r model threads batch <<< "$cfg"
 python -m paaeval.trajectory --model "$model" --device cpu --threads "$threads" --batch-size "$batch" --max-clicks 10 --manifest frozen_panel.json --output results/formal
done
python validate_run.py
python join_run.py
python compare.py fresh_readout fresh_tables
python validate_tables.py fresh_readout fresh_tables
python figures12.py fresh_tables fresh_figures
python calibration.py fresh_tables fresh_figures
python clock_check.py fresh_readout fresh_tables
