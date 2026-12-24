#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$1" && pwd)"
mkdir "$2"
dst="$(cd "$2" && pwd)"
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
pids=()
for i in 0 1 2 3 4; do
 python compare.py "$src/readout" "$dst/shard$i" "$i" > "$dst/shard$i.log" 2>&1 & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python join_tables.py "$dst/full" "$dst/shard"
python validate_tables.py "$src/readout" "$dst/full"
python figures12.py "$dst/full" "$dst/fullfig" > "$dst/summary.log"
python clock_check.py "$src/readout" "$dst/full" > "$dst/clock.log"
python calibration.py "$dst/full" "$dst/fullfig"
python - "$src" "$dst" <<'PY'
import sys
from pathlib import Path
import pandas as pd
s,d=map(Path,sys.argv[1:])
for p in sorted((d/'full').glob('*.csv')):
 ref=s/'full'/p.name
 pd.testing.assert_frame_equal(pd.read_csv(ref),pd.read_csv(p),atol=1e-12,rtol=1e-12)
 print(p.name,len(pd.read_csv(p)),'PASS','identical bytes',ref.read_bytes()==p.read_bytes())
for p in sorted((d/'fullfig').iterdir()):print(p.name,'identical bytes',p.read_bytes()==(s/'fullfig'/p.name).read_bytes())
PY
