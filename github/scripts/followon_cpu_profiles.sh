#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="$PWD/../.cv_venv/bin/python"
export PYTHONPATH="$PWD:$PWD/deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p tmp logs results/measured
exec 9>tmp/followon_same_input_cpu.lock
flock -n 9 || { echo 'Another follow-on CPU timing worker already exists'; exit 5; }
echo 'Queued behind the existing actual Small CPU timing. No inference restarted.'
while ! "$py" - <<'PY'
import json
from pathlib import Path
from paaeval.common import sha
p=Path("results/measured/sam2-small-cpu-matched.json")
if not p.is_file():exit(1)
q=json.loads(p.read_text())
if (q["meta"]["model"],q["meta"]["manifest_sha256"],q["meta"]["device"])!=("sam2-small",sha("data_manifests/timing_panel.json"),"cpu"):
    print("Unexpected Small profile identity")
    exit(2)
exit(0 if len(q['rows'])==30 else 1)
PY
do
 sleep 75
done
for m in simpleclick ritm; do
  target="results/measured/$m-cpu-matched.json"
  count="$("$py" - "$target" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
print(len(json.loads(p.read_text())["rows"]) if p.is_file() else 0)
PY
)"
  if [[ "$count" == 30 ]]; then
    printf 'Preserved complete existing %s profile.\n' "$m"
    continue
  fi
  echo "Beginning real $m fixed same-image CPU timing; other active benchmark work is not isolated."
  nice -n 12 "$py" -m paaeval.timing --model "$m" --device cpu --threads 3 --repeats 2 --policy P1 \
    --manifest data_manifests/timing_panel.json --output "$target" >> "logs/real_cpu_profile_$m.log" 2>&1
done
echo 'Completed true simpleclick/ritm CPU profiles; no inference or archive completion claim.'
