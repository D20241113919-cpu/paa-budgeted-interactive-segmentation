#!/usr/bin/env bash
# Keep potentially conflicting upstream dependency stacks separate.
set -euo pipefail
cd "$(dirname "$0")/.."
test "$#" -ge 1 || { echo 'usage: restore_optional.sh focalclick|p4|tetris [official_p4_zip]';exit 2; }
mode="$1"
py="${PAA_PYTHON:-python3}"
mkdir -p source weights inputs
check() { printf '%s  %s\n' "$2" "$1" | sha256sum --check; }
get() {
  # No files are modified if an exact source is already present.
  test -s "$2" && return 0
  if [[ "${PAA_OPTIONAL_VERIFY_ONLY:-0}" == 1 ]]; then echo "Missing $2 (verification-only mode)";exit 7; fi
  curl -fLsS --retry 3 --max-time 900 --connect-timeout 20 "$1" -o "$2.part"
  mv "$2.part" "$2"
}
src() {
  local project="$1" commit="$2" resource="$3" sha="$4"
  get "https://codeload.github.com/$project/tar.gz/$commit" "source/$resource.tar.gz"
  check "source/$resource.tar.gz" "$sha"
  if [[ ! -f "source/$resource/README.md" ]];then
    mkdir -p "source/$resource"
    tar -xzf "source/$resource.tar.gz" -C "source/$resource" --strip-components=1
  fi
}
case "$mode" in
 focalclick)
  src alibaba/ClickSEG d61a76b2c88c56106e97d505ce41d16aa2535021 focal 8295fb5680f3c8e08bb45252b7de530299546511e0d25fd929908f23bc932cf0
  get 'https://drive.usercontent.google.com/download?id=1YyviVjpZ2ps9Atj212HPRI3-0yJYY8gi&export=download&confirm=t' weights/focal_cocolvis_b0s2.pth
  check weights/focal_cocolvis_b0s2.pth 98611f3424d030f02a8250c7d183fca73f1b4af25331daaac9976bfb9b90b599
  printf '%s\n' 'Use the upstream MMCV 1.7.2 inference stack already restored by restore_public.sh. Add scikit-image==0.26.0 and ipython in an isolated optional environment, not the P4 MMCV2 process.'
  ;;
 p4|tetris)
  src emb-ai/rclicks e20bf7636198545331a9d383b77e42107e97ea09 rclicks 789730abdfe6514e515309393fcd6b236fc44134899be83362f5064b4a1a13b2
  if [[ "$mode" == p4 ]];then
    z="${2:-weights/rclicks_checkpoints.zip}"
    [[ -f "$z" ]] || { printf '%s\n' 'Get CLICKABILITY_CHECKPOINTS.zip from the official RClicks README: https://github.com/emb-ai/rclicks/tree/e20bf7636198545331a9d383b77e42107e97ea09';exit 7; }
    check "$z" 22f7a64488f7152f6460c144bc3e91d4b26490280baa70697e5e538d7ac34b96
    if [[ ! -f weights/clickability_model.pth ]]; then
      "$py" - "$z" <<'PY'
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile
import hashlib,sys
src=Path(sys.argv[1])
dst=Path("weights/clickability_model.pth")
with ZipFile(src) as archive:
    assert "clickability_model.pth" in archive.namelist()
    with archive.open("clickability_model.pth") as stream, dst.with_suffix(".part").open("xb") as out:
        copyfileobj(stream,out)
    with dst.with_suffix(".part").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()=="487beaddd351cd7045170234b0e719e111e80f73ab7055c523fde70b21f96960"
    dst.with_suffix(".part").replace(dst)
PY
    fi
    check weights/clickability_model.pth 487beaddd351cd7045170234b0e719e111e80f73ab7055c523fde70b21f96960
    printf '%s\n' 'Tested P4 core versions: mmcv-lite==2.1.0, mmengine==0.10.7, albumentations==1.3.1. The compatibility guard only permits the observed path that needs no optional fused extension; any actual missing operator fails explicitly.'
  else
    check inputs/clicks.csv 5ce02e05f7f5517501a0a70e2cc64b77f7c5a0a3b13e34570bbb33406c8be3af
    printf '%s\n' 'For the optional 120-case validation panel run: PYTHONPATH=. python scripts/tetris_prefetch.py --size 120. This only reads required public archive ranges and writes private benchmark assets.'
  fi
  ;;
 *) echo 'usage: restore_optional.sh focalclick|p4|tetris [official_p4_zip]';exit 2;;
esac
