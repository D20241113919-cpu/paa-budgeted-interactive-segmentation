#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PAA_PYTHON:-python3}"
mode="${PAA_RESTORE_COMPONENTS:-all}"
case "$mode" in all|sam|simpleclick|ritm) ;; *) echo "Expected PAA_RESTORE_COMPONENTS=all, sam, simpleclick, or ritm";exit 2;;esac
mkdir -p inputs weights source deps
download() {
  local url="$1" f="$2"
  if [ ! -s "$f" ]; then
    curl -fLsS --retry 3 --max-time 900 --connect-timeout 20 "$url" -o "$f.part"
    mv "$f.part" "$f"
  fi
}
base='https://drive.usercontent.google.com/download'
drive() { download "$base?id=$1&export=download&confirm=t" "$2"; }
drive 1oz1VT8YqykQFfx_Vtp_wtYFGz5mYBOnp inputs/coco_mval.zip
drive 1DhwMOqbwH4tcIrVfqtSczdofjdHHnMCJ inputs/davis.zip
drive 1yStolKW8AnS5rYm3VhgnID_XReNCXbEJ inputs/berkeley.zip
drive 1tU17eJaevYd5PQAwzEK6oG1N9eBJORC4 inputs/grabcut.zip
download 'https://raw.githubusercontent.com/emb-ai/rclicks/e20bf7636198545331a9d383b77e42107e97ea09/datasets/clicks.csv' inputs/clicks.csv
sam() {
  local v="$1" pin="$2" f
  mkdir -p "weights/sam2-$v"
  for f in config.json preprocessor_config.json model.safetensors; do
    download "https://huggingface.co/facebook/sam2.1-hiera-$v/resolve/$pin/$f" "weights/sam2-$v/$f"
  done
}
if [[ "$mode" == all || "$mode" == sam ]]; then
  sam tiny de431c4043854a71d8101e17995dfe596bf101a5
  sam small ee5bba1d82bb8749febdf90f45e84b687142ba03
fi
if [[ "$mode" == sam ]]; then
  "$PY" - <<'VERIFY'
from paaeval.common import EXPECTED_INPUT,verify
for name in EXPECTED_INPUT:
    if name.startswith(("inputs/","weights/sam2-")):
        print(verify(name),name)
VERIFY
  exit 0
fi
if [[ "$mode" == all || "$mode" == simpleclick ]]; then
  drive 1Ouy_Oq_L_pEiGfMqF9LbzYVb70H13-TB weights/cocolvis_vit_base.pth
fi
if [[ "$mode" == all || "$mode" == ritm ]]; then
  download 'https://github.com/hkchengrex/Cutie/releases/download/v1.0/coco_lvis_h18_itermask.pth' weights/coco_lvis_h18_itermask.pth
fi
src() {
  local ownerrepo="$1" pin="$2" dest="$3" checksum="$4"
  download "https://codeload.github.com/$ownerrepo/tar.gz/$pin" "source/$dest.tar.gz"
  actual="$("$PY" -c 'import hashlib,sys; print(hashlib.file_digest(open(sys.argv[1],"rb"),"sha256").hexdigest())' "source/$dest.tar.gz")"
  test "$checksum" = "$actual" || { echo "Unverified source for $dest"; exit 7; }
  mkdir -p "source/$dest"
  tar -xzf "source/$dest.tar.gz" -C "source/$dest" --strip-components=1
}
if [[ "$mode" == all || "$mode" == ritm ]]; then
  src supervisely-ecosystem/ritm-interactive-segmentation 15f772053c09c797bfa70756ed121aa536f147fa ritm c33e7383f83e38ef02a3f771ee387cecf92d34f99f750c7ccdbaef87ac802df5
fi
if [[ "$mode" == all || "$mode" == simpleclick ]]; then
  src uncbiag/SimpleClick 2f4efd2d9800732b7d509ac4343756e628bc91fe simpleclick a95efb0f71553d10ad8583b6798d7d16e729dc8ca57cb4fc7e816fe6f4da2a2d
fi
"$PY" - "$mode" <<'PYRESTORE'
import sys
from paaeval.common import EXPECTED_INPUT,verify
mode=sys.argv[1]
weights={"simpleclick":"weights/cocolvis_vit_base.pth","ritm":"weights/coco_lvis_h18_itermask.pth"}
for f in EXPECTED_INPUT:
    if mode=="all" or f.startswith("inputs/") or f==weights[mode]:
        print(verify(f),f)
PYRESTORE
if [ ! -d deps/mmcv ]; then
  "$PY" -m pip install --target deps --no-deps 'timm==0.9.16' 'easydict==1.13' 'tensorboard==2.20.0' absl-py protobuf grpcio markdown werkzeug tensorboard-data-server requests six addict yapf future termcolor MarkupSafe platformdirs
  MMCV_WITH_OPS=0 PYTHONPATH="$PWD/deps" "$PY" -m pip install --target deps --no-deps --no-build-isolation 'mmcv==1.7.2'
fi
printf '%s\n' 'Inputs verified. For model runs export PYTHONPATH="$PWD/deps:$PWD", using the same torch environment.'

