#!/usr/bin/env bash
# Phase 2 step 1 on the Zen 5 target (Strix Halo, x86-64 AVX-512).
# Usage:
#   HOST=local@192.168.68.65 PORT=61189 KEY=~/.ssh/local4ai_ed25519 ./run_vae_zen5.sh [vae_safetensors]
# Ce qui se passe:
#   1. rsync du sous-ensemble de sources (structure src/... tools/... préservée)
#   2. conversion des poids VAE en f32 sur la cible (ou rsync d'un dossier déjà converti)
#   3. build -march=native (Active AVX-512 sur Zen 5)
#   4. test du décodeur contre le golden (rsync des .bin si présents en local)
set -euo pipefail
HOST="${HOST:?HOST=user@hote}"; PORT="${PORT:-22}"; KEY="${KEY:-$HOME/.ssh/local4ai_ed25519}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
REMOTE_DIR="${REMOTE_DIR:-flux2_phase2}"
SSH="ssh -i $KEY -p $PORT $HOST"
R="rsync -az --relative -e ssh -i $KEY -p $PORT"

echo "== 1. sync sources =="
$SSH "mkdir -p $REMOTE_DIR"
cd "$REPO"
$R src/common/flux2 src/test/flux2_vae_decode src/include/lodepng src/include/nlohmann \
   tools/flux2_weights "$HOST:$REMOTE_DIR/"
if ls tools/flux2_golden/flux2_golden/*.bin >/dev/null 2>&1; then
  $R tools/flux2_golden/flux2_golden "$HOST:$REMOTE_DIR/"
else
  echo "!! pas de golden .bin locaux — lancer dump_golden.py sur la cible d'abord"
fi

echo "== 2. conversion poids VAE (f32) =="
VAE_SRC="${1:-$HOME/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/*/vae/diffusion_pytorch_model.safetensors}"
$SSH "cd $REMOTE_DIR && python3 tools/flux2_weights/convert_weights.py --safetensors $VAE_SRC \
  --prefix decoder. --prefix post_quant_conv. --prefix bn. --dtype f32 --out flux2_vae_f32"

echo "== 3. build -march=native (AVX-512 sur Zen 5) =="
$SSH "cd $REMOTE_DIR && cmake -S src/test/flux2_vae_decode -B build-vae -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build-vae -j 2>&1 | tail -2"

echo "== 4. test vs golden =="
$SSH "cd $REMOTE_DIR && ./build-vae/test_flux2_vae_decode --weights flux2_vae_f32 --golden tools/flux2_golden/flux2_golden"
