#!/usr/bin/env bash
# Phase 2 step 1 on the Zen 5 target (Strix Halo, x86-64 AVX-512).
# Usage: HOST=local@192.168.68.65 PORT=61189 KEY=~/.ssh/local4ai_ed25519 ./run_vae_zen5.sh [chemin HF cache ou dossier flux2_vae_f32 déjà converti]
# Steps: sync repo subset -> convert VAE weights (f32) -> build -march=native -> run golden test -> print metrics.
set -euo pipefail
HOST="${HOST:?HOST=user@hote}"; PORT="${PORT:-22}"; KEY="${KEY:-$HOME/.ssh/local4ai_ed25519}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
REMOTE_DIR="flux2_phase2"
SSH="ssh -i $KEY -p $PORT $HOST"

echo "== 1. sync sources =="
$SSH "mkdir -p $REMOTE_DIR"
rsync -az -e "ssh -i $KEY -p $PORT" \
  "$REPO/src/common/flux2" "$REPO/src/test/flux2_vae_decode" "$REPO/src/include/lodepng" \
  "$REPO/src/include/nlohmann" "$REPO/tools/flux2_weights" "$REPO/tools/flux2_golden/flux2_golden/metadata.json" \
  "$HOST:$REMOTE_DIR/"
# le golden .bin (latents_post_bn, image_pt, ref png) est régénéré sur place si absent
$SSH "test -f $REMOTE_DIR/golden/latents_post_bn.bin" || {
  echo "!! golden .bin absents sur la cible — régénération:"
  echo "   python3 dump_golden.py --out $REMOTE_DIR/golden   (à lancer sur la cible, torch CPU requis)"
}

echo "== 2. conversion poids VAE (f32) =="
VAE_SRC="${1:-$HOME/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/*/vae/diffusion_pytorch_model.safetensors}"
$SSH "cd $REMOTE_DIR && python3 flux2_weights/convert_weights.py --safetensors $VAE_SRC \
  --prefix decoder. --prefix post_quant_conv. --prefix bn. --dtype f32 --out flux2_vae_f32"

echo "== 3. build -march=native (AVX-512) =="
$SSH "cd $REMOTE_DIR && cmake -S flux2_vae_decode -B build-vae -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build-vae -j"

echo "== 4. test vs golden =="
$SSH "cd $REMOTE_DIR && ./build-vae/test_flux2_vae_decode --weights flux2_vae_f32 --golden golden"
