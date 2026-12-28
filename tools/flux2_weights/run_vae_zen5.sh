#!/usr/bin/env bash
# Phase 2 step 1 on the Zen 5 target (ai-serv-003, Ryzen AI MAX+ 395, via docker — no sudo needed).
# Usage:
#   HOST=demo@192.168.68.67 PORT=61189 KEY=~/.ssh/vps_demo ./run_vae_zen5.sh
# Prérequis cible: docker + image flux2-build (Dockerfile: ubuntu:24.04 + build-essential cmake).
# Le workspace /opt/demo doit contenir src/, tools/ (golden), tmp/flux2_vae_f32 (poids convertis).
set -euo pipefail
HOST="${HOST:?HOST=user@hote}"; PORT="${PORT:-61189}"; KEY="${KEY:-$HOME/.ssh/vps_demo}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${WORK:-/opt/demo}"
SSH="ssh -i $KEY -p $PORT -o IdentitiesOnly=yes -o BatchMode=yes $HOST"
R() { rsync -az --relative -e "ssh -i $KEY -p $PORT -o IdentitiesOnly=yes" "$@"; }

echo "== 1. sync sources + golden + poids =="
cd "$REPO"
$SSH "mkdir -p $WORK"
R src/common/flux2 src/test/flux2_vae_decode src/include/lodepng src/include/nlohmann \
  src/server/png_encode.hpp tools/flux2_weights tools/flux2_golden/flux2_golden "$HOST:$WORK/"
R /tmp/flux2_vae_f32 "$HOST:$WORK/"   # conversion faite en local (convert_weights.py) sinon:
# python3 tools/flux2_weights/convert_weights.py --safetensors <vae.safetensors> \
#   --prefix decoder. --prefix post_quant_conv. --prefix bn. --dtype f32 --out /tmp/flux2_vae_f32

echo "== 2. build -march=native (AVX-512) + test vs golden, en conteneur =="
$SSH "docker run --rm -v $WORK:/work flux2-build bash -c \
  'cd /work && cmake -S src/test/flux2_vae_decode -B build-vae -DCMAKE_BUILD_TYPE=Release >/dev/null && \
   cmake --build build-vae -j 2>&1 | grep -E \"error|Built target\" && \
   ./build-vae/test_flux2_vae_decode --weights tmp/flux2_vae_f32 --golden tools/flux2_golden/flux2_golden'"
