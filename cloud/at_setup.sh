#!/usr/bin/env bash
#
# at_setup.sh — environment setup that runs ON the Vast.ai box.
#
# Pushed by sync_up.sh, invoked remotely:
#   bash cloud/at_vast.sh "bash cloud/at_setup.sh"
#
# Installs uv, resolves locked deps, pins a CUDA-12.4 torch build (the latest
# cu13x wheels fail CUDA init on hosts whose driver predates CUDA 13 — the Vast
# fleet mixes cuda-12 and cuda-13 hosts; lesson inherited from
# work/apart/jun2026/cloud/at_setup.sh), and sanity-checks the GPU.

set -euo pipefail

cd "$(dirname "$0")/.."   # repo root on the remote

if ! command -v uv >/dev/null 2>&1; then
  echo "[at_setup] installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "[at_setup] uv sync"
uv sync

# Torch cu124 pin. WITH deps (never --no-deps): the torch wheel does not bundle
# the CUDA runtime — it depends on the nvidia-*-cu12 pip packages.
TORCH_PKGS="${TORCH_PKGS:-torch==2.6.0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
echo "[at_setup] pinning $TORCH_PKGS via $TORCH_INDEX"
uv pip install --reinstall $TORCH_PKGS --index-url "$TORCH_INDEX"

# CRITICAL: `uv run` re-syncs the venv to the lockfile and silently undoes the
# torch pin. Everything after setup must invoke .venv/bin/python DIRECTLY.
PY="$PWD/.venv/bin/python"
[ -x "$PY" ] || { echo "[at_setup] FATAL: $PY missing after uv sync"; exit 1; }

echo "[at_setup] device check"
"$PY" - <<'PYEOF'
import sys
import torch
print("torch:", torch.__version__)
ok = torch.cuda.is_available()
print("cuda: ", ok, "(", torch.cuda.get_device_name(0) if ok else "NONE", ")")
if not ok:
    print("[at_setup] FATAL: CUDA unavailable — refusing to run models on CPU.")
    sys.exit(1)
PYEOF

echo "[at_setup] done. Run the pipeline with .venv/bin/python (NOT uv run), e.g.:"
echo "  .venv/bin/python scripts/run_distinguishability_pipeline.py --set-a ... --set-b ..."
