#!/usr/bin/env bash
# Launch SuperMimic velocity-slot training on Hugging Face Jobs.
set -euo pipefail

MODE="${1:-smoke}"  # smoke | full
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WS_PARENT="$(cd "$ROOT/.." && pwd)"

# Prefer sibling mjlab_research; fall back to bind-mounted / known paths.
if [[ -d "$WS_PARENT/mjlab_research" ]]; then
  MJLAB="$WS_PARENT/mjlab_research"
elif [[ -d /home/ubuntu/ws/mjlab_research ]]; then
  MJLAB=/home/ubuntu/ws/mjlab_research
else
  echo "Expected mjlab_research sibling next to supermimic" >&2
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN must be set" >&2
  exit 1
fi

IMAGE="${HF_JOB_IMAGE:-pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel}"

if [[ "$MODE" == "smoke" ]]; then
  FLAVOR="${HF_FLAVOR:-a10g-small}"
  TIMEOUT="${HF_TIMEOUT:-45m}"
  TRAIN_ARGS='--num-envs 64 --runner.max-iterations 20 --runner.save-interval 10 --runner.log-interval 1'
else
  FLAVOR="${HF_FLAVOR:-a100-large}"
  TIMEOUT="${HF_TIMEOUT:-12h}"
  TRAIN_ARGS="--num-envs ${NUM_ENVS:-4096} --runner.max-iterations ${MAX_ITERS:-1000000}"
fi

STAGE="${TMPDIR:-/tmp}/supermimic_hf_job_ws"
rm -rf "$STAGE"
mkdir -p "$STAGE"
# Copy working trees (exclude large local artifacts).
rsync -a --delete \
  --exclude '.venv' --exclude 'logs' --exclude '.git' \
  "$ROOT/" "$STAGE/supermimic/"
rsync -a --delete \
  --exclude '.venv' --exclude '.git' \
  "$MJLAB/" "$STAGE/mjlab_research/"

if [[ -f "$ROOT/data/motion.npz" ]]; then
  mkdir -p "$STAGE/supermimic/data"
  cp -f "$ROOT/data/motion.npz" "$STAGE/supermimic/data/motion.npz"
fi

echo "[INFO] Submitting HF Job mode=$MODE flavor=$FLAVOR timeout=$TIMEOUT"
hf jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  -s HF_TOKEN \
  -e HF_TOKEN \
  -v "$STAGE:/code:ro" \
  "$IMAGE" -- \
  bash -lc "
    set -euo pipefail
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=\"\$HOME/.local/bin:\$PATH\"
    cp -a /code /tmp/ws
    cd /tmp/ws/supermimic
    uv sync
    CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py \\
      SuperMimic-GenCoord-G1 \\
      --runner.run-name g1-velocity-azimuth \\
      --runner.slot-mix '{\"motion\": 0.5, \"velocity\": 0.5}' \\
      --motion-file data/motion.npz \\
      --runner.hf-model-repo alexis779/supermimic-g1-velocity-azimuth \\
      $TRAIN_ARGS
  "
