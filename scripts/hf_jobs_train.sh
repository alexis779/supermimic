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
elif [[ -d /mjlab_research ]]; then
  MJLAB=/mjlab_research
else
  echo "Expected mjlab_research sibling next to supermimic" >&2
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN must be set" >&2
  exit 1
fi

# CUDA toolkit image; uv will fetch CPython 3.13 for supermimic.
IMAGE="${HF_JOB_IMAGE:-nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04}"

SLOT_MIX_ARGS='--runner.slot-mix.motion 0.5 --runner.slot-mix.velocity 0.5'
if [[ "$MODE" == "smoke" ]]; then
  FLAVOR="${HF_FLAVOR:-a10g-small}"
  TIMEOUT="${HF_TIMEOUT:-45m}"
  TRAIN_ARGS="--num-envs 64 --runner.max-iterations 20 --runner.save-interval 10 --runner.log-interval 1 ${SLOT_MIX_ARGS}"
else
  FLAVOR="${HF_FLAVOR:-a100-large}"
  TIMEOUT="${HF_TIMEOUT:-12h}"
  TRAIN_ARGS="--num-envs ${NUM_ENVS:-4096} --runner.max-iterations ${MAX_ITERS:-1000000} ${SLOT_MIX_ARGS}"
fi

STAGE="${TMPDIR:-/tmp}/supermimic_hf_job_ws"
rm -rf "$STAGE"
mkdir -p "$STAGE"
rsync -a --delete \
  --exclude '.venv' --exclude 'logs' --exclude '.git' --exclude 'data' \
  "$ROOT/" "$STAGE/supermimic/"
rsync -a --delete \
  --exclude '.venv' --exclude '.git' \
  "$MJLAB/" "$STAGE/mjlab_research/"

# Bake converted motion so the Job does not depend on dataset download at boot.
if [[ -f "$ROOT/data/motion.npz" ]]; then
  mkdir -p "$STAGE/supermimic/data"
  cp -f "$ROOT/data/motion.npz" "$STAGE/supermimic/data/motion.npz"
else
  echo "Missing $ROOT/data/motion.npz — run bootstrap_hf_motions.py first" >&2
  exit 1
fi

echo "[INFO] Submitting HF Job mode=$MODE flavor=$FLAVOR timeout=$TIMEOUT"
uv run hf jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --name "supermimic-g1-velocity-${MODE}" \
  -s HF_TOKEN \
  -v "$STAGE:/code:ro" \
  "$IMAGE" -- \
  bash -lc "
    set -euo pipefail
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq curl ca-certificates git build-essential \\
      libegl1 libgl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 >/dev/null
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=\"\$HOME/.local/bin:\$PATH\"
    export MUJOCO_GL=egl
    export PYOPENGL_PLATFORM=egl
    cp -a /code /tmp/ws
    cd /tmp/ws/supermimic
    uv python install 3.13
    uv sync
    nvidia-smi || true
    CUDA_VISIBLE_DEVICES=0 uv run python -c 'import torch; print(\"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'
    CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py \\
      SuperMimic-GenCoord-G1 \\
      --runner.run-name g1-velocity-azimuth-${MODE} \\
      --motion-file data/motion.npz \\
      --runner.hf-model-repo alexis779/supermimic-g1-velocity-azimuth \\
      $TRAIN_ARGS
  "
