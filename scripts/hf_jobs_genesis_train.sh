#!/usr/bin/env bash
# Train the Genesis base walk policy on an HF GPU, with the MuJoCo job's env count and schedule.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WS_PARENT="$(cd "$ROOT/.." && pwd)"
GENESIS="$WS_PARENT/Genesis"
XML="$WS_PARENT/mujoco_menagerie/unitree_g1/g1_mjlab.xml"
FLAVOR="${HF_FLAVOR:-a100-large}"
TIMEOUT="${HF_TIMEOUT:-14h}"
MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-bones-walk-genesis}"
IMAGE="${HF_JOB_IMAGE:-nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN must be set" >&2
  exit 1
fi
if [[ ! -d "$ROOT/data/bones_walk" ]]; then
  echo "Missing $ROOT/data/bones_walk" >&2
  exit 1
fi
if [[ ! -f "$XML" ]]; then
  echo "Missing $XML" >&2
  exit 1
fi

STAGE="${TMPDIR:-/tmp}/supermimic_hf_genesis_ws"
PACK="${TMPDIR:-/tmp}/supermimic_hf_genesis_tar"
rm -rf "$STAGE" "$PACK"
mkdir -p "$STAGE/supermimic/data" "$STAGE/mujoco_menagerie/unitree_g1" "$PACK"
rsync -a --delete \
  --exclude '.venv' --exclude 'logs' --exclude '.git' --exclude 'data' \
  "$ROOT/" "$STAGE/supermimic/"
rsync -a --delete \
  --exclude '.venv' --exclude '.git' --exclude '__pycache__' \
  "$GENESIS/" "$STAGE/Genesis/"
rsync -a --delete "$ROOT/data/bones_walk/" "$STAGE/supermimic/data/bones_walk/"
# The MJCF loads meshes from the sibling assets directory.
rsync -a "$WS_PARENT/mujoco_menagerie/unitree_g1/" "$STAGE/mujoco_menagerie/unitree_g1/"
# One archive. Copying tens of thousands of small files off the job mount stalls with no log.
tar -C "$STAGE" -cf "$PACK/genesis_train.tar" .

echo "[INFO] Submitting Genesis base job flavor=$FLAVOR timeout=$TIMEOUT repo=$MODEL_REPO"
"$GENESIS/.venv/bin/hf" jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --name supermimic-g1-bones-walk-genesis \
  -s HF_TOKEN \
  -v "$PACK:/code:ro" \
  --detach \
  "$IMAGE" -- \
  bash -lc "
    set -euo pipefail
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq curl ca-certificates git build-essential \
      libegl1 libgl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 >/dev/null
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=\"\$HOME/.local/bin:\$PATH\"
    export TORCHDYNAMO_DISABLE=1
    export PYTHONUNBUFFERED=1
    echo '[INFO] extracting workspace'
    mkdir -p /tmp/ws
    tar -xf /code/genesis_train.tar -C /tmp/ws
    echo '[INFO] workspace ready'
    uv python install 3.12
    uv venv --python 3.12 /tmp/venv
    source /tmp/venv/bin/activate
    uv pip install torch --index-url https://download.pytorch.org/whl/cu124
    uv pip install -e /tmp/ws/Genesis
    uv pip install rsl-rl-lib tensordict huggingface_hub
    nvidia-smi || true
    python -c 'import torch; print(\"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'
    cd /tmp/ws/supermimic
    export PYTHONPATH=src
    python -m supermimic.scripts.train_genesis \
      --motion data/bones_walk \
      --run-name g1-velocity-bones-walk-genesis \
      --num-envs 1024 \
      --max-iterations 5000 \
      --max-minutes 800 \
      --wm-batch-size 512 \
      --wm-num-batches 4 \
      --wm-horizon 8 \
      --policy-batch-size 512 \
      --policy-num-batches 2 \
      --policy-horizon 32 \
      --buffer-size 1000 \
      --log-interval 5 \
      --save-interval 100 \
      --hf-model-repo ${MODEL_REPO} \
      --log-dir logs/genesis/base
  "
