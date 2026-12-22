#!/usr/bin/env bash
# Finetune the Genesis heading policy on an HF GPU, warm-started from the base that walks at bearing 0.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WS_PARENT="$(cd "$ROOT/.." && pwd)"
GENESIS="$WS_PARENT/Genesis"
XML="$WS_PARENT/mujoco_menagerie/unitree_g1/g1_mjlab.xml"
BASE="$ROOT/logs/genesis/base-hf-iter4000"
FLAVOR="${HF_FLAVOR:-a100-large}"
TIMEOUT="${HF_TIMEOUT:-8h}"
MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-bones-walk-genesis-heading}"
IMAGE="${HF_JOB_IMAGE:-nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN must be set" >&2
  exit 1
fi
if [[ ! -d "$ROOT/data/bones_walk_aug" ]]; then
  echo "Missing $ROOT/data/bones_walk_aug" >&2
  exit 1
fi
if [[ ! -f "$BASE/actor.pt" || ! -f "$BASE/world_model.pt" || ! -f "$BASE/critic.pt" ]]; then
  echo "Missing warm-start checkpoint in $BASE" >&2
  exit 1
fi
if [[ ! -f "$XML" ]]; then
  echo "Missing $XML" >&2
  exit 1
fi

STAGE="${TMPDIR:-/tmp}/supermimic_hf_genesis_heading_ws"
PACK="${TMPDIR:-/tmp}/supermimic_hf_genesis_heading_tar"
rm -rf "$STAGE" "$PACK"
mkdir -p "$STAGE/supermimic/data" "$STAGE/supermimic/logs/genesis/base-hf-iter4000" \
  "$STAGE/mujoco_menagerie/unitree_g1" "$PACK"
rsync -a --delete \
  --exclude '.venv' --exclude 'logs' --exclude '.git' --exclude 'data' \
  "$ROOT/" "$STAGE/supermimic/"
rsync -a --delete \
  --exclude '.venv' --exclude '.git' --exclude '__pycache__' \
  "$GENESIS/" "$STAGE/Genesis/"
rsync -a --delete "$ROOT/data/bones_walk_aug/" "$STAGE/supermimic/data/bones_walk_aug/"
rsync -a "$BASE/actor.pt" "$BASE/critic.pt" "$BASE/world_model.pt" \
  "$STAGE/supermimic/logs/genesis/base-hf-iter4000/"
# The MJCF loads meshes from the sibling assets directory.
rsync -a "$WS_PARENT/mujoco_menagerie/unitree_g1/" "$STAGE/mujoco_menagerie/unitree_g1/"
# One archive. Copying tens of thousands of small files off the job mount stalls with no log.
tar -C "$STAGE" -cf "$PACK/genesis_heading.tar" .

echo "[INFO] Submitting Genesis heading job flavor=$FLAVOR timeout=$TIMEOUT repo=$MODEL_REPO"
"$GENESIS/.venv/bin/hf" jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --name supermimic-g1-bones-walk-genesis-heading \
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
    tar -xf /code/genesis_heading.tar -C /tmp/ws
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
      --motion data/bones_walk_aug \
      --run-name g1-velocity-bones-walk-genesis-heading \
      --num-envs 1024 \
      --max-iterations 4000 \
      --max-minutes 400 \
      --warmstart logs/genesis/base-hf-iter4000 \
      --warmstart-policy \
      --wz-zero-prob 0.25 \
      --wz-turn-prob 0.35 \
      --command-noise 0.5,0.5,0.2 \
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
      --log-dir logs/genesis/heading-hf
  "
