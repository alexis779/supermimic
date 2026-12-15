#!/usr/bin/env bash
# Launch SuperMimic velocity-slot training on Hugging Face Jobs.
set -euo pipefail

MODE="${1:-smoke}"  # smoke | full | walk | walk-smoke | walk-finetune | walk-yaw | walk-heading | walk-drift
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
RUN_NAME="g1-velocity-azimuth-${MODE}"
MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-azimuth}"
MOTION_SRC="data/motion.npz"
JOB_NAME="supermimic-g1-velocity-${MODE}"

case "$MODE" in
  smoke)
    FLAVOR="${HF_FLAVOR:-a10g-small}"
    TIMEOUT="${HF_TIMEOUT:-45m}"
    TRAIN_ARGS="--num-envs 256 --runner.max-iterations 50 --runner.save-interval 25 --runner.log-interval 1 --runner.wm.batch-size 128 --runner.wm.num-batches 2 --runner.wm.horizon 8 --runner.policy.batch-size 128 --runner.policy.num-batches 1 --runner.policy.horizon 16 ${SLOT_MIX_ARGS}"
    ;;
  walk-smoke)
    FLAVOR="${HF_FLAVOR:-a10g-small}"
    TIMEOUT="${HF_TIMEOUT:-45m}"
    SLOT_MIX_ARGS='--runner.slot-mix.motion 0.0 --runner.slot-mix.velocity 1.0'
    MOTION_SRC="data/bones_walk"
    RUN_NAME="g1-velocity-bones-walk-smoke"
    MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-bones-walk}"
    JOB_NAME="supermimic-g1-bones-walk-smoke"
    TRAIN_ARGS="--num-envs 256 --runner.max-iterations 50 --runner.save-interval 25 --runner.log-interval 1 --runner.wm.batch-size 128 --runner.wm.num-batches 2 --runner.wm.horizon 8 --runner.policy.batch-size 128 --runner.policy.num-batches 1 --runner.policy.horizon 16 ${SLOT_MIX_ARGS}"
    ;;
  walk)
    FLAVOR="${HF_FLAVOR:-a100-large}"
    # Multi-clip walk packs iterate ~5–6s on a100-large; 5k needs headroom past 8h.
    TIMEOUT="${HF_TIMEOUT:-14h}"
    SLOT_MIX_ARGS='--runner.slot-mix.motion 0.0 --runner.slot-mix.velocity 1.0'
    MOTION_SRC="data/bones_walk"
    RUN_NAME="g1-velocity-bones-walk"
    MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-bones-walk}"
    JOB_NAME="supermimic-g1-bones-walk"
    TRAIN_ARGS="--num-envs ${NUM_ENVS:-1024} --runner.max-iterations ${MAX_ITERS:-5000} --runner.log-interval ${LOG_INTERVAL:-5} --runner.save-interval ${SAVE_INTERVAL:-100} --runner.wm.batch-size ${WM_BS:-512} --runner.wm.num-batches ${WM_NB:-4} --runner.policy.batch-size ${POL_BS:-512} --runner.policy.num-batches ${POL_NB:-2} ${SLOT_MIX_ARGS}"
    ;;
  walk-finetune)
    # Correct torso lean: posture priors in tracking_reward + warmstart WM/actor.
    FLAVOR="${HF_FLAVOR:-a100-large}"
    TIMEOUT="${HF_TIMEOUT:-6h}"
    SLOT_MIX_ARGS='--runner.slot-mix.motion 0.0 --runner.slot-mix.velocity 1.0'
    MOTION_SRC="data/bones_walk"
    RUN_NAME="g1-velocity-bones-walk-upright"
    MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-bones-walk-upright}"
    WARMSTART="${HF_WARMSTART_MODEL:-alexis779/supermimic-g1-velocity-bones-walk}"
    JOB_NAME="supermimic-g1-bones-walk-upright"
    # Use literals (not ${MAX_ITERS:-...}) so a leftover export cannot inflate the run.
    TRAIN_ARGS="--num-envs ${NUM_ENVS:-1024} --runner.max-iterations 2000 --runner.log-interval 5 --runner.save-interval 100 --runner.wm.batch-size ${WM_BS:-512} --runner.wm.num-batches ${WM_NB:-4} --runner.policy.batch-size ${POL_BS:-512} --runner.policy.num-batches ${POL_NB:-2} ${SLOT_MIX_ARGS} --runner.hf-warmstart-model ${WARMSTART} --runner.hf-warmstart-policy True"
    ;;
  walk-yaw)
    # Kill CW yaw residual: augmented turns/mirrors + tighter ang-vel reward + wz curriculum.
    FLAVOR="${HF_FLAVOR:-h200}"
    TIMEOUT="${HF_TIMEOUT:-14h}"
    SLOT_MIX_ARGS='--runner.slot-mix.motion 0.0 --runner.slot-mix.velocity 1.0'
    MOTION_SRC="data/bones_walk_aug"
    RUN_NAME="g1-velocity-bones-walk-yaw"
    MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-bones-walk-yaw}"
    WARMSTART="${HF_WARMSTART_MODEL:-alexis779/supermimic-g1-velocity-bones-walk}"
    JOB_NAME="supermimic-g1-bones-walk-yaw"
    # Literals for max-iterations so a leftover MAX_ITERS export cannot inflate the run.
    TRAIN_ARGS="--num-envs ${NUM_ENVS:-1024} --runner.max-iterations 3000 --runner.log-interval 5 --runner.save-interval 100 --runner.wm.batch-size ${WM_BS:-512} --runner.wm.num-batches ${WM_NB:-4} --runner.policy.batch-size ${POL_BS:-512} --runner.policy.num-batches ${POL_NB:-2} ${SLOT_MIX_ARGS} --runner.hf-warmstart-model ${WARMSTART} --runner.hf-warmstart-policy True"
    ;;
  walk-drift)
    # Unitree G1 FT anti-drift: abs heading + hip_pos rewards; warmstart walk-heading.
    FLAVOR="${HF_FLAVOR:-h200}"
    TIMEOUT="${HF_TIMEOUT:-14h}"
    SLOT_MIX_ARGS='--runner.slot-mix.motion 0.0 --runner.slot-mix.velocity 1.0'
    MOTION_SRC="data/bones_walk_aug"
    RUN_NAME="g1-velocity-bones-walk-drift"
    MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-bones-walk-drift}"
    WARMSTART="${HF_WARMSTART_MODEL:-alexis779/supermimic-g1-velocity-bones-walk-heading}"
    JOB_NAME="supermimic-g1-bones-walk-drift"
    TRAIN_ARGS="--num-envs ${NUM_ENVS:-1024} --runner.max-iterations 3000 --runner.log-interval 5 --runner.save-interval 100 --runner.wm.batch-size ${WM_BS:-512} --runner.wm.num-batches ${WM_NB:-4} --runner.policy.batch-size ${POL_BS:-512} --runner.policy.num-batches ${POL_NB:-2} ${SLOT_MIX_ARGS} --runner.hf-warmstart-model ${WARMSTART} --runner.hf-warmstart-policy True --runner.tasks.velocity.wz-zero-prob 0.4 --runner.tasks.velocity.wz-turn-prob 0.25 --runner.tasks.velocity.command-noise 0.5,0.5,0.2"
    ;;
  walk-heading)
    # Teach wz follow: reward tracks velocity_cmd (esp. yaw rate) + warmstart walk-yaw.
    FLAVOR="${HF_FLAVOR:-h200}"
    TIMEOUT="${HF_TIMEOUT:-14h}"
    SLOT_MIX_ARGS='--runner.slot-mix.motion 0.0 --runner.slot-mix.velocity 1.0'
    MOTION_SRC="data/bones_walk_aug"
    RUN_NAME="g1-velocity-bones-walk-heading"
    MODEL_REPO="${HF_MODEL_REPO:-alexis779/supermimic-g1-velocity-bones-walk-heading}"
    WARMSTART="${HF_WARMSTART_MODEL:-alexis779/supermimic-g1-velocity-bones-walk-yaw}"
    JOB_NAME="supermimic-g1-bones-walk-heading"
    # Stronger turn curriculum + quieter ang-z noise so wz_cmd is a clear learning signal.
    # Literals for max-iterations so a leftover MAX_ITERS export cannot inflate the run.
    # command-noise must be one comma-separated token for the full train.py tyro parser.
    TRAIN_ARGS="--num-envs ${NUM_ENVS:-1024} --runner.max-iterations 4000 --runner.log-interval 5 --runner.save-interval 100 --runner.wm.batch-size ${WM_BS:-512} --runner.wm.num-batches ${WM_NB:-4} --runner.policy.batch-size ${POL_BS:-512} --runner.policy.num-batches ${POL_NB:-2} ${SLOT_MIX_ARGS} --runner.hf-warmstart-model ${WARMSTART} --runner.hf-warmstart-policy True --runner.tasks.velocity.wz-zero-prob 0.25 --runner.tasks.velocity.wz-turn-prob 0.35 --runner.tasks.velocity.command-noise 0.5,0.5,0.2"
    ;;
  full)
    FLAVOR="${HF_FLAVOR:-a100-large}"
    TIMEOUT="${HF_TIMEOUT:-6h}"
    # Leaner than paper-scale so Jobs finish with real loss curves in a few hours.
    TRAIN_ARGS="--num-envs ${NUM_ENVS:-1024} --runner.max-iterations ${MAX_ITERS:-2000} --runner.log-interval ${LOG_INTERVAL:-5} --runner.save-interval ${SAVE_INTERVAL:-100} --runner.wm.batch-size ${WM_BS:-512} --runner.wm.num-batches ${WM_NB:-4} --runner.policy.batch-size ${POL_BS:-512} --runner.policy.num-batches ${POL_NB:-2} ${SLOT_MIX_ARGS}"
    ;;
  *)
    echo "Unknown mode: $MODE (expected smoke|full|walk|walk-smoke|walk-finetune|walk-yaw|walk-heading|walk-drift)" >&2
    exit 1
    ;;
esac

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
mkdir -p "$STAGE/supermimic/data"
if [[ -d "$ROOT/$MOTION_SRC" ]]; then
  rsync -a --delete "$ROOT/$MOTION_SRC/" "$STAGE/supermimic/$MOTION_SRC/"
elif [[ -f "$ROOT/$MOTION_SRC" ]]; then
  mkdir -p "$STAGE/supermimic/$(dirname "$MOTION_SRC")"
  cp -f "$ROOT/$MOTION_SRC" "$STAGE/supermimic/$MOTION_SRC"
else
  echo "Missing $ROOT/$MOTION_SRC — build motions first" >&2
  exit 1
fi

DETACH_ARGS=()
if [[ "${HF_DETACH:-1}" == "1" && "$MODE" != "smoke" && "$MODE" != "walk-smoke" ]]; then
  DETACH_ARGS+=(--detach)
fi
# walk-finetune detaches by default like walk.

echo "[INFO] Submitting HF Job mode=$MODE flavor=$FLAVOR timeout=$TIMEOUT motion=$MOTION_SRC"
uv run hf jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --name "$JOB_NAME" \
  -s HF_TOKEN \
  -v "$STAGE:/code:ro" \
  "${DETACH_ARGS[@]}" \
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
    export TORCHDYNAMO_DISABLE=1
    cp -a /code /tmp/ws
    cd /tmp/ws/supermimic
    uv python install 3.13
    uv sync
    nvidia-smi || true
    CUDA_VISIBLE_DEVICES=0 uv run python -c 'import torch; print(\"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'
    CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py \\
      SuperMimic-GenCoord-G1 \\
      --runner.run-name ${RUN_NAME} \\
      --motion-file ${MOTION_SRC} \\
      --runner.hf-model-repo ${MODEL_REPO} \\
      $TRAIN_ARGS
  "
