# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

Motions and checkpoints use **Hugging Face Hub** (`HF_TOKEN`). Publish a starter motion dataset once:

```bash
uv run src/supermimic/scripts/bootstrap_hf_motions.py --repo-id alexis779/supermimic-motions
```

For walk-only training from gated [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) (requires dataset access on the token):

```bash
uv run src/supermimic/scripts/bootstrap_bones_walk_motions.py --download-tar --local-only
# optional: omit --local-only to publish alexis779/supermimic-motions-bones-walk
./scripts/hf_jobs_train.sh walk          # velocity-only, a100-large

# Yaw-drift fix: mirror + yaw-bent clips, then retrain with wz curriculum
uv run python -m supermimic.scripts.augment_bones_walk_motions \
  --src data/bones_walk --dst data/bones_walk_aug
./scripts/hf_jobs_train.sh walk-yaw      # warmstart from bones-walk onto aug pack
# Teach yaw-rate follow: reward tracks velocity_cmd (esp. wz)
./scripts/hf_jobs_train.sh walk-heading  # warmstart from walk-yaw + cmd tracking reward
./scripts/hf_jobs_train.sh walk-drift    # Unitree anti-drift: abs heading + hip_pos
# Probe open-loop yaw (wz=0 should not spin):
MUJOCO_GL=egl uv run python -m supermimic.scripts.eval_yaw_tracking \
  --hf-model alexis779/supermimic-g1-velocity-bones-walk-heading \
# or after walk-drift:
#   --hf-model alexis779/supermimic-g1-velocity-bones-walk-drift \
  --motion-file data/bones_walk_loop_demo.npz
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy (velocity slot enabled example):

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-G1 \
  --runner.run_name g1-velocity-azimuth \
  --runner.slot-mix '{"motion": 0.5, "velocity": 0.5}' \
  --hf-dataset alexis779/supermimic-motions \
  --runner.hf-model-repo alexis779/supermimic-g1-velocity-azimuth
```

Or launch on Hugging Face Jobs:

```bash
export HF_TOKEN=...
./scripts/hf_jobs_train.sh smoke   # a10g-small
./scripts/hf_jobs_train.sh full    # a100-large
```

Play back a trained model (azimuth Speed/Bearing UI by default):

```bash
uv run src/supermimic/scripts/play.py \
  SuperMimic-GenCoord-G1 \
  --hf-model alexis779/supermimic-g1-velocity-azimuth \
  --initial-task velocity \
  --command-mode azimuth
```

Plot training losses from `metrics.jsonl`:

```bash
uv run src/supermimic/scripts/plot_metrics.py logs/.../metrics.jsonl --out loss_chart.png
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
