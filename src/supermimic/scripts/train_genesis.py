"""Retrain the walk policies with Genesis collecting the transitions.

The recipe matches the MuJoCo jobs: the base run starts from scratch on
``data/bones_walk``, and the heading run warm-starts from that base on
``data/bones_walk_aug`` with the tighter yaw curriculum. This machine is an
integrated GPU, so the env count and the iteration cap are arguments and the
run also stops at ``--max-minutes``. Checkpoints stay in the log directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from supermimic.utils.lab_math import install_mjlab_math_shim

install_mjlab_math_shim()

from supermimic.envs.g1_constants import G1_XML
from supermimic.envs.genesis import GenesisPhysics
from supermimic.envs.motion_clip import MotionClip
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.runners.genesis_runner import (
    GenesisCollector,
    GenesisTrainCfg,
    make_log_dir,
)
from supermimic.tasks.task_spec import TasksCfg, VelocityTaskCfg


def _noise(text: str) -> tuple[float, float, float]:
    parts = tuple(float(piece) for piece in text.split(","))
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("command noise is vx,vy,wz")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--run-name", default="g1-velocity-bones-walk")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--max-iterations", type=int, default=40)
    parser.add_argument("--max-minutes", type=float, default=12.0)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--warmstart", type=Path, default=None)
    parser.add_argument("--warmstart-policy", action="store_true")
    parser.add_argument("--wz-zero-prob", type=float, default=0.2)
    parser.add_argument("--wz-turn-prob", type=float, default=0.25)
    parser.add_argument("--command-noise", type=_noise, default=(0.5, 0.5, 0.785))
    parser.add_argument("--wm-batch-size", type=int, default=32)
    parser.add_argument("--wm-num-batches", type=int, default=1)
    parser.add_argument("--wm-horizon", type=int, default=4)
    parser.add_argument("--policy-batch-size", type=int, default=32)
    parser.add_argument("--policy-num-batches", type=int, default=1)
    parser.add_argument("--policy-horizon", type=int, default=8)
    parser.add_argument("--buffer-size", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--hf-model-repo", default=None)
    args = parser.parse_args()

    velocity = VelocityTaskCfg(
        wz_zero_prob=args.wz_zero_prob,
        wz_turn_prob=args.wz_turn_prob,
        command_noise=args.command_noise,
    )
    wm = WorldModelLearnerCfg(
        batch_size=args.wm_batch_size,
        num_batches=args.wm_num_batches,
        horizon=args.wm_horizon,
    )
    policy = ActorCriticPolicyLearnerCfg(
        batch_size=args.policy_batch_size,
        num_batches=args.policy_num_batches,
        horizon=args.policy_horizon,
    )
    cfg = GenesisTrainCfg(
        run_name=args.run_name,
        num_envs=args.num_envs,
        max_iterations=args.max_iterations,
        max_minutes=args.max_minutes,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        buffer_size=args.buffer_size,
        hf_model_repo=args.hf_model_repo,
        wm=wm,
        policy=policy,
        tasks=TasksCfg(velocity=velocity),
        warmstart=args.warmstart,
        warmstart_policy=args.warmstart_policy,
    )
    # One learner update per collected step, the same balance the 1024-env job targets.
    cfg.replay_ratio = (
        cfg.wm.num_batches * cfg.wm.batch_size * cfg.wm.horizon / cfg.num_envs
    )

    physics = GenesisPhysics(num_envs=cfg.num_envs, backend="cpu" if args.cpu else "gpu")
    motion = MotionClip(args.motion, G1_XML, device=physics.device)
    print(
        f"[INFO] Motion {args.motion}: {motion.time_step_total} frames, "
        f"{int(motion.motion_ends.shape[0])} clips, fps {motion.fps:g}"
    )
    collector = GenesisCollector(physics, motion, cfg, str(physics.device))
    log_dir = args.log_dir if args.log_dir is not None else make_log_dir(cfg.run_name)
    collector.run(log_dir)
    print(f"[INFO] Checkpoints in {log_dir}")


if __name__ == "__main__":
    main()
