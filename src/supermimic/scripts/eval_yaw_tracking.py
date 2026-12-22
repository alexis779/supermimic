"""Probe open-loop yaw tracking: fixed ``[vx,0,0]`` / ``±wz`` for a few seconds.

Prints yaw drift and mean realized ``wz``. Exit code 1 if ``wz=0`` drift exceeds
``--max-zero-drift-deg`` (default off / informational unless set).

Example::

  MUJOCO_GL=egl uv run python -m supermimic.scripts.eval_yaw_tracking \\
    --hf-model alexis779/supermimic-g1-velocity-bones-walk \\
    --motion-file data/bones_walk_loop_demo.npz \\
    --duration 10
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import tyro

import mjlab.tasks  # noqa: F401
import supermimic.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.play_utils import disable_motion_wrap_teleport
from supermimic.tasks.task_spec import build_actor_obs_td, yaw_from_quat
from supermimic.utils.hf_artifacts import download_model_dir, load_run_config


@dataclass
class EvalYawCfg:
  hf_model: str = "alexis779/supermimic-g1-velocity-bones-walk"
  motion_file: str = "data/bones_walk_loop_demo.npz"
  speed: float = 0.55
  duration: float = 10.0
  wz_rates: tuple[float, ...] = (0.0, 0.4, -0.4)
  max_zero_drift_deg: float | None = None
  device: str = "cpu"
  seed: int = 0


def _history_len(actor) -> int:
  return int(getattr(actor, "history_length", 1) or 1)


def _rollout(cfg: EvalYawCfg, wz_cmd: float) -> dict[str, float]:
  torch.manual_seed(cfg.seed)
  np.random.seed(cfg.seed)
  steps = int(cfg.duration / 0.02)
  env_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = False
  for t in list(env_cfg.terminations.keys()):
    del env_cfg.terminations[t]
  model_dir = download_model_dir(cfg.hf_model)
  run_config = load_run_config(model_dir)
  runner_cfg = load_runner_cfg(run_config)
  check_representation_matches("SuperMimic-GenCoord-G1", runner_cfg.representation)
  env_cfg.commands["motion"].motion_file = cfg.motion_file
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device))
  wm = build_world_model(runner_cfg, env, cfg.device)
  rep = wm.representation
  wm.load_bundle(
    torch.load(model_dir / "world_model.pt", map_location=cfg.device, weights_only=False)
  )
  wm.dynamics.eval()
  actor = build_actor(runner_cfg, wm, cfg.device)
  actor.load_state_dict(
    torch.load(model_dir / "actor.pt", map_location=cfg.device, weights_only=False)
  )
  actor.eval()
  actor.set_slot_mix({"velocity": 1.0})
  disable_motion_wrap_teleport(env)
  ts = {t.name: t for t in actor.task_specs}["velocity"]

  history = None
  sim_ctx = None
  robot = env.unwrapped.scene["robot"]
  yaws: list[float] = []
  wz_acts: list[float] = []
  with torch.no_grad():
    obs = env.get_observations()
    for _ in range(steps):
      curr_gt = obs["full_state"]
      gt_aux = rep.extract_aux_state(curr_gt)
      yaw = float(yaw_from_quat(gt_aux[:, 3:7])[0].item())
      twist = torch.tensor([[cfg.speed, 0.0, wz_cmd]], device=cfg.device)
      if sim_ctx is None:
        sim_ctx = wm.sim_context.read(env.unwrapped)
      sensor = rep.compute_actor_sensor(
        rep.represent(curr_gt),
        sim_ctx,
        sim_actor_obs=obs["actor"] if rep.actor_obs_mode == "proprio" else None,
      )
      hl = _history_len(actor)
      if history is None:
        history = sensor.unsqueeze(1).expand(-1, hl, -1).clone()
      else:
        history = torch.cat([history[:, 1:], sensor.unsqueeze(1)], dim=1)
      actions = actor(
        build_actor_obs_td({"velocity": ts.build_inference_goal_obs(twist)}, history)
      )
      obs, _, dones, _ = env.step(actions)
      if bool(dones.any()):
        obs = env.get_observations()
        history = None
        sim_ctx = None
      yaws.append(yaw)
      wz_acts.append(float(robot.data.root_link_ang_vel_w[0, 2].cpu()))
  env.close()
  yaws_u = np.unwrap(np.asarray(yaws))
  return {
    "wz_cmd": wz_cmd,
    "yaw_delta_deg": float(math.degrees(yaws_u[-1] - yaws_u[0])),
    "mean_wz_act": float(np.mean(wz_acts)),
    "duration_s": cfg.duration,
  }


def main(cfg: EvalYawCfg) -> None:
  configure_torch_backends()
  rows = [_rollout(cfg, w) for w in cfg.wz_rates]
  for r in rows:
    print(
      f"wz_cmd={r['wz_cmd']:+.2f}  yaw_delta={r['yaw_delta_deg']:+.1f} deg  "
      f"mean_wz_act={r['mean_wz_act']:+.4f}  over {r['duration_s']:.1f}s"
    )
  zero = next(r for r in rows if r["wz_cmd"] == 0.0)
  if cfg.max_zero_drift_deg is not None:
    if abs(zero["yaw_delta_deg"]) > cfg.max_zero_drift_deg:
      raise SystemExit(
        f"wz=0 yaw drift {zero['yaw_delta_deg']:+.1f} deg exceeds "
        f"--max-zero-drift-deg={cfg.max_zero_drift_deg}"
      )


if __name__ == "__main__":
  main(tyro.cli(EvalYawCfg))
