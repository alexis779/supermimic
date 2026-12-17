"""Headless G1 azimuth-controller demo: speed + bearing → twist → rollout plot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.play_utils import disable_motion_wrap_teleport
from supermimic.tasks.task_spec import (
  build_actor_obs_td,
  cross_track_error_from_pose,
  speed_bearing_to_twist,
  yaw_from_quat,
)
from supermimic.utils.hf_artifacts import (
  download_hf_motions,
  download_model_dir,
  load_run_config,
)


@dataclass
class DemoConfig:
  hf_model: str = "alexis779/supermimic-g1-velocity-bones-walk-heading"
  hf_dataset: str | None = "alexis779/supermimic-motions"
  motion_file: str | None = None
  speed: float = 0.6
  bearing: float = 0.785398  # +45 deg
  heading_control_stiffness: float = 0.5
  cross_track_stiffness: float = 0.3
  steps: int = 400
  device: str | None = None
  out: Path = Path("/opt/cursor/artifacts/g1_azimuth_controller_demo.png")


def demo(task_id: str, cfg: DemoConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = False
  # Velocity demo: keep only time_out so motion-tracking falls don't dominate.
  for _term in list(env_cfg.terminations.keys()):
    if _term != "time_out":
      del env_cfg.terminations[_term]

  model_dir = download_model_dir(cfg.hf_model)
  run_config = load_run_config(model_dir)
  runner_cfg = load_runner_cfg(run_config)
  check_representation_matches(task_id, runner_cfg.representation)

  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  if cfg.motion_file is not None:
    command_term.motion_file = os.path.expanduser(cfg.motion_file)
  else:
    motion = download_hf_motions(cfg.hf_dataset or run_config.get("hf_dataset"))
    if motion is None:
      raise ValueError("Provide --motion-file or a dataset with motion.npz")
    command_term.motion_file = motion

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  # build_world_model() resets the env (and teleports onto a motion start). Patch
  # wrap teleports only after that so the initial pose is still a real walk frame.
  wm = build_world_model(runner_cfg, env, device)
  representation = wm.representation
  wm.load_bundle(torch.load(model_dir / "world_model.pt", map_location=device, weights_only=False))
  wm.dynamics.eval()

  actor = build_actor(runner_cfg, wm, device)
  actor.load_state_dict(torch.load(model_dir / "actor.pt", map_location=device, weights_only=False))
  actor.eval()
  actor.set_slot_mix({"velocity": 1.0})
  disable_motion_wrap_teleport(env)

  task_specs = {ts.name: ts for ts in actor.task_specs}
  if "velocity" not in task_specs:
    raise SystemExit(f"Actor has no velocity task; have {list(task_specs)}")
  ts = task_specs["velocity"]
  ang_range = (-3.14, 3.14)
  for spec in ts.goal_specs:
    if getattr(spec, "name", "").startswith("Ang Vel Z"):
      ang_range = (spec.min, spec.max)
      break

  xs: list[float] = []
  ys: list[float] = []
  yaws: list[float] = []
  bearings: list[float] = []
  heading_errs: list[float] = []
  history = None
  path_origin = None
  last_actions = None
  sim_ctx = None

  with torch.no_grad():
    obs = env.get_observations()
    for _step in range(cfg.steps):
      curr_gt = obs["full_state"]
      gt_aux = representation.extract_aux_state(curr_gt)
      yaw = yaw_from_quat(gt_aux[:, 3:7])
      speed = torch.full((gt_aux.shape[0],), cfg.speed, device=device)
      bearing = torch.full((gt_aux.shape[0],), cfg.bearing, device=device)
      root_xy = gt_aux[:, :2]
      if path_origin is None:
        path_origin = root_xy.detach().clone()
      cte = cross_track_error_from_pose(root_xy, path_origin, bearing)
      twist = speed_bearing_to_twist(
        speed,
        bearing,
        yaw,
        heading_control_stiffness=cfg.heading_control_stiffness,
        ang_vel_z_range=ang_range,
        cross_track_error=cte,
        cross_track_stiffness=cfg.cross_track_stiffness,
      )
      actor_goal = ts.build_inference_goal_obs(twist)

      if sim_ctx is None:
        sim_ctx = wm.sim_context.read(env.unwrapped)
      if last_actions is None:
        last_actions = torch.zeros(
          (1, wm.dynamics.num_actions), device=device, dtype=gt_aux.dtype
        )

      gt_rep = representation.represent(curr_gt)
      proprio = representation.actor_obs_mode == "proprio"
      sensor = representation.compute_actor_sensor(
        gt_rep,
        sim_ctx,
        sim_actor_obs=obs["actor"] if proprio else None,
      )
      hist_len = int(getattr(actor, "history_length", 1) or 1)
      if history is None:
        history = sensor.unsqueeze(1).repeat(1, hist_len, 1)
      else:
        history = torch.cat([history[:, 1:], sensor.unsqueeze(1)], dim=1)

      actor_obs = build_actor_obs_td({"velocity": actor_goal}, history)
      actions = actor(actor_obs)
      last_actions = actions.detach()
      step_out = env.step(actions)
      # mjlab wrapper returns (obs, rew, dones, extras) or 5-tuple variants.
      obs = step_out[0]
      dones = step_out[2]

      xs.append(float(gt_aux[0, 0].item()))
      ys.append(float(gt_aux[0, 1].item()))
      yaws.append(float(yaw[0].item()))
      bearings.append(cfg.bearing)
      err = float(torch.atan2(torch.sin(bearing - yaw), torch.cos(bearing - yaw))[0])
      heading_errs.append(err)

      # Episode timeouts should be rare in play (episode_length_s ~ 1e9); if one
      # does fire, keep rolling without wiping the continuous trajectory plot.
      if bool(dones.any()):
        obs = env.get_observations()
        history = None
        last_actions = None
        sim_ctx = None

  env.close()

  import matplotlib.pyplot as plt
  import numpy as np

  fig, axes = plt.subplots(1, 2, figsize=(11, 5))
  ax0, ax1 = axes
  ax0.plot(xs, ys, color="tab:blue", lw=1.5, label="root XY")
  ax0.scatter([xs[0]], [ys[0]], color="tab:green", s=40, zorder=3, label="start")
  ax0.scatter([xs[-1]], [ys[-1]], color="tab:red", s=40, zorder=3, label="end")
  # Desired bearing ray from start
  ray = 0.8
  ax0.arrow(
    xs[0],
    ys[0],
    ray * np.cos(cfg.bearing),
    ray * np.sin(cfg.bearing),
    width=0.01,
    head_width=0.08,
    color="tab:orange",
    length_includes_head=True,
    label=f"bearing {cfg.bearing:.2f} rad",
  )
  ax0.set_aspect("equal", adjustable="datalim")
  ax0.set_xlabel("x (m)")
  ax0.set_ylabel("y (m)")
  ax0.set_title(f"Azimuth path (speed={cfg.speed:.2f} m/s)")
  ax0.grid(True, alpha=0.3)
  ax0.legend(loc="best")

  t = np.arange(len(yaws))
  ax1.plot(t, yaws, label="robot yaw", color="tab:blue")
  ax1.plot(t, bearings, label="commanded bearing", color="tab:orange", ls="--")
  ax1.set_xlabel("step")
  ax1.set_ylabel("rad")
  ax1.set_title(f"Heading track | mean |err|={np.mean(np.abs(heading_errs)):.3f}")
  ax1.grid(True, alpha=0.3)
  ax1.legend(loc="best")

  fig.tight_layout()
  cfg.out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(cfg.out, dpi=140)
  print(f"[INFO] Wrote {cfg.out}")
  print(
    f"[INFO] steps={len(yaws)} mean_|heading_err|={np.mean(np.abs(heading_errs)):.4f} "
    f"final_yaw={yaws[-1]:.3f} bearing={cfg.bearing:.3f}"
  )


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(DemoConfig, args=remaining_args, config=mjlab.TYRO_FLAGS)
  demo(chosen_task, args)


if __name__ == "__main__":
  main()
