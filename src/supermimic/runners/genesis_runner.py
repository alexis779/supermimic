"""Train the world model and actor on transitions collected in Genesis.

The learner is the same one the MuJoCo runner uses. This module only replaces
the collector: it steps :class:`GenesisPhysics`, reads ``full_state``, and
scores the logged reward from that state and the motion clip. The imagination
reward still comes from ``tracking_reward`` inside the world-model env.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from supermimic.utils.lab_math import install_mjlab_math_shim

install_mjlab_math_shim()

import torch
from tensordict import TensorDict

from supermimic.envs.g1_constants import (
    ANCHOR_ORI_THRESHOLD,
    ANCHOR_POS_THRESHOLD,
    COM_RANGES,
    ENCODER_BIAS_RANGE,
    FRICTION_RANGE,
    G1_XML,
)
from supermimic.envs.genesis import GenesisPhysics
from supermimic.envs.motion_clip import MotionClip
from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.policy_learner import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import create_representation
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import (
    TasksCfg,
    VelocityTaskCfg,
    build_actor_obs_td,
    resolve_task_specs,
)
from supermimic.utils.lab_math import quat_apply_inverse
from supermimic.utils.reward_log import RewardLog, reward_terms_from_state


class _Ratio:
    def __init__(self, ratio: float) -> None:
        self._ratio = ratio
        self._prev: int | None = None

    def __call__(self, step: int) -> int:
        step = int(step)
        if self._ratio == 0:
            return 0
        if self._ratio < 0:
            return 1
        if self._prev is None:
            self._prev = step
            return 1
        repeats = int((step - self._prev) * self._ratio)
        self._prev += repeats / self._ratio
        return repeats


class _Threshold:
    def __init__(self, threshold: float) -> None:
        self.params = {"threshold": threshold}


class _MotionTerm:
    def __init__(self, motion: MotionClip) -> None:
        self.motion = motion
        self.motion_anchor_body_index = 0


class _CommandManager:
    def __init__(self, motion: MotionClip) -> None:
        self._term = _MotionTerm(motion)

    def get_term(self, name: str) -> _MotionTerm:
        if name != "motion":
            raise KeyError(name)
        return self._term


class _WmAdapter:
    """The slice of a manager env ``WorldModelEnv`` reads off the collector."""

    def __init__(self, physics: GenesisPhysics, motion: MotionClip) -> None:
        self.unwrapped = self
        self.step_dt = physics.step_dt
        self.command_manager = _CommandManager(motion)
        self.cfg = type("Cfg", (), {})()
        self.cfg.terminations = {
            "anchor_pos": _Threshold(ANCHOR_POS_THRESHOLD),
            "anchor_ori": _Threshold(ANCHOR_ORI_THRESHOLD),
        }


def _sim_context(physics: GenesisPhysics, device: str) -> SimContext:
    class _Spec:
        def __init__(self, name: str, dim: int) -> None:
            self.name = name
            self.dim = dim

    ranges = [FRICTION_RANGE, *COM_RANGES, *([ENCODER_BIAS_RANGE] * physics.num_joints)]
    specs = [
        _Spec("foot_friction", 1),
        _Spec("base_com", 3),
        _Spec("encoder_bias", physics.num_joints),
    ]
    return SimContext(specs, ranges).to(device)


@dataclass
class GenesisTrainCfg:
    run_name: str = "g1-velocity-bones-walk"
    num_envs: int = 4
    max_iterations: int = 50
    max_minutes: float = 20.0
    log_interval: int = 1
    save_interval: int = 25
    buffer_size: int = 1000
    replay_ratio: float = 16.0
    latent_dim: int = 32
    actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 128)
    dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    latent_bc_weight: float = 1e-1
    history_length: int = 1
    fall_z: float = 0.4
    episode_s: float = 10.0
    slot_mix: dict[str, float] = field(
        default_factory=lambda: {"motion": 0.0, "velocity": 1.0}
    )
    wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
    policy: ActorCriticPolicyLearnerCfg = field(
        default_factory=ActorCriticPolicyLearnerCfg
    )
    tasks: TasksCfg = field(default_factory=TasksCfg)
    warmstart: Path | None = None
    warmstart_policy: bool = False
    hf_model_repo: str | None = None


class GenesisCollector:
    """Collect in Genesis and train the shared world model and actor."""

    def __init__(
        self,
        physics: GenesisPhysics,
        motion: MotionClip,
        cfg: GenesisTrainCfg,
        device: str,
    ):
        if tuple(motion.joint_names) != tuple(physics.joint_names):
            raise RuntimeError("motion joint order does not match the Genesis robot")
        self.physics = physics
        self.motion = motion
        self.cfg = cfg
        self.device = device
        self.num_envs = physics.num_envs
        self._episode_steps = max(1, round(cfg.episode_s / physics.step_dt))

        full_dim = 13 + 2 * physics.num_joints
        aux = torch.zeros(1, 7, device=device)
        aux[0, 3] = 1.0
        times = torch.zeros(1, dtype=torch.long, device=device)
        # Size the goal from one real frame. create_representation needs the dim.
        representation = create_representation(
            "gencoord",
            full_dim,
            physics.num_joints,
            physics.step_dt,
            physics.decimation,
            physics.default_joint_pos().to(device),
            actor_obs_mode="rep_state",
        ).to(device)
        self._sim_context = _sim_context(physics, device)
        representation.bind(physics, self._sim_context)
        representation.fk = motion.fk
        wm_goal, _ = representation.compute_wm_goal(motion, times, aux)
        num_goals = int(wm_goal.shape[-1])

        self._representation = representation
        self._dynamics = Dynamics(
            representation,
            physics.num_joints,
            self._sim_context.output_dim,
            physics.action_scale().to(device),
            physics.action_offset().to(device),
            hidden_dims=cfg.dynamics_hidden_dims,
        ).to(device)
        task_specs = resolve_task_specs(cfg.tasks, representation, num_goals, device)
        self._task_specs = task_specs
        self._actor = MultiEncoderAE(
            obs_dim=representation.rep_state_dim,
            action_dim=physics.num_joints,
            task_specs=task_specs,
            slot_mix=cfg.slot_mix,
            latent_dim=cfg.latent_dim,
            hidden_dims=cfg.actor_hidden_dims,
            latent_bc_weight=cfg.latent_bc_weight,
            history_length=cfg.history_length,
        ).to(device)
        critic_dim = representation.rep_state_dim + num_goals + self._sim_context.output_dim
        self._critic = build_mlp(critic_dim, cfg.critic_hidden_dims, 1).to(device)
        if cfg.warmstart is not None:
            self._load_warmstart(cfg.warmstart, cfg.warmstart_policy)

        self._replay = ReplayBuffer(
            schema={
                "state": FieldSpec(representation.full_state_dim),
                "action": FieldSpec(physics.num_joints),
                "prev_action": FieldSpec(physics.num_joints),
                "motion_time": FieldSpec(dtype=torch.long),
                "terminated": FieldSpec(dtype=torch.bool),
                "truncated": FieldSpec(dtype=torch.bool),
                "sim_ctx": FieldSpec(self._sim_context.output_dim),
            },
            buffer_size=cfg.buffer_size,
            num_envs=self.num_envs,
            device=device,
        )
        self._wm_learner = WorldModelLearner(
            self._dynamics, representation, cfg.wm, device=device
        )
        adapter = _WmAdapter(physics, motion)
        self._wm_env = WorldModelEnv(
            dynamics=self._dynamics,
            representation=representation,
            env=adapter,
            task_specs=task_specs,
            history_length=cfg.history_length,
            termination_softness=0.05,
        )
        self._policy = ActorCriticPolicyLearner(
            self._actor, self._critic, self._wm_env, cfg.policy, device=device
        )
        self._motion_times = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self._prev_action = torch.zeros(self.num_envs, physics.num_joints, device=device)
        self._ep_len = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self._pending: list[TensorDict] = []
        self._window_falls = 0
        self._window_steps = 0
        self._window_lengths: list[int] = []
        self._reward_log = RewardLog()
        self._reset_envs(torch.arange(self.num_envs, device=device))

    def _load_warmstart(self, path: Path, policy: bool) -> None:
        path = Path(path)
        bundle = torch.load(path / "world_model.pt", map_location=self.device, weights_only=False)
        self._dynamics.load_state_dict(bundle["dynamics"])
        self._sim_context.load_state_dict(bundle["sim_context"])
        print(f"[INFO] Warm-started world model from {path}")
        if not policy:
            return
        actor = torch.load(path / "actor.pt", map_location=self.device, weights_only=False)
        self._actor.load_state_dict(actor)
        critic_path = path / "critic.pt"
        if critic_path.is_file():
            self._critic.load_state_dict(
                torch.load(critic_path, map_location=self.device, weights_only=False)
            )
        print(f"[INFO] Warm-started policy from {path}")

    def _sample_frames(self, count: int) -> torch.Tensor:
        return torch.randint(0, self.motion.time_step_total, (count,), device=self.device)

    def _reset_envs(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        frames = self._sample_frames(int(env_ids.shape[0]))
        self._motion_times[env_ids] = frames
        root = self.motion.root_pos_w[frames].clone()
        # The clip's xy is an arbitrary world origin. Keep height and face the clip's yaw.
        root[:, :2] = 0.0
        self.physics.write_state(
            env_ids,
            root,
            self.motion.root_quat_w[frames],
            self.motion.joint_pos[frames],
            self.motion.root_lin_vel_w[frames],
            self.motion.root_ang_vel_w[frames],
            self.motion.joint_vel[frames],
        )
        self._prev_action[env_ids] = 0.0
        self._ep_len[env_ids] = 0

    def _clip_ended(self, times: torch.Tensor) -> torch.Tensor:
        nxt = times + 1
        ends = self.motion.motion_ends
        pos = torch.searchsorted(ends, nxt).clamp(max=ends.numel() - 1)
        return ends[pos] == nxt

    def _command_reward(self, state: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        quat = state[:, 3:7]
        lin = state[:, 7 + self.physics.num_joints : 10 + self.physics.num_joints]
        ang = state[:, 10 + self.physics.num_joints : 13 + self.physics.num_joints]
        v_b = quat_apply_inverse(quat, lin)
        w_b = quat_apply_inverse(quat, ang)
        lin_err = (v_b[:, 0] - command[:, 0]) ** 2 + (v_b[:, 1] - command[:, 1]) ** 2
        wz_err = (w_b[:, 2] - command[:, 2]) ** 2
        return torch.exp(-lin_err / 0.25) + 1.5 * torch.exp(-wz_err / 0.16)

    def step(self) -> tuple[int, float]:
        physics = self.physics
        state = physics.full_state()
        rep = self._representation.represent(state)
        aux = self._representation.extract_aux_state(state)
        sim_ctx = self._sim_context.read(physics)
        _, motion_goal = self._representation.compute_wm_goal(
            self.motion, self._motion_times, aux
        )
        velocity = self._task_specs[1].extract_training_goal(
            self.motion, self._motion_times, aux
        )
        actor_td = build_actor_obs_td(
            {"motion": motion_goal, "velocity": velocity},
            rep.unsqueeze(1),
        )
        self._actor.eval()
        with torch.no_grad():
            actions = self._actor(actor_td)
        reward = self._command_reward(state, velocity)
        self._pending.append(actor_td.detach())

        physics.step(actions)
        nxt = physics.full_state()
        self._reward_log.add(
            reward_terms_from_state(
                self._representation,
                self.motion,
                nxt,
                actions,
                self._prev_action,
                self._motion_times.clamp(max=self.motion.time_step_total - 1),
                velocity,
            )
        )
        fell = nxt[:, 2] < self.cfg.fall_z
        self._ep_len += 1
        timed_out = self._ep_len >= self._episode_steps
        clip_end = self._clip_ended(self._motion_times)
        truncated = timed_out | clip_end
        terminated = fell & ~truncated
        self._replay.insert(
            TensorDict(
                {
                    "state": state,
                    "action": actions,
                    "prev_action": self._prev_action,
                    "motion_time": self._motion_times,
                    "terminated": terminated,
                    "truncated": truncated,
                    "sim_ctx": sim_ctx,
                },
                batch_size=[self.num_envs],
            )
        )
        self._prev_action = actions.detach()
        done = fell | truncated
        self._window_falls += int(fell.sum().item())
        self._window_steps += self.num_envs
        if bool(done.any()):
            self._window_lengths.extend(self._ep_len[done].detach().cpu().tolist())
        stay = ~done
        self._motion_times = torch.where(stay, self._motion_times + 1, self._motion_times)
        self._reset_envs(done.nonzero(as_tuple=False).flatten())
        return self.num_envs, float(reward.mean())

    def _flush_normalization(self) -> None:
        if not self._pending:
            return
        # Copy first. Clearing the live list would also empty an alias, and the
        # actor normalizer would never see a sample.
        actor_inputs = list(self._pending)
        self._pending.clear()
        self._actor.train()
        for actor_td in actor_inputs:
            self._actor.update_normalization(actor_td)

    def _learn_once(self) -> dict[str, float]:
        if self._replay.num_transitions < self.cfg.wm.horizon:
            return {}
        # Dynamics normalizer sees the transitions gathered since the last update.
        batch = self._replay.sample(1, min(256, self.num_envs * self._replay.num_transitions))
        self._wm_learner.update_normalization(batch["state"], batch["action"])
        data = (
            self._replay.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
            for _ in range(self.cfg.wm.num_batches)
        )
        starts = (
            sample_start(self._replay, self.cfg.history_length, self.cfg.policy.batch_size)
            for _ in range(self.cfg.policy.num_batches)
        )
        logs = {}
        logs.update(self._wm_learner.update(data))
        logs.update(self._policy.update(starts))
        return {key: float(value) for key, value in logs.items()}

    def run(self, log_dir: Path) -> Path:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "collector": "genesis",
                    "run_name": self.cfg.run_name,
                    "num_envs": self.num_envs,
                    "max_iterations": self.cfg.max_iterations,
                    "max_minutes": self.cfg.max_minutes,
                    "motion_frames": self.motion.time_step_total,
                    "warmstart": None if self.cfg.warmstart is None else str(self.cfg.warmstart),
                    "slot_mix": self.cfg.slot_mix,
                    "wz_zero_prob": self.cfg.tasks.velocity.wz_zero_prob,
                    "wz_turn_prob": self.cfg.tasks.velocity.wz_turn_prob,
                    "command_noise": list(self.cfg.tasks.velocity.command_noise),
                },
                indent=2,
            )
        )
        updates = _Ratio(
            self.num_envs
            / self.cfg.wm.num_batches
            / self.cfg.wm.batch_size
            / self.cfg.wm.horizon
            * self.cfg.replay_ratio
        )
        print(
            f"[INFO] Genesis collector: {self.num_envs} envs, "
            f"{self.cfg.max_iterations} iterations or {self.cfg.max_minutes:g} min, "
            f"logging to {log_dir}"
        )
        started = time.time()
        reward_sum = 0.0
        reward_n = 0
        for step in range(self.cfg.max_iterations):
            if (time.time() - started) / 60.0 >= self.cfg.max_minutes:
                print(f"[INFO] Hit the {self.cfg.max_minutes:g} min cap at iteration {step}")
                break
            _, reward = self.step()
            reward_sum += reward
            reward_n += 1
            self._flush_normalization()
            logs: dict[str, float] = {}
            for _ in range(updates(step)):
                logs.update(self._learn_once())
            if step % self.cfg.log_interval == 0:
                elapsed = time.time() - started
                mean_reward = reward_sum / max(reward_n, 1)
                fall_rate = self._window_falls / max(self._window_steps, 1)
                mean_length = (
                    sum(self._window_lengths) / len(self._window_lengths)
                    if self._window_lengths
                    else float("nan")
                )
                print(
                    f"iter {step}  reward {mean_reward:.3f}  "
                    f"fall {fall_rate:.4f}  ep_len {mean_length:.1f}  "
                    f"steps/s {((step + 1) * self.num_envs) / max(elapsed, 1e-6):.1f}  "
                    + " ".join(f"{key}={value:.4f}" for key, value in logs.items()),
                    flush=True,
                )
                with (log_dir / "metrics.jsonl").open("a") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "iter": step,
                                "reward": mean_reward,
                                "fall_rate": fall_rate,
                                "episode_length": mean_length,
                                "elapsed_s": elapsed,
                                **self._reward_log.flush(),
                                **logs,
                            }
                        )
                        + "\n"
                    )
                reward_sum = 0.0
                reward_n = 0
                self._window_falls = 0
                self._window_steps = 0
                self._window_lengths = []
            if step % self.cfg.save_interval == 0:
                self.save(log_dir)
        self.save(log_dir)
        return log_dir

    def save(self, log_dir: Path) -> None:
        torch.save(
            {
                "dynamics": self._dynamics.state_dict(),
                "sim_context": self._sim_context.state_dict(),
            },
            log_dir / "world_model.pt",
        )
        torch.save(self._actor.state_dict(), log_dir / "actor.pt")
        torch.save(self._critic.state_dict(), log_dir / "critic.pt")
        if self.cfg.hf_model_repo:
            self._upload(log_dir)

    def _upload(self, log_dir: Path) -> None:
        from huggingface_hub import HfApi

        repo = self.cfg.hf_model_repo
        api = HfApi()
        api.create_repo(repo, exist_ok=True, repo_type="model")
        api.upload_folder(folder_path=str(log_dir), repo_id=repo, repo_type="model")
        print(f"[INFO] Uploaded {log_dir} to {repo}", flush=True)


def make_log_dir(run_name: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("logs") / "genesis" / run_name / stamp
