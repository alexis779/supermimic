"""Tests for play/demo motion wrap helpers."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from supermimic.scripts.play_utils import disable_motion_wrap_teleport


class _FakeMotion:
  def __init__(self) -> None:
    self.motion_ends = torch.tensor([10, 25, 40])


class _FakeCmd:
  def __init__(self) -> None:
    self.cfg = SimpleNamespace(sampling_mode="start")
    self.motion = _FakeMotion()
    self.time_steps = torch.tensor([10, 25])  # exclusive ends → wrap
    self._pending_forward = True
    self.wrote_sim = False
    self.set_calls: list[torch.Tensor] = []

  def set_time_steps(self, env_ids, frames) -> None:
    self.time_steps[env_ids] = frames
    self.set_calls.append(frames.clone())

  def _write_reference_state_to_sim(self, *args, **kwargs) -> None:
    self.wrote_sim = True


class _FakeEnv:
  def __init__(self, cmd: _FakeCmd) -> None:
    self.unwrapped = SimpleNamespace(
      command_manager=SimpleNamespace(get_term=lambda _name: cmd)
    )


def test_disable_motion_wrap_teleport_rewinds_without_sim_write() -> None:
  cmd = _FakeCmd()
  env = _FakeEnv(cmd)
  disable_motion_wrap_teleport(env)

  env_ids = torch.tensor([0, 1])
  cmd._resample_command(env_ids)

  # Clip ends 10 and 25 rewind to starts 0 and 10.
  assert torch.equal(cmd.time_steps, torch.tensor([0, 10]))
  assert cmd.wrote_sim is False
  assert cmd._pending_forward is False
