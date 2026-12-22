"""Register SuperMimic tasks.

The Genesis collector imports ``task_spec`` without mjlab. Registration runs
only when mjlab is installed, which is the MuJoCo training path.
"""

try:
  from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
except ModuleNotFoundError:
  load_rl_cfg = None
  register_mjlab_task = None

if register_mjlab_task is not None:
  from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg

  # We reuse the RL config from the base tracking task
  BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

  try:
    register_mjlab_task(
      task_id="SuperMimic-GenCoord-G1",
      env_cfg=gencoord_env_cfg(),
      play_env_cfg=gencoord_env_cfg(play=True),
      rl_cfg=load_rl_cfg(BASE_TASK_ID),
    )
  except ValueError:
    # Already registered
    pass

  try:
    register_mjlab_task(
      task_id="SuperMimic-MaxCoord-G1",
      env_cfg=maxcoord_env_cfg(),
      play_env_cfg=maxcoord_env_cfg(play=True),
      rl_cfg=load_rl_cfg(BASE_TASK_ID),
    )
  except ValueError:
    # Already registered
    pass
