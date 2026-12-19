"""Register SuperMimic tasks."""

from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task

from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg, ufo_gencoord_env_cfg
from .ufo_robust import ufo_robust_env_cfg

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"
ROBUST_TASK_ID = "SuperMimic-GenCoord-G1-UFO-Robust"

for task_id, make_cfg in (
  (ROBUST_TASK_ID, ufo_robust_env_cfg),
  ("SuperMimic-GenCoord-G1", gencoord_env_cfg),
  ("SuperMimic-MaxCoord-G1", maxcoord_env_cfg),
  ("SuperMimic-GenCoord-G1-UFO", ufo_gencoord_env_cfg),
):
  if task_id not in list_tasks():
    register_mjlab_task(
      task_id=task_id,
      env_cfg=make_cfg(),
      play_env_cfg=make_cfg(play=True),
      rl_cfg=load_rl_cfg(BASE_TASK_ID),
    )
