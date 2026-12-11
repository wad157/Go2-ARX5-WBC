"""Isaac Lab bridge for the official UMI-on-Legs Go2+ARX5 WBC.

Official task ids:
    combo_go2ARX5_fixed_locomotion6d
    combo_go2ARX5_fixed_extreme_locomotion6d
Official asset:           go2ARX5_fixedarm
Official controller:      PositionControllerWithExtraFixedAction
Official command:         locomotion6d
"""

from __future__ import annotations

import gymnasium as gym

from . import agents

gym.register(
    id="combo_go2ARX5_fixed_locomotion6d",
    entry_point="umi_on_legs_isaaclab.env:UmiManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Go2ARX5FixedLocomotion6dEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:Go2ARX5FixedLocomotion6dPPORunnerCfg"
        ),
    },
)

gym.register(
    id="combo_go2ARX5_fixed_extreme_locomotion6d",
    entry_point="umi_on_legs_isaaclab.env:UmiManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Go2ARX5FixedExtremeLocomotion6dEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:Go2ARX5FixedExtremeLocomotion6dPPORunnerCfg"
        ),
    },
)
