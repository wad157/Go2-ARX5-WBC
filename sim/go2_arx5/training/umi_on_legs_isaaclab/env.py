"""Environment subclass for the official UMI-on-Legs reward scaling.

Official env.py:
    reward = sum(task rewards + constraint penalties + env rewards)
    if rewards.only_positive_rewards: reward = clip(reward, min=0.0)
    reward *= reward_dt_scale  # sim_dt * decimation = 0.02

Isaac Lab's reward manager returns the raw sum at the control rate, so the
clip and dt scaling are applied here.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv


class UmiManagerBasedRLEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv with the official only_positive_rewards and dt scale."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        # ManagerBasedRLEnv.step calls reward_manager.compute(dt) directly,
        # so apply the official clip/scale to the reward manager output.
        base_compute = self.reward_manager.compute
        only_positive = getattr(cfg, "umi_only_positive_rewards", True)
        dt_scale = getattr(cfg, "umi_reward_dt_scale", 0.02)

        def compute(dt):
            reward = base_compute(dt)
            if only_positive:
                reward = torch.clamp(reward, min=0.0)
            return reward * dt_scale

        self.reward_manager.compute = compute
        # Official runner init_at_random_ep_len: decorrelate initial resets.
        if getattr(cfg, "umi_init_at_random_ep_len", False):
            max_len = int(cfg.episode_length_s / self.step_dt)
            self.episode_length_buf = torch.randint(
                0, max_len, (self.num_envs,), device=self.device, dtype=self.episode_length_buf.dtype
            )
