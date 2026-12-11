"""RSL-RL PPO configuration matching the official UMI-on-Legs runner.

Official sources:
    mani-centric-wbc/config/runner/on_policy_runner.yaml
    mani-centric-wbc/config/runner/alg/ppo.yaml
    mani-centric-wbc/config/runner/alg/actor_critic/{actor,critic}/default.yaml
    mani-centric-wbc/config/train.yaml
"""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class Go2ARX5FixedLocomotion6dPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 0
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 2000
    experiment_name = "combo_go2ARX5_fixed_locomotion6d"
    # Official actor uses the policy observation; critic uses privileged state.
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.2,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[128, 64, 32],
        critic_hidden_dims=[128, 64, 32],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=32,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.9,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go2ARX5FixedExtremeLocomotion6dPPORunnerCfg(
    Go2ARX5FixedLocomotion6dPPORunnerCfg
):
    experiment_name = "combo_go2ARX5_fixed_extreme_locomotion6d"
