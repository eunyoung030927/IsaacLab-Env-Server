# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Randomization scaling for Forge training.

Scales randomization ranges by a given factor.
scale=1.0 → no change, scale=1.4 → +40% randomization.

Values that are 0.0 stay 0.0 (preserves per-task physical constraints).
fixed_asset_init_orn_range_deg is never touched (task-specific kinematic limit).
"""


def apply_rand_scale(env_cfg, scale: float):
    """Apply difficulty scaling to env_cfg randomization ranges."""
    if scale == 1.0:
        return

    # --- A. Initial pose/position noise ---
    env_cfg.task.fixed_asset_init_pos_noise = [
        x * scale for x in env_cfg.task.fixed_asset_init_pos_noise
    ]
    env_cfg.task.hand_init_pos_noise = [
        x * scale for x in env_cfg.task.hand_init_pos_noise
    ]
    env_cfg.task.hand_init_orn_noise = [
        x * scale if x != 0.0 else 0.0
        for x in env_cfg.task.hand_init_orn_noise
    ]
    env_cfg.task.held_asset_pos_noise = [
        x * scale if x != 0.0 else 0.0
        for x in env_cfg.task.held_asset_pos_noise
    ]
