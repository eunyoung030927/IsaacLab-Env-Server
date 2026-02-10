# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.direct.factory.factory_tasks_cfg import FactoryTask, GearMesh, NutThread, PegInsert


@configclass
class ForgeTask(FactoryTask):
    action_penalty_ee_scale: float = 0.0
    action_penalty_asset_scale: float = 0.001
    action_grad_penalty_scale: float = 0.1
    contact_penalty_scale: float = 0.05
    delay_until_ratio: float = 0.25
    contact_penalty_threshold_range = [5.0, 10.0]
    threading_progress_scale: float = 0.0  # Continuous reward for nut threading depth (nut_thread only).


@configclass
class ForgePegInsert(PegInsert, ForgeTask):
    contact_penalty_scale: float = 0.2


@configclass
class ForgeGearMesh(GearMesh, ForgeTask):
    contact_penalty_scale: float = 0.05


@configclass
class ForgeNutThread(NutThread, ForgeTask):
    contact_penalty_scale: float = 0.02  # Reduced: threading requires sustained contact.
    action_grad_penalty_scale: float = 0.02  # Reduced: allow sustained rotation for threading.
    threading_progress_scale: float = 15.0  # Continuous reward for threading depth.

    # step 2
    duration_s = 60.0
    success_threshold = 0.65

    # # step 3
    # duration_s = 120.0
    # success_threshold_2 = 0.95
