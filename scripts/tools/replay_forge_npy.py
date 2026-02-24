# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Replay Forge .npy dataset actions in simulation for quick inspection."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher


# add argparse arguments
parser = argparse.ArgumentParser(description="Replay Forge .npy dataset in Isaac Lab.")
parser.add_argument(
    "--dataset_dir",
    type=str,
    default="/workspace/isaaclab/datasets/forge/PegInsert",
    help="Directory with observations.npy/actions.npy/dones.npy.",
)
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-Forge-PegInsert-Direct-v0",
    help="Task id to simulate.",
)
parser.add_argument("--start_index", type=int, default=0, help="Start index into the dataset arrays.")
parser.add_argument(
    "--max_steps",
    type=int,
    default=-1,
    help="Maximum number of steps to replay. Use -1 to replay to the end.",
)
parser.add_argument(
    "--max_episode_length",
    type=int,
    default=-1,
    help="Maximum steps per episode before a manual reset. Use -1 to disable.",
)
parser.add_argument(
    "--episodes",
    type=int,
    default=-1,
    help="Maximum number of episodes (based on done=1) to replay. Use -1 to disable.",
)
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch the simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import numpy as np
import torch
import gymnasium as gym

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def _load_npy(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing dataset file: {path}")
    return np.load(path)


def main() -> None:
    dataset_dir = args_cli.dataset_dir
    actions = _load_npy(os.path.join(dataset_dir, "actions.npy"))
    dones = _load_npy(os.path.join(dataset_dir, "dones.npy"))

    if actions.shape[0] != dones.shape[0]:
        raise ValueError("actions.npy and dones.npy must have the same length.")

    start_index = max(0, args_cli.start_index)
    end_index = actions.shape[0] if args_cli.max_steps < 0 else min(actions.shape[0], start_index + args_cli.max_steps)

    if start_index >= end_index:
        raise ValueError("start_index must be smaller than the replay end index.")

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=not args_cli.disable_fabric)
    # Disable recorders and terminations to avoid auto-resets during replay.
    env_cfg.recorders = {}
    env_cfg.terminations = {}

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    obs, _ = env.reset()

    episode_count = 0
    episode_step = 0

    print("[INFO] Replaying dataset:")
    print(f"  dataset_dir: {dataset_dir}")
    print(f"  task: {args_cli.task}")
    print(f"  steps: {start_index} -> {end_index - 1} ({end_index - start_index} steps)")

    with torch.inference_mode():
        idx = start_index
        while simulation_app.is_running() and not simulation_app.is_exiting() and idx < end_index:
            action = torch.from_numpy(actions[idx]).to(env.device).reshape(1, -1)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_step += 1

            done_flag = bool(dones[idx] > 0.5)
            if done_flag:
                episode_count += 1
                print(f"[INFO] done=1 at index={idx}, episode={episode_count}")
                env.reset()
                episode_step = 0

            if args_cli.max_episode_length > 0 and episode_step >= args_cli.max_episode_length:
                episode_count += 1
                print(f"[INFO] max_episode_length reached at index={idx}, episode={episode_count}")
                env.reset()
                episode_step = 0

            if args_cli.episodes > 0 and episode_count >= args_cli.episodes:
                break

            idx += 1

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
