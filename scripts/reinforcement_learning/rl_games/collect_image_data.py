# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to collect demonstration data WITH IMAGES from a trained RL-Games agent for BC training.

This extends collect_data.py by adding wrist and table camera image capture.
Cameras are configured at runtime so the base training configs are unaffected.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Collect image demonstrations from a trained RL-Games agent.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rl_games_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_last_checkpoint",
    action="store_true",
    help="When no checkpoint provided, use the last saved model. Otherwise use the best saved model.",
)
# Data collection arguments
parser.add_argument("--num_demos", type=int, default=100, help="Number of successful demonstrations to collect.")
parser.add_argument("--max_episode_length", type=int, default=500, help="Maximum steps per episode.")
parser.add_argument(
    "--dataset_dir", type=str, default="./datasets/rl_image_demos", help="Output directory for the dataset."
)
parser.add_argument(
    "--success_only", action="store_true", default=True, help="Only save successful episodes."
)
parser.add_argument(
    "--terminate_on_success",
    action="store_true",
    default=False,
    help="Reset environments immediately when success is detected (Factory/Forge).",
)
parser.add_argument(
    "--min_reward",
    type=float,
    default=None,
    help="Minimum cumulative reward threshold. Episodes below this are discarded.",
)
# Image settings
parser.add_argument("--image_width", type=int, default=84, help="Camera image width.")
parser.add_argument("--image_height", type=int, default=84, help="Camera image height.")
parser.add_argument("--save_depth", action="store_true", default=False, help="Also save depth images.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()

# Force enable_cameras for RTX sensor rendering
args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import math
import numpy as np
import os
import random
import torch

from rl_games.common import env_configurations, vecenv
from rl_games.common.player import BasePlayer
from rl_games.torch_runner import Runner

import isaaclab.sim as sim_utils
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.sensors import CameraCfg
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


class ImageDemoCollector:
    """Collects demonstration data including images from a trained agent."""

    def __init__(self, dataset_dir: str, env_name: str, save_depth: bool = False,
                 obs_structure=None, state_structure=None):
        self.dataset_dir = dataset_dir
        self.env_name = env_name
        self.save_depth = save_depth
        self.obs_structure = obs_structure
        self.state_structure = state_structure

        os.makedirs(dataset_dir, exist_ok=True)

        # Global data buffers
        self.all_obs = []
        self.all_next_obs = []
        self.all_states = []
        self.all_next_states = []
        self.all_actions = []
        self.all_rewards = []
        self.all_dones = []
        # Image buffers (per-episode lists of arrays)
        self.all_wrist_rgb = []
        self.all_table_rgb = []
        self.all_wrist_depth = []
        self.all_table_depth = []

        # Episode buffers per env
        self.episode_obs = {}
        self.episode_states = {}
        self.episode_actions = {}
        self.episode_rewards = {}
        self.episode_dones = {}
        self.episode_wrist_rgb = {}
        self.episode_table_rgb = {}
        self.episode_wrist_depth = {}
        self.episode_table_depth = {}

        # Statistics
        self.total_demos = 0
        self.total_success = 0
        self.total_failures = 0
        self.total_transitions = 0

    def reset_episode_buffer(self, env_id: int):
        self.episode_obs[env_id] = []
        self.episode_states[env_id] = []
        self.episode_actions[env_id] = []
        self.episode_rewards[env_id] = []
        self.episode_dones[env_id] = []
        self.episode_wrist_rgb[env_id] = []
        self.episode_table_rgb[env_id] = []
        self.episode_wrist_depth[env_id] = []
        self.episode_table_depth[env_id] = []

    def add_step(self, env_id: int, obs, state, action, reward, done,
                 wrist_rgb=None, table_rgb=None, wrist_depth=None, table_depth=None):
        if env_id not in self.episode_obs:
            self.reset_episode_buffer(env_id)

        self.episode_obs[env_id].append(obs)
        self.episode_states[env_id].append(state)
        self.episode_actions[env_id].append(action)
        self.episode_rewards[env_id].append(reward)
        self.episode_dones[env_id].append(done)
        if wrist_rgb is not None:
            self.episode_wrist_rgb[env_id].append(wrist_rgb)
        if table_rgb is not None:
            self.episode_table_rgb[env_id].append(table_rgb)
        if wrist_depth is not None:
            self.episode_wrist_depth[env_id].append(wrist_depth)
        if table_depth is not None:
            self.episode_table_depth[env_id].append(table_depth)

    def save_episode(self, env_id: int, success: bool = True):
        if env_id not in self.episode_obs or len(self.episode_obs[env_id]) < 2:
            return False

        obs_array = np.array(self.episode_obs[env_id])
        states_array = np.array(self.episode_states[env_id])
        actions_array = np.array(self.episode_actions[env_id])
        rewards_array = np.array(self.episode_rewards[env_id])

        num_transitions = len(obs_array) - 1
        for i in range(num_transitions):
            self.all_obs.append(obs_array[i])
            self.all_next_obs.append(obs_array[i + 1])
            self.all_states.append(states_array[i])
            self.all_next_states.append(states_array[i + 1])
            self.all_actions.append(actions_array[i])
            self.all_rewards.append(rewards_array[i])
            self.all_dones.append(1.0 if i == num_transitions - 1 else 0.0)

        # Save images for this episode (all steps including last)
        if self.episode_wrist_rgb[env_id]:
            self.all_wrist_rgb.append(np.array(self.episode_wrist_rgb[env_id]))
        if self.episode_table_rgb[env_id]:
            self.all_table_rgb.append(np.array(self.episode_table_rgb[env_id]))
        if self.save_depth:
            if self.episode_wrist_depth[env_id]:
                self.all_wrist_depth.append(np.array(self.episode_wrist_depth[env_id]))
            if self.episode_table_depth[env_id]:
                self.all_table_depth.append(np.array(self.episode_table_depth[env_id]))

        self.total_transitions += num_transitions
        self.total_demos += 1
        if success:
            self.total_success += 1
        else:
            self.total_failures += 1

        self.reset_episode_buffer(env_id)
        return True

    def save_to_disk(self):
        if len(self.all_obs) == 0:
            print("[WARNING] No data to save!")
            return

        # Save numerical data
        obs = np.array(self.all_obs, dtype=np.float32)
        next_obs = np.array(self.all_next_obs, dtype=np.float32)
        states = np.array(self.all_states, dtype=np.float32)
        next_states = np.array(self.all_next_states, dtype=np.float32)
        actions = np.array(self.all_actions, dtype=np.float32)
        rewards = np.array(self.all_rewards, dtype=np.float32)
        dones = np.array(self.all_dones, dtype=np.float32)

        np.save(os.path.join(self.dataset_dir, "observations.npy"), obs)
        np.save(os.path.join(self.dataset_dir, "next_observations.npy"), next_obs)
        np.save(os.path.join(self.dataset_dir, "actions.npy"), actions)
        np.save(os.path.join(self.dataset_dir, "rewards.npy"), rewards)
        np.save(os.path.join(self.dataset_dir, "dones.npy"), dones)

        print(f"\n[INFO] Saved numerical data to: {self.dataset_dir}")
        print(f"  - observations.npy: {obs.shape}")
        print(f"  - next_observations.npy: {next_obs.shape}")
        print(f"  - actions.npy: {actions.shape}")
        print(f"  - rewards.npy: {rewards.shape}")
        print(f"  - dones.npy: {dones.shape}")

        # Save structured obs/state npz
        state_dict = {}
        if self.obs_structure:
            obs_detail = self._split_array(obs, self.obs_structure)
            next_obs_detail = self._split_array(next_obs, self.obs_structure)
            for k, v in obs_detail.items():
                state_dict[f"obs/{k}"] = v
            for k, v in next_obs_detail.items():
                state_dict[f"next_obs/{k}"] = v
        else:
            state_dict["obs"] = obs
            state_dict["next_obs"] = next_obs

        if self.state_structure:
            states_detail = self._split_array(states, self.state_structure)
            next_states_detail = self._split_array(next_states, self.state_structure)
            for k, v in states_detail.items():
                state_dict[f"state/{k}"] = v
            for k, v in next_states_detail.items():
                state_dict[f"next_state/{k}"] = v
        else:
            state_dict["state"] = states
            state_dict["next_state"] = next_states

        np.savez(os.path.join(self.dataset_dir, "states.npz"), **state_dict)
        print(f"  - states.npz keys: {list(state_dict.keys())}")

        # Save image data as per-episode .npz files in subdirectories
        img_dir = os.path.join(self.dataset_dir, "images")
        os.makedirs(img_dir, exist_ok=True)

        # Save episode index mapping (which transitions belong to which episode)
        episode_lengths = []
        if self.all_wrist_rgb:
            for ep_idx, ep_imgs in enumerate(self.all_wrist_rgb):
                episode_lengths.append(len(ep_imgs))
                ep_data = {"wrist_rgb": ep_imgs}
                if ep_idx < len(self.all_table_rgb):
                    ep_data["table_rgb"] = self.all_table_rgb[ep_idx]
                if self.save_depth:
                    if ep_idx < len(self.all_wrist_depth):
                        ep_data["wrist_depth"] = self.all_wrist_depth[ep_idx]
                    if ep_idx < len(self.all_table_depth):
                        ep_data["table_depth"] = self.all_table_depth[ep_idx]
                np.savez_compressed(os.path.join(img_dir, f"episode_{ep_idx:05d}.npz"), **ep_data)

            print(f"\n[INFO] Saved {len(self.all_wrist_rgb)} episodes of image data to: {img_dir}")
            if episode_lengths:
                total_frames = sum(episode_lengths)
                print(f"  - Total image frames: {total_frames}")
                print(f"  - Avg frames/episode: {total_frames / len(episode_lengths):.1f}")
                if self.all_wrist_rgb:
                    print(f"  - Image shape (wrist): {self.all_wrist_rgb[0].shape[1:]}")
                if self.all_table_rgb:
                    print(f"  - Image shape (table): {self.all_table_rgb[0].shape[1:]}")

        # Save episode lengths for alignment
        np.save(os.path.join(self.dataset_dir, "episode_lengths.npy"), np.array(episode_lengths, dtype=np.int32))

    def _split_array(self, arr, structure):
        result = {}
        idx = 0
        for key, dim in structure:
            result[key] = arr[:, idx:idx + dim]
            idx += dim
        return result

    def get_stats(self):
        return {
            "total_demos": self.total_demos,
            "total_success": self.total_success,
            "total_failures": self.total_failures,
            "total_transitions": self.total_transitions,
        }


def get_obs_state_structure(env):
    """Try to extract obs/state key-dim structure from the environment."""
    unwrapped = env.unwrapped
    obs_structure = None
    state_structure = None

    if hasattr(unwrapped, 'cfg'):
        cfg = unwrapped.cfg
        if hasattr(cfg, 'obs_order') and hasattr(cfg, 'state_order'):
            try:
                from isaaclab_tasks.direct.factory.factory_env_cfg import OBS_DIM_CFG, STATE_DIM_CFG
                action_dim = cfg.action_space
                dim_cfg = {**OBS_DIM_CFG, **STATE_DIM_CFG, "prev_actions": action_dim}
                obs_structure = [(k, dim_cfg[k]) for k in cfg.obs_order + ["prev_actions"]]
                state_structure = [(k, dim_cfg[k]) for k in cfg.state_order + ["prev_actions"]]
                print(f"[INFO] Detected obs structure: {obs_structure}")
                print(f"[INFO] Detected state structure: {state_structure}")
            except (ImportError, KeyError) as e:
                print(f"[WARNING] Could not detect obs/state structure: {e}")

    return obs_structure, state_structure


def _get_success_mask(env_unwrapped):
    if hasattr(env_unwrapped, "_get_curr_successes") and hasattr(env_unwrapped, "cfg_task"):
        cfg_task = env_unwrapped.cfg_task
        check_rot = getattr(cfg_task, "name", "") == "nut_thread"
        return env_unwrapped._get_curr_successes(
            success_threshold=cfg_task.success_threshold, check_rot=check_rot
        )
    return None


def configure_cameras(env_cfg, image_width: int, image_height: int):
    """Configure cameras at runtime without affecting training configs."""
    # Disable fabric for camera (RTX sensor) support
    env_cfg.sim.use_fabric = False
    env_cfg.scene.clone_in_fabric = False

    # Enable re-rendering on reset so camera data refreshes
    env_cfg.rerender_on_reset = True

    # Align render interval with decimation to avoid unnecessary renders
    env_cfg.sim.render_interval = env_cfg.decimation

    # Wrist camera (mounted on panda_hand, looking down at workspace)
    env_cfg.wrist_cam = CameraCfg(
        prim_path="/World/envs/env_.*/Robot/panda_hand/wrist_cam",
        update_period=0.0,
        height=image_height,
        width=image_width,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 2),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.13, 0.0, -0.15),
            rot=(-0.70614, 0.03701, 0.03701, -0.70614),
            convention="ros",
        ),
    )

    # Table camera (fixed overhead view of the workspace)
    env_cfg.table_cam = CameraCfg(
        prim_path="/World/envs/env_.*/table_cam",
        update_period=0.0,
        height=image_height,
        width=image_width,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 2),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(1.0, 0.0, 0.4),
            rot=(0.35355, -0.61237, -0.61237, 0.35355),
            convention="ros",
        ),
    )

    print("[INFO] Camera configuration applied:")
    print(f"  - wrist_cam: {image_width}x{image_height} on panda_hand")
    print(f"  - table_cam: {image_width}x{image_height} fixed overhead")
    print(f"  - use_fabric: {env_cfg.sim.use_fabric}")
    print(f"  - clone_in_fabric: {env_cfg.scene.clone_in_fabric}")
    print(f"  - rerender_on_reset: {env_cfg.rerender_on_reset}")
    print(f"  - render_interval: {env_cfg.sim.render_interval}")


def get_camera_images(env, save_depth: bool = False):
    """Extract camera images from the environment sensors.

    Returns:
        wrist_rgb: (N, H, W, 3) uint8 numpy array
        table_rgb: (N, H, W, 3) uint8 numpy array
        wrist_depth: (N, H, W) float32 numpy array or None
        table_depth: (N, H, W) float32 numpy array or None
    """
    sensors = env.unwrapped.scene.sensors
    wrist_cam = sensors.get("wrist_cam")
    table_cam = sensors.get("table_cam")

    wrist_rgb = None
    table_rgb = None
    wrist_depth = None
    table_depth = None

    if wrist_cam is not None:
        # output["rgb"] is (N, H, W, 4) RGBA uint8 -> take RGB channels
        wrist_rgba = wrist_cam.data.output["rgb"].cpu().numpy()
        wrist_rgb = wrist_rgba[:, :, :, :3]  # (N, H, W, 3)

    if table_cam is not None:
        table_rgba = table_cam.data.output["rgb"].cpu().numpy()
        table_rgb = table_rgba[:, :, :, :3]

    if save_depth:
        if wrist_cam is not None:
            wrist_depth = wrist_cam.data.output["distance_to_image_plane"].cpu().numpy()
            wrist_depth = wrist_depth.squeeze(-1) if wrist_depth.ndim == 4 else wrist_depth  # (N, H, W)
        if table_cam is not None:
            table_depth = table_cam.data.output["distance_to_image_plane"].cpu().numpy()
            table_depth = table_depth.squeeze(-1) if table_depth.ndim == 4 else table_depth

    return wrist_rgb, table_rgb, wrist_depth, table_depth


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Collect image demonstrations from a trained RL-Games agent."""
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # Override num_envs (use fewer envs for camera memory)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    else:
        # Default to 4 envs to avoid GPU OOM with camera buffers
        env_cfg.scene.num_envs = 4
        print("[INFO] Defaulting to 4 envs for image collection (use --num_envs to override)")

    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.device is not None:
        agent_cfg["params"]["config"]["device"] = args_cli.device
        agent_cfg["params"]["config"]["device_name"] = args_cli.device

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    agent_cfg["params"]["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["params"]["seed"]
    env_cfg.seed = agent_cfg["params"]["seed"]

    # Configure cameras at runtime (does NOT affect training configs)
    configure_cameras(env_cfg, args_cli.image_width, args_cli.image_height)

    # Print robot body names for verification
    print(f"[INFO] Task: {task_name}")

    # Find checkpoint
    log_root_path = os.path.join("logs", "rl_games", agent_cfg["params"]["config"]["name"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    if args_cli.checkpoint is None:
        run_dir = agent_cfg["params"]["config"].get("full_experiment_name", ".*")
        if args_cli.use_last_checkpoint:
            checkpoint_file = ".*"
        else:
            checkpoint_file = f"{agent_cfg['params']['config']['name']}.pth"
        resume_path = get_checkpoint_path(log_root_path, run_dir, checkpoint_file, other_dirs=["nn"])
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)

    # Wrap environment for rl-games
    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
    obs_groups = agent_cfg["params"]["env"].get("obs_groups")
    concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

    # Create environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions, obs_groups, concate_obs_groups)

    # Print robot body names for camera mount verification
    if hasattr(env.unwrapped, '_robot'):
        print(f"[INFO] Robot body names: {env.unwrapped._robot.body_names}")

    # Register environment for rl-games
    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    # Load trained model
    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = resume_path
    print(f"[INFO] Loading model checkpoint from: {resume_path}")

    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs

    runner = Runner()
    runner.load(agent_cfg)

    agent: BasePlayer = runner.create_player()
    agent.restore(resume_path)
    agent.reset()

    # Detect obs/state structure
    obs_structure, state_structure = get_obs_state_structure(env)

    # Initialize collector
    collector = ImageDemoCollector(
        args_cli.dataset_dir, task_name, args_cli.save_depth, obs_structure, state_structure
    )

    num_envs = env.unwrapped.num_envs
    for env_id in range(num_envs):
        collector.reset_episode_buffer(env_id)

    episode_steps = {env_id: 0 for env_id in range(num_envs)}
    success_locked = np.zeros(num_envs, dtype=bool)

    # Reset environment
    obs_all = env.reset()

    init_obs = obs_all["obs"] if isinstance(obs_all, dict) else obs_all
    _ = agent.get_batch_size(init_obs, 1)

    if agent.is_rnn:
        agent.init_rnn()

    print(f"\n[INFO] Starting image data collection...")
    print(f"[INFO] Target: {args_cli.num_demos} demonstrations")
    print(f"[INFO] Max episode length: {args_cli.max_episode_length}")
    print(f"[INFO] Number of parallel environments: {num_envs}")
    print(f"[INFO] Image size: {args_cli.image_width}x{args_cli.image_height}")
    print(f"[INFO] Save depth: {args_cli.save_depth}")
    print(f"[INFO] Output directory: {args_cli.dataset_dir}")

    def get_obs_tensor(obs_data):
        if isinstance(obs_data, dict):
            return obs_data["obs"]
        return obs_data

    def get_states_tensor(obs_data):
        if isinstance(obs_data, dict) and "states" in obs_data:
            return obs_data["states"]
        return None

    # Collect demonstrations
    while collector.total_demos < args_cli.num_demos and simulation_app.is_running():
        with torch.inference_mode():
            obs_tensor = get_obs_tensor(obs_all)
            states_tensor = get_states_tensor(obs_all)

            obs_torch = agent.obs_to_torch(obs_tensor)
            actions = agent.get_action(obs_torch, is_deterministic=True)

            if args_cli.terminate_on_success and success_locked.any():
                locked_ids = torch.tensor(success_locked, device=actions.device, dtype=torch.bool)
                actions[locked_ids] = 0.0

            # Get numerical data
            obs_np = obs_tensor.cpu().numpy() if isinstance(obs_tensor, torch.Tensor) else np.array(obs_tensor)
            if states_tensor is not None:
                states_np = states_tensor.cpu().numpy() if isinstance(states_tensor, torch.Tensor) else np.array(states_tensor)
            else:
                states_np = obs_np
            actions_np = actions.cpu().numpy() if isinstance(actions, torch.Tensor) else np.array(actions)

            # Capture camera images BEFORE stepping
            wrist_rgb, table_rgb, wrist_depth, table_depth = get_camera_images(env, args_cli.save_depth)

            for env_id in range(num_envs):
                if args_cli.terminate_on_success and success_locked[env_id]:
                    continue
                collector.add_step(
                    env_id,
                    obs_np[env_id].copy(),
                    states_np[env_id].copy(),
                    actions_np[env_id].copy(),
                    0.0,
                    False,
                    wrist_rgb=wrist_rgb[env_id].copy() if wrist_rgb is not None else None,
                    table_rgb=table_rgb[env_id].copy() if table_rgb is not None else None,
                    wrist_depth=wrist_depth[env_id].copy() if wrist_depth is not None else None,
                    table_depth=table_depth[env_id].copy() if table_depth is not None else None,
                )
                episode_steps[env_id] += 1

            # Step environment
            obs_all, rewards, dones, infos = env.step(actions)

            # Detect success
            success_mask = _get_success_mask(env.unwrapped)
            success_np = None
            if success_mask is not None:
                success_np = success_mask.detach().cpu().numpy()
                if args_cli.terminate_on_success:
                    success_locked = np.logical_or(success_locked, success_np)

            # Update rewards
            rewards_np = rewards.cpu().numpy() if isinstance(rewards, torch.Tensor) else np.array(rewards)
            for env_id in range(num_envs):
                if len(collector.episode_rewards[env_id]) > 0:
                    collector.episode_rewards[env_id][-1] = float(rewards_np[env_id])

            # Handle terminated episodes
            dones_np = dones.cpu().numpy() if isinstance(dones, torch.Tensor) else np.array(dones)

            global_done = bool(dones_np.all()) if len(dones_np.shape) == 1 else bool(dones_np.any(axis=1).all())
            global_timeout = all(episode_steps[eid] >= args_cli.max_episode_length for eid in range(num_envs))
            global_success = False
            if args_cli.terminate_on_success:
                global_success = bool(success_locked.all())

            should_global_reset = global_done or global_timeout or global_success

            if should_global_reset:
                ep_rewards = [sum(collector.episode_rewards.get(eid, [0.0])) for eid in range(num_envs)]
                for env_id in range(num_envs):
                    is_timeout = episode_steps[env_id] >= args_cli.max_episode_length
                    if args_cli.terminate_on_success:
                        is_success = bool(success_locked[env_id])
                    else:
                        is_success = bool(success_np[env_id]) if success_np is not None else (global_done and not is_timeout)

                    episode_reward = sum(collector.episode_rewards[env_id])
                    passes_reward = args_cli.min_reward is None or episode_reward >= args_cli.min_reward
                    if (not args_cli.success_only or is_success) and passes_reward:
                        if collector.total_demos < args_cli.num_demos:
                            collector.save_episode(env_id, is_success)
                        else:
                            collector.reset_episode_buffer(env_id)
                    else:
                        collector.total_failures += 1
                        collector.reset_episode_buffer(env_id)

                    episode_steps[env_id] = 0

                stats = collector.get_stats()
                print(
                    f"[INFO] Demos: {stats['total_demos']}/{args_cli.num_demos} | "
                    f"Success: {stats['total_success']} | Failures: {stats['total_failures']} | "
                    f"Transitions: {stats['total_transitions']}"
                )
                rewards_str = ", ".join(f"{r:.1f}" for r in ep_rewards)
                print(f"[INFO] Episode rewards: [{rewards_str}]")

                obs_all = env.reset()
                if agent.is_rnn and agent.states is not None:
                    for s in agent.states:
                        s[:, :] = 0.0
                success_locked[:] = False

                if collector.total_demos >= args_cli.num_demos:
                    break

            if agent.is_rnn and agent.states is not None:
                for s in agent.states:
                    s[:, dones, :] = 0.0

    # Save all collected data
    collector.save_to_disk()

    stats = collector.get_stats()
    print(f"\n[INFO] Image data collection complete!")
    print(f"[INFO] Total demonstrations: {stats['total_demos']}")
    print(f"[INFO] Successful: {stats['total_success']}")
    print(f"[INFO] Failures: {stats['total_failures']}")
    print(f"[INFO] Total transitions: {stats['total_transitions']}")
    print(f"[INFO] Dataset saved to: {args_cli.dataset_dir}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
