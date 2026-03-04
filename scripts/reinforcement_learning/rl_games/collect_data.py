# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to collect demonstration data from a trained RL-Games agent for BC training."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Collect demonstrations from a trained RL-Games agent.")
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
    "--dataset_dir", type=str, default="./datasets/rl_demos", help="Output directory for the numpy dataset."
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
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()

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

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


class DemoCollector:
    """Collects demonstration data from a trained agent and saves as numpy arrays."""

    def __init__(self, dataset_dir: str, env_name: str, obs_structure=None, state_structure=None):
        """Initialize the demo collector.
        
        Args:
            dataset_dir: Directory to save the numpy dataset files.
            env_name: Name of the environment.
            obs_structure: List of (key, dim) tuples for observation splitting.
            state_structure: List of (key, dim) tuples for state splitting.
        """
        self.dataset_dir = dataset_dir
        self.env_name = env_name
        self.obs_structure = obs_structure
        self.state_structure = state_structure
        
        # Create output directory if it doesn't exist
        os.makedirs(dataset_dir, exist_ok=True)
        
        # Global data buffers (all transitions across all episodes)
        self.all_obs = []
        self.all_next_obs = []
        self.all_states = []
        self.all_next_states = []
        self.all_actions = []
        self.all_rewards = []
        self.all_dones = []
        
        # Initial scene states per episode (for replay with reset_to)
        self.all_initial_scene_states = []
        
        # Episode buffers for each environment
        self.episode_obs = {}
        self.episode_states = {}
        self.episode_actions = {}
        self.episode_rewards = {}
        self.episode_dones = {}
        self.episode_initial_scene_state = {}
        
        # Statistics
        self.total_demos = 0
        self.total_success = 0
        self.total_failures = 0
        self.total_transitions = 0
        
    def reset_episode_buffer(self, env_id: int):
        """Reset the episode buffer for a specific environment."""
        self.episode_obs[env_id] = []
        self.episode_states[env_id] = []
        self.episode_actions[env_id] = []
        self.episode_rewards[env_id] = []
        self.episode_dones[env_id] = []
        self.episode_initial_scene_state[env_id] = None
    
    def set_initial_scene_state(self, env_id: int, scene_state: dict):
        """Store the initial scene state for replay."""
        self.episode_initial_scene_state[env_id] = scene_state
        
    def add_step(self, env_id: int, obs: np.ndarray, state: np.ndarray, action: np.ndarray, reward: float, done: bool):
        """Add a step to the episode buffer."""
        if env_id not in self.episode_obs:
            self.reset_episode_buffer(env_id)
            
        self.episode_obs[env_id].append(obs)
        self.episode_states[env_id].append(state)
        self.episode_actions[env_id].append(action)
        self.episode_rewards[env_id].append(reward)
        self.episode_dones[env_id].append(done)
        
    def save_episode(self, env_id: int, success: bool = True):
        """Add episode data to the global buffers."""
        if env_id not in self.episode_obs or len(self.episode_obs[env_id]) < 2:
            return False
        
        obs_array = np.array(self.episode_obs[env_id])
        states_array = np.array(self.episode_states[env_id])
        actions_array = np.array(self.episode_actions[env_id])
        rewards_array = np.array(self.episode_rewards[env_id])
        dones_array = np.array(self.episode_dones[env_id])
        
        # Add transitions to global buffers (excluding last step for proper alignment)
        num_transitions = len(obs_array) - 1
        for i in range(num_transitions):
            self.all_obs.append(obs_array[i])
            self.all_next_obs.append(obs_array[i + 1])
            self.all_states.append(states_array[i])
            self.all_next_states.append(states_array[i + 1])
            self.all_actions.append(actions_array[i])
            self.all_rewards.append(rewards_array[i])
            # Mark last transition of episode as done
            self.all_dones.append(1.0 if i == num_transitions - 1 else 0.0)
        
        self.total_transitions += num_transitions
        self.total_demos += 1
        if success:
            self.total_success += 1
        else:
            self.total_failures += 1
        
        # Save initial scene state for this episode
        if self.episode_initial_scene_state.get(env_id) is not None:
            self.all_initial_scene_states.append(self.episode_initial_scene_state[env_id])
            
        # Reset buffer
        self.reset_episode_buffer(env_id)
        return True
    
    def save_to_numpy(self):
        """Save all collected data to numpy files."""
        if len(self.all_obs) == 0:
            print("[WARNING] No data to save!")
            return
        
        # Convert lists to numpy arrays
        obs = np.array(self.all_obs, dtype=np.float32)
        next_obs = np.array(self.all_next_obs, dtype=np.float32)
        states = np.array(self.all_states, dtype=np.float32)
        next_states = np.array(self.all_next_states, dtype=np.float32)
        actions = np.array(self.all_actions, dtype=np.float32)
        rewards = np.array(self.all_rewards, dtype=np.float32)
        dones = np.array(self.all_dones, dtype=np.float32)
        
        # Save .npy files: observations, next_observations, actions, rewards, dones
        np.save(os.path.join(self.dataset_dir, "observations.npy"), obs)
        np.save(os.path.join(self.dataset_dir, "next_observations.npy"), next_obs)
        np.save(os.path.join(self.dataset_dir, "actions.npy"), actions)
        np.save(os.path.join(self.dataset_dir, "rewards.npy"), rewards)
        np.save(os.path.join(self.dataset_dir, "dones.npy"), dones)
        
        print(f"\n[INFO] Saved .npy files to: {self.dataset_dir}")
        print(f"  - observations.npy: {obs.shape}")
        print(f"  - next_observations.npy: {next_obs.shape}")
        print(f"  - actions.npy: {actions.shape}")
        print(f"  - rewards.npy: {rewards.shape}")
        print(f"  - dones.npy: {dones.shape}")
        
        # Save single .npz dictionary file containing all obs and state values
        state_dict = {}
        
        # Add obs detail entries (prefixed with "obs/")
        if self.obs_structure:
            obs_detail = self._split_array(obs, self.obs_structure)
            next_obs_detail = self._split_array(next_obs, self.obs_structure)
            for k, v in obs_detail.items():
                state_dict[f"obs/{k}"] = v
            for k, v in next_obs_detail.items():
                state_dict[f"next_obs/{k}"] = v
        else:
            # No structure detected — save flat obs/next_obs
            state_dict["obs"] = obs
            state_dict["next_obs"] = next_obs
        
        # Add state detail entries (prefixed with "state/")
        if self.state_structure:
            states_detail = self._split_array(states, self.state_structure)
            next_states_detail = self._split_array(next_states, self.state_structure)
            for k, v in states_detail.items():
                state_dict[f"state/{k}"] = v
            for k, v in next_states_detail.items():
                state_dict[f"next_state/{k}"] = v
        else:
            # No structure detected — save flat states/next_states
            state_dict["state"] = states
            state_dict["next_state"] = next_states
        
        np.savez(os.path.join(self.dataset_dir, "states.npz"), **state_dict)
        print(f"  - states.npz keys: {list(state_dict.keys())}")
        
        # Save initial scene states for replay
        if self.all_initial_scene_states:
            import pickle
            scene_states_path = os.path.join(self.dataset_dir, "initial_scene_states.pkl")
            with open(scene_states_path, "wb") as f:
                pickle.dump(self.all_initial_scene_states, f)
            print(f"  - initial_scene_states.pkl: {len(self.all_initial_scene_states)} episodes")
    
    def _split_array(self, arr, structure):
        """Split a concatenated array into named components based on structure."""
        result = {}
        idx = 0
        for key, dim in structure:
            result[key] = arr[:, idx:idx + dim]
            idx += dim
        return result
    
    def get_stats(self):
        """Get collection statistics."""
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
        # Factory-style env with explicit obs/state ordering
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


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Collect demonstrations from a trained RL-Games agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    
    # update agent device to match simulation device
    if args_cli.device is not None:
        agent_cfg["params"]["config"]["device"] = args_cli.device
        agent_cfg["params"]["config"]["device_name"] = args_cli.device

    # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    agent_cfg["params"]["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["params"]["seed"]
    env_cfg.seed = agent_cfg["params"]["seed"]

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rl_games", agent_cfg["params"]["config"]["name"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    
    # find checkpoint
    if args_cli.checkpoint is None:
        run_dir = agent_cfg["params"]["config"].get("full_experiment_name", ".*")
        if args_cli.use_last_checkpoint:
            checkpoint_file = ".*"
        else:
            checkpoint_file = f"{agent_cfg['params']['config']['name']}.pth"
        resume_path = get_checkpoint_path(log_root_path, run_dir, checkpoint_file, other_dirs=["nn"])
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)

    # wrap around environment for rl-games
    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
    obs_groups = agent_cfg["params"]["env"].get("obs_groups")
    concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rl-games
    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions, obs_groups, concate_obs_groups)

    # register the environment to rl-games registry
    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    # load previously trained model
    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = resume_path
    print(f"[INFO]: Loading model checkpoint from: {agent_cfg['params']['load_path']}")

    # set number of actors into agent config
    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    
    # create runner from rl-games
    runner = Runner()
    runner.load(agent_cfg)
    
    # obtain the agent from the runner
    agent: BasePlayer = runner.create_player()
    agent.restore(resume_path)
    agent.reset()

    # Detect obs/state structure for detail saving
    obs_structure, state_structure = get_obs_state_structure(env)

    # Initialize demo collector
    collector = DemoCollector(args_cli.dataset_dir, task_name, obs_structure, state_structure)
    
    # Initialize episode buffers for all environments
    num_envs = env.unwrapped.num_envs
    for env_id in range(num_envs):
        collector.reset_episode_buffer(env_id)
    
    # Track episode steps
    episode_steps = {env_id: 0 for env_id in range(num_envs)}
    success_locked = np.zeros(num_envs, dtype=bool)
    
    # Helper to capture per-env initial scene state
    def capture_initial_scene_states():
        """Capture current scene state for each env (for replay)."""
        scene_state = env.unwrapped.scene.get_state(is_relative=True)
        per_env = []
        for env_id in range(num_envs):
            env_state = {}
            for asset_type in scene_state:
                env_state[asset_type] = {}
                for asset_name in scene_state[asset_type]:
                    env_state[asset_type][asset_name] = {}
                    for key, val in scene_state[asset_type][asset_name].items():
                        env_state[asset_type][asset_name][key] = val[env_id].cpu().clone()
            per_env.append(env_state)
        return per_env
    
    # reset environment (keep full dict to access both obs and states)
    obs_all = env.reset()
    
    # Capture initial scene states after first reset
    initial_states = capture_initial_scene_states()
    for env_id in range(num_envs):
        collector.set_initial_scene_state(env_id, initial_states[env_id])
        
    # required: enables the flag for batched observations
    init_obs = obs_all["obs"] if isinstance(obs_all, dict) else obs_all
    _ = agent.get_batch_size(init_obs, 1)
    
    # initialize RNN states if used
    if agent.is_rnn:
        agent.init_rnn()

    print(f"[INFO] Starting data collection...")
    print(f"[INFO] Target: {args_cli.num_demos} demonstrations")
    print(f"[INFO] Max episode length: {args_cli.max_episode_length}")
    print(f"[INFO] Number of parallel environments: {num_envs}")
    print(f"[INFO] Output directory: {args_cli.dataset_dir}")
    
    # Helper functions to extract obs and states tensors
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
            # Get obs and states tensors from the full dict
            obs_tensor = get_obs_tensor(obs_all)
            states_tensor = get_states_tensor(obs_all)
            
            # convert obs to agent format
            obs_torch = agent.obs_to_torch(obs_tensor)
            
            # agent stepping (deterministic for demo collection)
            actions = agent.get_action(obs_torch, is_deterministic=True)

            # Hold actions for envs that already succeeded
            if args_cli.terminate_on_success and success_locked.any():
                locked_ids = torch.tensor(success_locked, device=actions.device, dtype=torch.bool)
                actions[locked_ids] = 0.0
            
            # Store current obs, states and actions for all envs
            obs_np = obs_tensor.cpu().numpy() if isinstance(obs_tensor, torch.Tensor) else np.array(obs_tensor)
            if states_tensor is not None:
                states_np = states_tensor.cpu().numpy() if isinstance(states_tensor, torch.Tensor) else np.array(states_tensor)
            else:
                states_np = obs_np  # fallback: use obs if no states available
            actions_np = actions.cpu().numpy() if isinstance(actions, torch.Tensor) else np.array(actions)
            
            for env_id in range(num_envs):
                if args_cli.terminate_on_success and success_locked[env_id]:
                    continue
                collector.add_step(
                    env_id,
                    obs_np[env_id].copy(),
                    states_np[env_id].copy(),
                    actions_np[env_id].copy(),
                    0.0,  # reward will be updated
                    False
                )
                episode_steps[env_id] += 1
            
            # env stepping
            obs_all, rewards, dones, infos = env.step(actions)

            # Detect success from environment if available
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
            global_timeout = all(episode_steps[env_id] >= args_cli.max_episode_length for env_id in range(num_envs))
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
                
                # Capture initial scene states for new episodes
                initial_states = capture_initial_scene_states()
                for env_id in range(num_envs):
                    collector.set_initial_scene_state(env_id, initial_states[env_id])

                # Check if we have enough demos
                if collector.total_demos >= args_cli.num_demos:
                    break
            
            # reset rnn state for terminated episodes
            if agent.is_rnn and agent.states is not None:
                for s in agent.states:
                    s[:, dones, :] = 0.0

    # Save all collected data to numpy files
    collector.save_to_numpy()
    
    # Print final statistics
    stats = collector.get_stats()
    print(f"\n[INFO] Data collection complete!")
    print(f"[INFO] Total demonstrations: {stats['total_demos']}")
    print(f"[INFO] Successful: {stats['total_success']}")
    print(f"[INFO] Failures: {stats['total_failures']}")
    print(f"[INFO] Total transitions: {stats['total_transitions']}")
    print(f"[INFO] Dataset saved to: {args_cli.dataset_dir}")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
