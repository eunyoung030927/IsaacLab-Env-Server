# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint of an RL agent from RL-Games with success rate tracking."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent with success rate tracking.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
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
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--use_last_checkpoint",
    action="store_true",
    help="When no checkpoint provided, use the last saved model. Otherwise use the best saved model.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--num_episodes", type=int, default=0, help="Number of total episodes to evaluate (0=infinite).")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import math
import os
import random
import time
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
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


class SuccessTracker:
    """Tracks per-episode success rate across all environments."""

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.total_episodes = 0
        self.total_successes = 0
        # Track per-env episode count for display
        self.env_episode_count = [0] * num_envs
        self.env_success_count = [0] * num_envs
        # Track which envs succeeded in current episode
        self.current_ep_succeeded = torch.zeros(num_envs, dtype=torch.bool)

    def update(self, dones: torch.Tensor, extras: dict):
        """Update success tracking when episodes end.
        
        Args:
            dones: Boolean tensor of shape (num_envs,) indicating which envs are done.
            extras: Dictionary containing 'successes' key from the environment.
        """
        if not torch.any(dones):
            return

        done_mask = dones.bool()
        done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)

        if done_ids.numel() == 0:
            return

        # Check if environment provides 'successes' in extras
        # Factory env sets extras["successes"] = fraction of currently successful envs
        # We also check ep_succeeded from the environment directly
        successes_in_extras = "successes" in extras

        for env_id in done_ids.tolist():
            self.total_episodes += 1
            self.env_episode_count[env_id] += 1

        if successes_in_extras:
            # extras["successes"] is the fraction of envs that succeeded
            success_rate_instant = extras["successes"]
            if isinstance(success_rate_instant, torch.Tensor):
                success_rate_instant = success_rate_instant.item()
            # Number of successes in this batch of done envs
            num_successes_now = int(round(success_rate_instant * self.num_envs))
            self.total_successes += num_successes_now

    def update_from_env(self, env_unwrapped):
        """Directly read ep_succeeded from the Factory environment for accurate tracking."""
        if hasattr(env_unwrapped, 'ep_succeeded'):
            self.current_ep_succeeded = env_unwrapped.ep_succeeded.bool().cpu()

    def record_done_successes(self, dones: torch.Tensor, env_unwrapped):
        """Record successes for environments that just finished."""
        if not torch.any(dones):
            return

        done_mask = dones.bool().cpu()
        done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)

        if done_ids.numel() == 0:
            return

        # Read ep_succeeded before it gets reset
        if hasattr(env_unwrapped, 'ep_succeeded'):
            ep_succeeded = env_unwrapped.ep_succeeded.cpu()
            for env_id in done_ids.tolist():
                self.total_episodes += 1
                self.env_episode_count[env_id] += 1
                if ep_succeeded[env_id]:
                    self.total_successes += 1
                    self.env_success_count[env_id] += 1
        else:
            # Fallback: just count episodes
            for env_id in done_ids.tolist():
                self.total_episodes += 1
                self.env_episode_count[env_id] += 1

    def get_success_rate(self) -> float:
        if self.total_episodes == 0:
            return 0.0
        return self.total_successes / self.total_episodes

    def print_stats(self):
        rate = self.get_success_rate() * 100
        print(
            f"[SUCCESS] Episodes: {self.total_episodes} | "
            f"Successes: {self.total_successes} | "
            f"Success Rate: {rate:.1f}%"
        )

    def print_final_report(self):
        print("\n" + "=" * 60)
        print("  FINAL EVALUATION REPORT")
        print("=" * 60)
        print(f"  Total Episodes   : {self.total_episodes}")
        print(f"  Total Successes  : {self.total_successes}")
        print(f"  Success Rate     : {self.get_success_rate() * 100:.2f}%")
        print(f"  Num Environments : {self.num_envs}")
        print("-" * 60)
        # Per-env breakdown
        print("  Per-Environment Breakdown:")
        for i in range(self.num_envs):
            ep = self.env_episode_count[i]
            sc = self.env_success_count[i]
            r = (sc / ep * 100) if ep > 0 else 0.0
            print(f"    Env {i:3d}: {sc}/{ep} ({r:.1f}%)")
        print("=" * 60)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Play with RL-Games agent and track success rate."""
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
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rl_games", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint is None:
        run_dir = agent_cfg["params"]["config"].get("full_experiment_name", ".*")
        if args_cli.use_last_checkpoint:
            checkpoint_file = ".*"
        else:
            checkpoint_file = f"{agent_cfg['params']['config']['name']}.pth"
        resume_path = get_checkpoint_path(log_root_path, run_dir, checkpoint_file, other_dirs=["nn"])
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    # set the log directory for the environment
    env_cfg.log_dir = log_dir

    # wrap around environment for rl-games
    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
    obs_groups = agent_cfg["params"]["env"].get("obs_groups")
    concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_root_path, log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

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

    dt = env.unwrapped.step_dt
    num_envs = env.unwrapped.num_envs

    # Initialize success tracker
    tracker = SuccessTracker(num_envs)

    # reset environment
    obs = env.reset()
    if isinstance(obs, dict):
        obs = obs["obs"]
    timestep = 0
    # required: enables the flag for batched observations
    _ = agent.get_batch_size(obs, 1)
    # initialize RNN states if used
    if agent.is_rnn:
        agent.init_rnn()

    print(f"\n[INFO] Starting evaluation with {num_envs} environments...")
    if args_cli.num_episodes > 0:
        print(f"[INFO] Will evaluate for {args_cli.num_episodes} total episodes.\n")
    else:
        print(f"[INFO] Running indefinitely (Ctrl+C to stop and see final report).\n")

    # simulate environment
    try:
        while simulation_app.is_running():
            start_time = time.time()
            with torch.inference_mode():
                # convert obs to agent format
                obs = agent.obs_to_torch(obs)
                # agent stepping
                actions = agent.get_action(obs, is_deterministic=agent.is_deterministic)

                # Read ep_succeeded BEFORE stepping (so we capture success before reset)
                env_unwrapped = env.unwrapped

                # env stepping
                obs, _, dones, extras = env.step(actions)

                # Track successes for done environments
                # ep_succeeded is still available right after step (before next reset in next step)
                tracker.record_done_successes(dones, env_unwrapped)

                # Print stats whenever episodes finish
                if torch.any(dones):
                    tracker.print_stats()

                # perform operations for terminated episodes
                if len(dones) > 0:
                    if agent.is_rnn and agent.states is not None:
                        for s in agent.states:
                            s[:, dones, :] = 0.0

            if args_cli.video:
                timestep += 1
                if timestep == args_cli.video_length:
                    break

            # Check if we've reached target number of episodes
            if args_cli.num_episodes > 0 and tracker.total_episodes >= args_cli.num_episodes:
                print(f"\n[INFO] Reached target of {args_cli.num_episodes} episodes.")
                break

            # time delay for real-time evaluation
            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n[INFO] Evaluation interrupted by user.")

    # Print final report
    tracker.print_final_report()

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
