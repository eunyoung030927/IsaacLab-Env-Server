# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""
ZMQ Server for Isaac Lab Forge Environment (Isaac-Forge-PegInsert-Direct-v0)

This script runs an Isaac Lab environment and exposes it via ZMQ for remote evaluation.
The client (e.g., bc.py) can send actions and receive observations/rewards.

Usage:
    # Run from IsaacLab root directory with Isaac Sim Python
    ./isaaclab.sh -p scripts/server/forge_server_env.py --task Isaac-Forge-PegInsert-Direct-v0 --num_envs 1

Or if using isaaclab directly:
    python forge_server_env.py --task Isaac-Forge-PegInsert-Direct-v0 --num_envs 1
"""

"""Launch Isaac Sim Simulator first."""
import argparse
import sys

from isaaclab.app import AppLauncher

# Add argparse arguments
parser = argparse.ArgumentParser(description="ZMQ Server for Isaac Lab Forge Environment")
parser.add_argument("--task", type=str, default="Isaac-Forge-PegInsert-Direct-v0", 
                    help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=1, 
                    help="Number of environments to simulate.")
parser.add_argument("--port", type=int, default=5556, 
                    help="ZMQ server port.")
parser.add_argument("--seed", type=int, default=42, 
                    help="Seed for the environment.")
parser.add_argument("--episode_length", type=float, default=8.0,
                    help="Episode length in seconds (default: 8.0).")
parser.add_argument("--render", action="store_true", default=False,
                    help="Enable rgb_array rendering for video capture via ZMQ.")
parser.add_argument("--eval_scale", type=float, default=1.0,
                    help="Difficulty scale for evaluation (1.0=normal, 1.2=+20%%, 1.4=+40%%).")

# Append AppLauncher CLI args
AppLauncher.add_app_launcher_args(parser)

# Parse arguments
args_cli = parser.parse_args()

# Launch Omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import gymnasium as gym
import numpy as np
import pickle
import zmq
import torch

# Import Isaac Lab tasks to register environments
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def apply_eval_difficulty(env_cfg, scale: float):
    """Apply difficulty scaling for evaluation. Only modifies randomization ranges.

    Safety: values that are 0.0 stay 0.0 (preserves per-task physical constraints).
    fixed_asset_init_orn_range_deg is never touched (task-specific kinematic limit).
    """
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

    # # --- B. Controller dynamics randomization ---
    # env_cfg.ctrl.task_prop_gains_noise_level = [
    #     x * scale for x in env_cfg.ctrl.task_prop_gains_noise_level
    # ]
    # ema_lo, ema_hi = env_cfg.ctrl.ema_factor_range
    # ema_mid = (ema_lo + ema_hi) / 2
    # ema_half = (ema_hi - ema_lo) / 2 * scale
    # env_cfg.ctrl.ema_factor_range = [max(0.01, ema_mid - ema_half), ema_mid + ema_half]
    #
    # env_cfg.ctrl.pos_threshold_noise_level = [
    #     x * scale for x in env_cfg.ctrl.pos_threshold_noise_level
    # ]
    # env_cfg.ctrl.rot_threshold_noise_level = [
    #     x * scale for x in env_cfg.ctrl.rot_threshold_noise_level
    # ]
    # env_cfg.ctrl.default_dead_zone = [
    #     x * scale for x in env_cfg.ctrl.default_dead_zone
    # ]

    # # --- C. Observation noise ---
    # env_cfg.obs_rand.fingertip_pos *= scale
    # env_cfg.obs_rand.fingertip_rot_deg *= scale
    # env_cfg.obs_rand.ft_force *= scale
    # env_cfg.obs_rand.fixed_asset_pos = [
    #     x * scale for x in env_cfg.obs_rand.fixed_asset_pos
    # ]

    # # --- D. Physics parameter randomization ---
    # mass_lo, mass_hi = env_cfg.events.object_scale_mass.params["mass_distribution_params"]
    # env_cfg.events.object_scale_mass.params["mass_distribution_params"] = (
    #     mass_lo * scale, mass_hi * scale
    # )
    # fric_lo, fric_hi = env_cfg.events.fixed_physics_material.params["static_friction_range"]
    # fric_mid = (fric_lo + fric_hi) / 2
    # fric_half = (fric_hi - fric_lo) / 2 * scale
    # env_cfg.events.fixed_physics_material.params["static_friction_range"] = (
    #     max(0.01, fric_mid - fric_half), fric_mid + fric_half
    # )


class ForgeZMQServer:
    """
    ZMQ Server that wraps an Isaac Lab environment.
    Receives commands from clients and returns environment responses.
    """
    
    def __init__(self, task_name: str, num_envs: int = 1, port: int = 5556, seed: int = 42):
        self.task_name = task_name
        self.num_envs = num_envs
        self.port = port
        self.seed = seed
        
        # Create Isaac Lab environment
        print(f"[Server] Creating environment: {task_name}")
        
        # Parse environment configuration
        env_cfg = parse_env_cfg(
            task_name,
            device=args_cli.device if hasattr(args_cli, 'device') else "cuda:0",
            num_envs=num_envs,
            use_fabric=not args_cli.disable_fabric if hasattr(args_cli, 'disable_fabric') else True,
        )
        
        # Reduce episode length (default is 10 seconds = ~150 steps)
        # Set to 5 seconds = ~75 steps
        env_cfg.episode_length_s = args_cli.episode_length
        print(f"[Server] Episode length: {env_cfg.episode_length_s}s")

        # Apply eval difficulty scaling
        apply_eval_difficulty(env_cfg, args_cli.eval_scale)
        if args_cli.eval_scale != 1.0:
            print(f"[Server] Eval difficulty scale: {args_cli.eval_scale}x")

        # Create environment with config
        render_mode = "rgb_array" if args_cli.render else None
        self.env = gym.make(task_name, cfg=env_cfg, render_mode=render_mode)
        self.render_enabled = args_cli.render
        
        # Get observation and action dimensions
        self.obs_dim = self.env.observation_space.shape[-1] if hasattr(self.env.observation_space, 'shape') else None
        self.act_dim = self.env.action_space.shape[-1] if hasattr(self.env.action_space, 'shape') else None
        
        import math
        unwrapped = self.env.unwrapped
        dt = unwrapped.cfg.sim.dt
        decimation = unwrapped.cfg.decimation
        max_ep_steps = math.ceil(env_cfg.episode_length_s / (dt * decimation))
        print(f"[Server] Environment created successfully!")
        print(f"[Server] Observation dim: {self.obs_dim}")
        print(f"[Server] Action dim: {self.act_dim}")
        print(f"[Server] episode_length_s={env_cfg.episode_length_s} | dt={dt} | decimation={decimation} | max_episode_steps={max_ep_steps}")

        # Monkey-patch: extras["per_env_successes"]에 per-env success 텐서 저장
        # extras["successes"]는 scalar(env 평균)이므로 per-env 판정 불가
        original_log = unwrapped._log_factory_metrics
        def patched_log(rew_dict, curr_successes):
            unwrapped.extras["per_env_successes"] = curr_successes.float()
            return original_log(rew_dict, curr_successes)
        unwrapped._log_factory_metrics = patched_log

        # Setup ZMQ server
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://*:{port}")
        print(f"[Server] ZMQ Server listening on port {port}...")
        
    def _to_numpy(self, data):
        """Convert torch tensor to numpy array."""
        if isinstance(data, torch.Tensor):
            return data.cpu().numpy()
        elif isinstance(data, dict):
            return {k: self._to_numpy(v) for k, v in data.items()}
        return data
    
    def _process_obs(self, obs):
        """Process observation to numpy format."""
        obs = self._to_numpy(obs)
        # If dict observation, extract the 'policy' or main observation
        if isinstance(obs, dict):
            if 'policy' in obs:
                obs = obs['policy']
            elif 'obs' in obs:
                obs = obs['obs']
        # Always return [N, obs_dim] batch format (client handles squeeze)
        return obs.astype(np.float32)
    
    def handle_reset(self):
        """Handle reset command."""
        try:
            obs, info = self.env.reset(seed=self.seed)
            obs = self._process_obs(obs)
            return ("ok", obs)
        except Exception as e:
            print(f"[Server] Reset error: {e}")
            return ("error", str(e))
    
    def handle_step(self, action):
        """Handle step command."""
        try:
            # Convert action to tensor if needed
            if isinstance(action, np.ndarray):
                action = torch.tensor(action, dtype=torch.float32, device=self.env.unwrapped.device)
                if action.ndim == 1:
                    action = action.unsqueeze(0)  # Add batch dimension

            # Step environment
            obs, reward, terminated, truncated, info = self.env.step(action)

            # Convert to numpy — keep batch dimension [N]
            obs = self._process_obs(obs)
            reward = self._to_numpy(reward).reshape(-1)           # [N]
            terminated = self._to_numpy(terminated).reshape(-1)   # [N]
            truncated = self._to_numpy(truncated).reshape(-1)     # [N]

            # Process info: dict-of-tensors → list[dict] (per-env)
            n_envs = len(reward)
            infos = [{} for _ in range(n_envs)]

            for k, v in info.items():
                try:
                    v_np = self._to_numpy(v)
                    if isinstance(v_np, np.ndarray) and v_np.ndim > 0 and v_np.shape[0] == n_envs:
                        for i in range(n_envs):
                            val = v_np[i]
                            infos[i][k] = val.tolist() if isinstance(val, np.ndarray) and val.size < 100 else val.item() if isinstance(val, np.ndarray) and val.ndim == 0 else val
                    elif isinstance(v_np, np.ndarray) and v_np.ndim == 0:
                        # Scalar tensor — same value for all envs
                        for i in range(n_envs):
                            infos[i][k] = v_np.item()
                    else:
                        for i in range(n_envs):
                            infos[i][k] = v_np
                except:
                    pass

            # Per-env success from extras (computed BEFORE auto-reset in _get_rewards)
            # NOTE: _get_curr_successes()를 step() 후 직접 호출하면 auto-reset 때문에 잘못된 결과가 나옴
            # NOTE: extras["successes"]는 scalar(env 평균)이므로 per-env 판정에 사용 불가
            for i in range(n_envs):
                if "per_env_successes" in infos[i]:
                    infos[i]["is_success"] = bool(float(infos[i]["per_env_successes"]) > 0)
                else:
                    infos[i]["is_success"] = False

            for i in range(n_envs):
                infos[i]["terminated"] = bool(terminated[i])
                infos[i]["truncated"] = bool(truncated[i])

            return ("ok", (obs, reward, terminated, truncated, infos))
        except Exception as e:
            print(f"[Server] Step error: {e}")
            import traceback
            traceback.print_exc()
            return ("error", str(e))
    
    def handle_render(self):
        """Handle render command — return RGB frame from the environment."""
        try:
            if not self.render_enabled:
                return ("error", "Render not enabled. Start server with --render flag.")
            frame = self.env.render()  # returns np.ndarray (H, W, 3) uint8
            return ("ok", frame)
        except Exception as e:
            print(f"[Server] Render error: {e}")
            import traceback
            traceback.print_exc()
            return ("error", str(e))

    def handle_close(self):
        """Handle close command."""
        return ("ok", "closed")
    
    def run(self):
        """Main server loop."""
        print("[Server] Server is running. Waiting for connections...")
        print("[Server] Press Ctrl+C to stop.")
        
        step_count = 0
        # Per-env episode tracking
        env_step_counts = [0] * self.num_envs
        env_episode_nums = [0] * self.num_envs
        total_episodes = 0
        total_successes = 0

        try:
            while simulation_app.is_running():
                # Wait for request with timeout to allow checking simulation status
                if self.socket.poll(timeout=100):  # 100ms timeout
                    # Receive request
                    message = self.socket.recv()
                    cmd, data = pickle.loads(message)

                    # Only log non-step commands or every 100 steps
                    if cmd == "step":
                        step_count += 1
                        if step_count % 100 == 0:
                            print(f"[Server] Step count: {step_count}")
                    elif cmd == "render":
                        if not hasattr(self, '_render_logged'):
                            self._render_logged = True
                            print("[Server] Render streaming started")
                    else:
                        print(f"[Server] Received command: {cmd}")
                        if cmd == "reset":
                            env_step_counts = [0] * self.num_envs
                            env_episode_nums = [0] * self.num_envs
                            total_episodes = 0
                            total_successes = 0

                    # Process command
                    if cmd == "reset":
                        response = self.handle_reset()
                    elif cmd == "step":
                        response = self.handle_step(data)
                        if response[0] == "ok":
                            _, (_, reward, terminated, truncated, infos) = response
                            for i in range(self.num_envs):
                                env_step_counts[i] += 1
                                done = bool(terminated[i]) or bool(truncated[i])
                                if done:
                                    env_episode_nums[i] += 1
                                    total_episodes += 1
                                    success = infos[i].get("is_success", None)
                                    if success:
                                        total_successes += 1
                                    succ_str = "SUCCESS" if success else ("FAIL" if success is not None else "N/A")
                                    print(f"[Server] Env {i} episode {env_episode_nums[i]} done | "
                                          f"steps={env_step_counts[i]} | {succ_str} | "
                                          f"total: {total_successes}/{total_episodes}")
                                    env_step_counts[i] = 0
                    elif cmd == "close":
                        response = self.handle_close()
                        self.socket.send(pickle.dumps(response))
                        break
                    elif cmd == "info":
                        response = ("ok", {
                            "obs_dim": self.obs_dim,
                            "act_dim": self.act_dim,
                            "task": self.task_name,
                            "num_envs": self.num_envs,
                        })
                    elif cmd == "render":
                        response = self.handle_render()
                    else:
                        response = ("error", f"Unknown command: {cmd}")
                    
                    # Send response
                    self.socket.send(pickle.dumps(response))
                    
        except KeyboardInterrupt:
            print("\n[Server] Shutting down...")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        print("[Server] Cleaning up...")
        try:
            self.env.close()
        except:
            pass
        self.socket.close()
        self.context.term()
        print("[Server] Server stopped.")


def main():
    """Main entry point."""
    print("=" * 60)
    print("  Isaac Lab Forge ZMQ Server")
    print("=" * 60)
    print(f"  Task: {args_cli.task}")
    print(f"  Num Envs: {args_cli.num_envs}")
    print(f"  Port: {args_cli.port}")
    print(f"  Seed: {args_cli.seed}")
    print(f"  Eval Scale: {args_cli.eval_scale}x")
    print("=" * 60)
    
    server = ForgeZMQServer(
        task_name=args_cli.task,
        num_envs=args_cli.num_envs,
        port=args_cli.port,
        seed=args_cli.seed,
    )
    
    server.run()


if __name__ == "__main__":
    main()
    # Close sim app
    simulation_app.close()
