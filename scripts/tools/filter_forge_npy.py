# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Filter Forge .npy datasets to keep only the tail steps of each episode."""

import argparse
import os
from typing import Iterable

import numpy as np


def _load_npy(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing dataset file: {path}")
    return np.load(path)


def _save_npy(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)


def _iter_episode_ranges(dones: np.ndarray) -> Iterable[tuple[int, int]]:
    done_indices = np.where(dones > 0.5)[0]
    start = 0
    for end in done_indices:
        yield (start, end)
        start = end + 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep only the last N steps of each episode in a Forge .npy dataset."
    )
    parser.add_argument("--input_dir", type=str, required=True, help="Input dataset directory.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output dataset directory.")
    parser.add_argument(
        "--tail_steps",
        type=int,
        default=50,
        help="Number of steps to keep from the end of each episode.",
    )
    parser.add_argument(
        "--min_episode_len",
        type=int,
        default=1,
        help="Skip episodes shorter than this length.",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=-1,
        help="Maximum number of episodes to keep. Use -1 for all.",
    )
    args = parser.parse_args()

    if args.tail_steps <= 0:
        raise ValueError("tail_steps must be > 0")

    observations = _load_npy(os.path.join(args.input_dir, "observations.npy"))
    next_observations = _load_npy(os.path.join(args.input_dir, "next_observations.npy"))
    actions = _load_npy(os.path.join(args.input_dir, "actions.npy"))
    rewards = _load_npy(os.path.join(args.input_dir, "rewards.npy"))
    dones = _load_npy(os.path.join(args.input_dir, "dones.npy"))

    length = observations.shape[0]
    if not (
        next_observations.shape[0] == length
        and actions.shape[0] == length
        and rewards.shape[0] == length
        and dones.shape[0] == length
    ):
        raise ValueError("All dataset arrays must have the same length.")

    selected_indices = []
    episode_count = 0
    for start, end in _iter_episode_ranges(dones):
        if end < start:
            continue
        ep_len = end - start + 1
        if ep_len < args.min_episode_len:
            continue
        tail = min(args.tail_steps, ep_len)
        tail_start = end - tail + 1
        selected_indices.extend(range(tail_start, end + 1))
        episode_count += 1
        if args.max_episodes > 0 and episode_count >= args.max_episodes:
            break

    if len(selected_indices) == 0:
        raise ValueError("No transitions selected. Check dones and filter settings.")

    selected_indices = np.array(selected_indices, dtype=np.int64)

    obs_out = observations[selected_indices]
    next_obs_out = next_observations[selected_indices]
    actions_out = actions[selected_indices]
    rewards_out = rewards[selected_indices]

    dones_out = np.zeros_like(rewards_out, dtype=dones.dtype)
    done_positions = np.where(dones[selected_indices] > 0.5)[0]
    if done_positions.size > 0:
        dones_out[done_positions] = 1.0

    _save_npy(os.path.join(args.output_dir, "observations.npy"), obs_out)
    _save_npy(os.path.join(args.output_dir, "next_observations.npy"), next_obs_out)
    _save_npy(os.path.join(args.output_dir, "actions.npy"), actions_out)
    _save_npy(os.path.join(args.output_dir, "rewards.npy"), rewards_out)
    _save_npy(os.path.join(args.output_dir, "dones.npy"), dones_out)

    states_path = os.path.join(args.input_dir, "states.npz")
    if os.path.exists(states_path):
        data = np.load(states_path)
        filtered = {k: v[selected_indices] for k, v in data.items()}
        np.savez(os.path.join(args.output_dir, "states.npz"), **filtered)

    print("[INFO] Filter complete")
    print(f"  input_dir: {args.input_dir}")
    print(f"  output_dir: {args.output_dir}")
    print(f"  episodes_kept: {episode_count}")
    print(f"  transitions_kept: {len(selected_indices)}")


if __name__ == "__main__":
    main()
