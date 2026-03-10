"""Extract episode subsets from a collected dataset.

Given a dataset with N episodes, extracts the first K episodes for each
specified subset size. This ensures smaller sets are strict subsets of larger
ones (25 ⊂ 50 ⊂ 100 ⊂ 200), making dataset-size ablations clean.

Usage:
    python extract_subsets.py --source_dir datasets/rl_demos/GearMesh_200 --task_name GearMesh --subset_sizes 25 50 100
"""

import argparse
import os
import shutil

import numpy as np


def find_episode_boundaries(dones: np.ndarray) -> list[int]:
    """Find transition indices where episodes end (done=1)."""
    return list(np.where(dones >= 0.5)[0])


def extract_subset(source_dir: str, num_episodes: int, output_dir: str):
    """Extract the first num_episodes from the source dataset."""
    # Load dones to find episode boundaries
    dones = np.load(os.path.join(source_dir, "dones.npy"))
    boundaries = find_episode_boundaries(dones)

    total_episodes = len(boundaries)
    if num_episodes > total_episodes:
        print(f"[WARNING] Requested {num_episodes} episodes but only {total_episodes} available. Using all.")
        num_episodes = total_episodes

    # Number of transitions for the first num_episodes
    num_transitions = boundaries[num_episodes - 1] + 1

    os.makedirs(output_dir, exist_ok=True)

    # Slice .npy files
    for name in ["observations", "next_observations", "actions", "rewards", "dones"]:
        fpath = os.path.join(source_dir, f"{name}.npy")
        if os.path.exists(fpath):
            arr = np.load(fpath)
            np.save(os.path.join(output_dir, f"{name}.npy"), arr[:num_transitions])

    # Slice .npz states file
    npz_path = os.path.join(source_dir, "states.npz")
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        sliced = {key: data[key][:num_transitions] for key in data.files}
        np.savez(os.path.join(output_dir, "states.npz"), **sliced)

    # Slice initial_scene_states.pkl
    pkl_path = os.path.join(source_dir, "initial_scene_states.pkl")
    if os.path.exists(pkl_path):
        import pickle

        with open(pkl_path, "rb") as f:
            scene_states = pickle.load(f)
        with open(os.path.join(output_dir, "initial_scene_states.pkl"), "wb") as f:
            pickle.dump(scene_states[:num_episodes], f)

    # Slice episode_lengths.npy
    ep_len_path = os.path.join(source_dir, "episode_lengths.npy")
    if os.path.exists(ep_len_path):
        ep_lens = np.load(ep_len_path)
        np.save(os.path.join(output_dir, "episode_lengths.npy"), ep_lens[:num_episodes])

    # Copy image episode files
    src_img_dir = os.path.join(source_dir, "images")
    if os.path.isdir(src_img_dir):
        dst_img_dir = os.path.join(output_dir, "images")
        os.makedirs(dst_img_dir, exist_ok=True)
        for ep_idx in range(num_episodes):
            fname = f"episode_{ep_idx:05d}.npz"
            src_file = os.path.join(src_img_dir, fname)
            if os.path.exists(src_file):
                shutil.copy2(src_file, os.path.join(dst_img_dir, fname))

    print(f"  [{num_episodes} episodes] {num_transitions} transitions -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Extract episode subsets from a collected dataset.")
    parser.add_argument("--source_dir", type=str, required=True, help="Path to the full dataset (e.g. GearMesh_200).")
    parser.add_argument("--task_name", type=str, required=True, help="Short task name (e.g. GearMesh).")
    parser.add_argument(
        "--subset_sizes", type=int, nargs="+", default=[25, 50, 100], help="Episode counts to extract."
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(args.source_dir)
    print(f"[INFO] Source: {args.source_dir}")

    for size in sorted(args.subset_sizes):
        output_dir = os.path.join(base_dir, f"{args.task_name}_{size}")
        extract_subset(args.source_dir, size, output_dir)

    print("[INFO] Done.")


if __name__ == "__main__":
    main()
