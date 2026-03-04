"""Verify forge dataset quality after collection.

Outputs episode total reward in "mean +/- std" format for direct comparison
with model evaluation results (e.g., "113.012 +/- 99.295").

Usage:
    python verify_dataset.py --dataset_dir /workspace/isaaclab/datasets/forge3/GearMesh_200
    python verify_dataset.py --dataset_dir /workspace/isaaclab/datasets/forge3/GearMesh_200 \
        --compare_dir /workspace/isaaclab/datasets/forge2/GearMesh_200
"""

import argparse
import os

import numpy as np


def load_dataset(dataset_dir):
    rewards = np.load(os.path.join(dataset_dir, "rewards.npy"))
    dones = np.load(os.path.join(dataset_dir, "dones.npy"))
    actions = np.load(os.path.join(dataset_dir, "actions.npy"))
    observations = np.load(os.path.join(dataset_dir, "observations.npy"))
    return rewards, dones, actions, observations


def get_episode_boundaries(dones):
    ends = np.where(dones >= 0.5)[0]
    starts = np.concatenate([[0], ends[:-1] + 1])
    return starts, ends


def analyze_dataset(dataset_dir, label=""):
    rewards, dones, actions, observations = load_dataset(dataset_dir)
    starts, ends = get_episode_boundaries(dones)
    num_episodes = len(ends)
    ep_lengths = ends - starts + 1

    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_dir} {label}")
    print(f"{'=' * 60}")

    # [1] 기본 통계
    print(f"\n[1] 기본 통계")
    print(f"  에피소드 수: {num_episodes}")
    print(f"  총 transitions: {len(rewards)}")
    print(
        f"  에피소드 길이: mean={ep_lengths.mean():.1f}, "
        f"std={ep_lengths.std():.1f}, "
        f"min={ep_lengths.min()}, max={ep_lengths.max()}"
    )
    if ep_lengths.std() > 0:
        print(f"  [!] 에피소드 길이 편차 존재 (std={ep_lengths.std():.1f})")
    else:
        print(f"  [OK] 모든 에피소드 길이 동일 ({ep_lengths[0]})")

    # 에피소드별 reward 계산
    ep_mean_rewards = []
    ep_max_rewards = []
    ep_total_rewards = []
    for s, e in zip(starts, ends):
        ep_r = rewards[s : e + 1]
        ep_mean_rewards.append(ep_r.mean())
        ep_max_rewards.append(ep_r.max())
        ep_total_rewards.append(ep_r.sum())

    ep_mean_rewards = np.array(ep_mean_rewards)
    ep_max_rewards = np.array(ep_max_rewards)
    ep_total_rewards = np.array(ep_total_rewards)

    # [2] 핵심 지표: 모델 평가 결과와 직접 비교 가능
    print(f"\n[2] Episode Total Reward (모델 평가 비교용)")
    print(f"  ┌──────────────────────────────────────────────┐")
    print(
        f"  │  Episode Total Reward: "
        f"{ep_total_rewards.mean():.3f} +/- {ep_total_rewards.std():.3f}"
    )
    print(f"  └──────────────────────────────────────────────┘")

    # [3] 상세 reward 분포
    print(f"\n[3] Reward 상세 분포")
    print(f"  전체 step mean reward: {rewards.mean():.4f}")
    print(f"  에피소드 mean reward:  {ep_mean_rewards.mean():.4f} +/- {ep_mean_rewards.std():.4f}")
    print(f"  에피소드 max reward:   {ep_max_rewards.mean():.4f} +/- {ep_max_rewards.std():.4f}")
    print(f"  에피소드 total reward: {ep_total_rewards.mean():.3f} +/- {ep_total_rewards.std():.3f}")
    print(f"  에피소드 total reward range: [{ep_total_rewards.min():.3f}, {ep_total_rewards.max():.3f}]")

    # [4] 배치별 분석 (num_envs=50 가정)
    batch_size = 50
    num_batches = num_episodes // batch_size
    if num_batches > 1:
        print(f"\n[4] 배치별 품질 비교 (batch_size={batch_size})")
        batch_total_means = []
        for b in range(num_batches):
            b_start = b * batch_size
            b_end = min((b + 1) * batch_size, num_episodes)
            batch_totals = ep_total_rewards[b_start:b_end]
            batch_total_means.append(batch_totals.mean())
            print(
                f"  Batch {b} (ep {b_start:>3}-{b_end - 1:>3}): "
                f"total_reward = {batch_totals.mean():.3f} +/- {batch_totals.std():.3f}, "
                f"max_r = {ep_max_rewards[b_start:b_end].mean():.4f}"
            )

        batch_total_means = np.array(batch_total_means)
        max_diff = (batch_total_means.max() - batch_total_means.min()) / batch_total_means.mean() * 100
        if max_diff > 10:
            print(f"  [!] 배치 간 total reward 차이: {max_diff:.1f}% (> 10% 기준 초과)")
        else:
            print(f"  [OK] 배치 간 total reward 차이: {max_diff:.1f}% (< 10%)")

    # [5] Action 분포
    print(f"\n[5] Action 분포")
    print(f"  action shape: {actions.shape}")
    for i in range(actions.shape[1]):
        print(f"  action[{i}]: mean={actions[:, i].mean():.4f}, std={actions[:, i].std():.4f}")

    return {
        "num_episodes": num_episodes,
        "ep_lengths": ep_lengths,
        "ep_mean_rewards": ep_mean_rewards,
        "ep_max_rewards": ep_max_rewards,
        "ep_total_rewards": ep_total_rewards,
        "mean_reward": rewards.mean(),
    }


def compare_datasets(stats1, stats2, label1, label2):
    print(f"\n{'=' * 60}")
    print(f"비교: {label1} vs {label2}")
    print(f"{'=' * 60}")
    tr1, tr2 = stats1["ep_total_rewards"], stats2["ep_total_rewards"]
    print(f"  에피소드 수:         {stats1['num_episodes']} vs {stats2['num_episodes']}")
    print(f"  에피소드 길이:       {stats1['ep_lengths'].mean():.1f} vs {stats2['ep_lengths'].mean():.1f}")
    print(f"  ┌──────────────────────────────────────────────┐")
    print(f"  │  Total Reward: {tr1.mean():.3f} +/- {tr1.std():.3f}")
    print(f"  │  vs")
    print(f"  │  Total Reward: {tr2.mean():.3f} +/- {tr2.std():.3f}")
    print(f"  └──────────────────────────────────────────────┘")
    print(f"  step mean reward:    {stats1['mean_reward']:.4f} vs {stats2['mean_reward']:.4f}")
    print(
        f"  ep max reward:       "
        f"{stats1['ep_max_rewards'].mean():.4f} vs {stats2['ep_max_rewards'].mean():.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify forge dataset quality after collection.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to the dataset to verify.")
    parser.add_argument(
        "--compare_dir", type=str, default=None, help="Optional path to a reference dataset for comparison."
    )
    args = parser.parse_args()

    stats = analyze_dataset(args.dataset_dir)

    if args.compare_dir and os.path.exists(args.compare_dir):
        stats2 = analyze_dataset(args.compare_dir, label="(비교 대상)")
        compare_datasets(stats, stats2, args.dataset_dir, args.compare_dir)
