#!/bin/bash
# Data Collection Script for Forge Tasks (BC Training)
# Collects 100 demos per task, then extracts subset (50).
# Subsets are strict prefixes: 50 ⊂ 100

set -e

# ── GearMesh ─────────────────────────────────────────────────────────
echo "========================================"
echo "Collecting GearMesh 100 demos"
echo "========================================"
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
    --task Isaac-Forge-GearMesh-Direct-v0 \
    --num_envs 50 \
    --checkpoint /workspace/isaaclab/logs/rl_games/Forge/GearMesh/nn/Forge.pth \
    --num_demos 100 \
    --max_episode_length 100 \
    --dataset_dir /workspace/isaaclab/datasets/forge4/GearMesh_100
    # --headless

echo "[DONE] GearMesh - 100 demos collected"

./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
    --source_dir /workspace/isaaclab/datasets/forge4/GearMesh_100 \
    --task_name GearMesh \
    --subset_sizes 50

echo "[DONE] GearMesh - subsets extracted"

# ── NutThread ────────────────────────────────────────────────────────
echo "========================================"
echo "Collecting NutThread 100 demos"
echo "========================================"
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
    --task Isaac-Forge-NutThread-Direct-v0 \
    --num_envs 50 \
    --checkpoint /workspace/isaaclab/logs/rl_games/Forge/NutThread/nn/Forge.pth \
    --num_demos 100 \
    --max_episode_length 130 \
    --dataset_dir /workspace/isaaclab/datasets/forge4/NutThread_100
    # --headless

echo "[DONE] NutThread - 100 demos collected"

./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
    --source_dir /workspace/isaaclab/datasets/forge4/NutThread_100 \
    --task_name NutThread \
    --subset_sizes 50

echo "[DONE] NutThread - subsets extracted"

# # ── PegInsert ────────────────────────────────────────────────────────
# echo "========================================"
# echo "Collecting PegInsert 100 demos"
# echo "========================================"
# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
#     --task Isaac-Forge-PegInsert-Direct-v0 \
#     --num_envs 50 \
#     --checkpoint /workspace/isaaclab/logs/rl_games/Forge/PegInsert/nn/Forge.pth \
#     --num_demos 100 \
#     --max_episode_length 50 \
#     --dataset_dir /workspace/isaaclab/datasets/forge4/PegInsert_100 \
#     --headless

# echo "[DONE] PegInsert - 100 demos collected"

# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
#     --source_dir /workspace/isaaclab/datasets/forge4/PegInsert_100 \
#     --task_name PegInsert \
#     --subset_sizes 50

# echo "[DONE] PegInsert - subsets extracted"

# ── Summary ──────────────────────────────────────────────────────────
echo ""
echo "========================================"
echo "All collections complete!"
echo "Datasets: /workspace/isaaclab/datasets/forge4/"
echo "  GearMesh_50/ GearMesh_100/"
echo "  NutThread_50/ NutThread_100/"
echo "  PegInsert_50/ PegInsert_100/"
echo "========================================"
