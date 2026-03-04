#!/bin/bash
# Data Collection Script for Forge Tasks (BC Training)
# Collects 200 demos per task, then extracts subsets (25, 50, 100).
# Subsets are strict prefixes: 25 ⊂ 50 ⊂ 100 ⊂ 200

set -e

# # ── GearMesh ─────────────────────────────────────────────────────────
# echo "========================================"
# echo "Collecting GearMesh 200 demos"
# echo "========================================"
# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
#     --task Isaac-Forge-GearMesh-Direct-v0 \
#     --num_envs 50 \
#     --checkpoint /workspace/isaaclab/logs/rl_games/Forge/GearMesh/nn/Forge.pth \
#     --num_demos 200 \
#     --max_episode_length 100 \
#     --terminate_on_success \
#     --success_only \
#     --dataset_dir /workspace/isaaclab/datasets/forge2/GearMesh_200 \
#     --headless

# echo "[DONE] GearMesh - 200 demos collected"

# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
#     --source_dir /workspace/isaaclab/datasets/forge2/GearMesh_200 \
#     --task_name GearMesh \
#     --subset_sizes 25 50 100

# echo "[DONE] GearMesh - subsets extracted"

# # ── NutThread ────────────────────────────────────────────────────────
# echo "========================================"
# echo "Collecting NutThread 200 demos"
# echo "========================================"
# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
#     --task Isaac-Forge-NutThread-Direct-v0 \
#     --num_envs 50 \
#     --checkpoint /workspace/isaaclab/logs/rl_games/Forge/NutThread/nn/Forge.pth \
#     --num_demos 200 \
#     --max_episode_length 130 \
#     --terminate_on_success \
#     --success_only \
#     --dataset_dir /workspace/isaaclab/datasets/forge2/NutThread_200 \
#     --headless

# echo "[DONE] NutThread - 200 demos collected"

# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
#     --source_dir /workspace/isaaclab/datasets/forge2/NutThread_200 \
#     --task_name NutThread \
#     --subset_sizes 25 50 100

# echo "[DONE] NutThread - subsets extracted"

# ── PegInsert ────────────────────────────────────────────────────────
echo "========================================"
echo "Collecting PegInsert 200 demos"
echo "========================================"
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
    --task Isaac-Forge-PegInsert-Direct-v0 \
    --num_envs 50 \
    --checkpoint /workspace/isaaclab/logs/rl_games/Forge/PegInsert/nn/Forge.pth \
    --num_demos 200 \
    --max_episode_length 50 \
    --terminate_on_success \
    --success_only \
    --dataset_dir /workspace/isaaclab/datasets/forge2/PegInsert_200 \
    --headless

echo "[DONE] PegInsert - 200 demos collected"

./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
    --source_dir /workspace/isaaclab/datasets/forge2/PegInsert_200 \
    --task_name PegInsert \
    --subset_sizes 25 50 100

echo "[DONE] PegInsert - subsets extracted"

# ── Summary ──────────────────────────────────────────────────────────
echo ""
echo "========================================"
echo "All collections complete!"
echo "Datasets: /workspace/isaaclab/datasets/forge2/"
echo "  GearMesh_25/ GearMesh_50/ GearMesh_100/ GearMesh_200/"
echo "  NutThread_25/ NutThread_50/ NutThread_100/ NutThread_200/"
echo "  PegInsert_25/ PegInsert_50/ PegInsert_100/ PegInsert_200/"
echo "========================================"
