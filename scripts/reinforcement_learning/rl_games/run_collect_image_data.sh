#!/bin/bash
# Forge3 Image Data Collection Script
# terminate_on_success=False (미지정) → 균일한 고정 길이 에피소드 수집
# 수집 후 25/50/100 subset 자동 추출
set -e
cd /workspace/isaaclab

DATASET_BASE=/workspace/isaaclab/datasets/forge3_image

# ── GearMesh ─────────────────────────────────────────────────────────
echo "========================================"
echo "Collecting GearMesh 200 image demos"
echo "========================================"
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_image_data.py \
    --task Isaac-Forge-GearMesh-Direct-v0 \
    --num_envs 4 \
    --checkpoint /workspace/isaaclab/logs/rl_games/Forge/GearMesh/nn/Forge.pth \
    --num_demos 200 \
    --max_episode_length 100 \
    --image_width 84 --image_height 84 \
    --dataset_dir ${DATASET_BASE}/GearMesh_200 \
    --headless

echo "[DONE] GearMesh - 200 image demos collected"

./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
    --source_dir ${DATASET_BASE}/GearMesh_200 \
    --task_name GearMesh \
    --subset_sizes 25 50 100

echo "[DONE] GearMesh - subsets extracted"

# ── PegInsert ────────────────────────────────────────────────────────
echo "========================================"
echo "Collecting PegInsert 200 image demos"
echo "========================================"
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_image_data.py \
    --task Isaac-Forge-PegInsert-Direct-v0 \
    --num_envs 4 \
    --checkpoint /workspace/isaaclab/logs/rl_games/Forge/PegInsert/nn/Forge.pth \
    --num_demos 200 \
    --max_episode_length 60 \
    --image_width 84 --image_height 84 \
    --dataset_dir ${DATASET_BASE}/PegInsert_200 \
    --headless

echo "[DONE] PegInsert - 200 image demos collected"

./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
    --source_dir ${DATASET_BASE}/PegInsert_200 \
    --task_name PegInsert \
    --subset_sizes 25 50 100

echo "[DONE] PegInsert - subsets extracted"

# ── NutThread ────────────────────────────────────────────────────────
echo "========================================"
echo "Collecting NutThread 200 image demos"
echo "========================================"
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_image_data.py \
    --task Isaac-Forge-NutThread-Direct-v0 \
    --num_envs 4 \
    --checkpoint /workspace/isaaclab/logs/rl_games/Forge/NutThread/nn/Forge.pth \
    --num_demos 200 \
    --max_episode_length 120 \
    --image_width 84 --image_height 84 \
    --dataset_dir ${DATASET_BASE}/NutThread_200 \
    --headless

echo "[DONE] NutThread - 200 image demos collected"

./isaaclab.sh -p scripts/reinforcement_learning/rl_games/extract_subsets.py \
    --source_dir ${DATASET_BASE}/NutThread_200 \
    --task_name NutThread \
    --subset_sizes 25 50 100

echo "[DONE] NutThread - subsets extracted"

# ── 수집 후 자동 검증 ────────────────────────────────────────
echo ""
echo "========================================"
echo "Starting data verification"
echo "========================================"

for TASK in GearMesh PegInsert NutThread; do
    echo ""
    echo "── Verifying ${TASK} ──"
    /workspace/venv/bin/python3 scripts/reinforcement_learning/rl_games/verify_dataset.py \
        --dataset_dir ${DATASET_BASE}/${TASK}_200 \
        --compare_dir /workspace/isaaclab/datasets/forge2/${TASK}_200
done

echo ""
echo "========================================"
echo "All collections and verifications complete!"
echo "Datasets: ${DATASET_BASE}/"
echo "========================================"
