#!/bin/bash
# Forge Training Script - 40% Randomization (rand_scale=1.4)
set -e
cd /workspace/isaaclab

SCALE=1.4
NUM_ENVS=1024
MAX_ITER=200

# # ── PegInsert ────────────────────────────────────────────────
# echo "========================================"
# echo "Training PegInsert (rand_scale=${SCALE})"
# echo "========================================"
# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/train_wandb.py \
#     --task Isaac-Forge-PegInsert-Direct-v0 \
#     --num_envs ${NUM_ENVS} \
#     --max_iterations ${MAX_ITER} \
#     --rand_scale ${SCALE} \
#     --headless \
#     --wandb-name "PegInsert_rand40" \
#     --experiment_name PegInsert

# echo "[DONE] PegInsert training complete"

# # ── GearMesh ─────────────────────────────────────────────────
# echo "========================================"
# echo "Training GearMesh (rand_scale=${SCALE})"
# echo "========================================"
# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/train_wandb.py \
#     --task Isaac-Forge-GearMesh-Direct-v0 \
#     --num_envs ${NUM_ENVS} \
#     --max_iterations ${MAX_ITER} \
#     --rand_scale ${SCALE} \
#     --headless \
#     --wandb-name "GearMesh_rand40" \
#     --experiment_name GearMesh

# echo "[DONE] GearMesh training complete"

# ── NutThread ────────────────────────────────────────────────
echo "========================================"
echo "Training NutThread (rand_scale=${SCALE})"
echo "========================================"
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/train_wandb.py \
    --task Isaac-Forge-NutThread-Direct-v0 \
    --num_envs ${NUM_ENVS} \
    --max_iterations ${MAX_ITER} \
    --rand_scale ${SCALE} \
    --headless \
    --wandb-name "NutThread_rand40" \
    --experiment_name NutThread

echo "[DONE] NutThread training complete"

echo ""
echo "========================================"
echo "All training complete! (rand_scale=${SCALE})"
echo "Models: logs/rl_games/Forge/{PegInsert,GearMesh,NutThread}/nn/Forge.pth"
echo "========================================"
