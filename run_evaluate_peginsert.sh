#!/bin/bash

# model path 
CHECKPOINT="/workspace/isaaclab/logs/rl_games/Forge/PegInsert/nn/Forge.pth"

# Repeat from 0 to 5
for seed in {0..5}
do
    echo "========================================"
    echo "Running simulation with SEED: $seed"
    echo "========================================"

    ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/play_success.py \
        --task Isaac-Forge-PegInsert-Direct-v0 \
        --num_envs 32 \
        --checkpoint "$CHECKPOINT" \
        --seed $seed \
        --num_episodes 150

    echo "Finished seed $seed"
    sleep 2 # 2 seconds wait (for safety)
done

# ./run_evaluate_peginsert.sh > result_seeds.txt 