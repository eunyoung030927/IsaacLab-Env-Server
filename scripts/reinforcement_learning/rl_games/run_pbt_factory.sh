#!/bin/bash
# PBT Training Script for Factory Tasks
# Usage: ./run_pbt_factory.sh [NUM_WORKERS] [TASK_NAME]

NUM_WORKERS=${1:-4}  # Default: 4 workers (adjust based on GPU memory)
TASK=${2:-"Isaac-Factory-PegInsert-v0"}
WORKSPACE="factory_pbt_$(date +%Y%m%d_%H%M%S)"
DIRECTORY="/workspace/isaaclab/logs/pbt"
NUM_ENVS=128  # Reduce if GPU memory is limited

echo "========================================"
echo "Starting PBT Training"
echo "Task: $TASK"
echo "Workers: $NUM_WORKERS"
echo "Environments per worker: $NUM_ENVS"
echo "Workspace: $WORKSPACE"
echo "========================================"

# Create directory if not exists
mkdir -p $DIRECTORY

# Launch workers
for i in $(seq 0 $((NUM_WORKERS-1))); do
    echo "Launching worker $i..."
    ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/train_wandb.py \
        --task=$TASK \
        --num_envs=$NUM_ENVS \
        --headless \
        --seed=$i \
        --wandb-project="IsaacLab-Factory-PBT" \
        --wandb-name="pbt_${TASK}_worker_${i}" \
        --wandb-tags "pbt" "worker_$i" \
        agent.pbt.enabled=True \
        agent.pbt.num_policies=$NUM_WORKERS \
        agent.pbt.policy_idx=$i \
        agent.pbt.workspace=$WORKSPACE \
        agent.pbt.directory=$DIRECTORY \
        > "${DIRECTORY}/worker_${i}.log" 2>&1 &
    
    # Small delay to prevent race conditions
    sleep 5
done

echo "========================================"
echo "All workers launched!"
echo "Logs: ${DIRECTORY}/worker_*.log"
echo "To monitor: tail -f ${DIRECTORY}/worker_0.log"
echo "To stop all: pkill -f train_wandb.py"
echo "========================================"

# Wait for all background jobs
wait
echo "Training complete!"
