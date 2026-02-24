# echo "Starting PegInsert task Training"
# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
#     --task Isaac-Forge-PegInsert-Direct-v0 \
#     --num_envs 50 \
#     --checkpoint /workspace/isaaclab/logs/rl_games/Forge/PegInsert/nn/Forge.pth \
#     --num_demos 200 \
#     --dataset_dir ./datasets/forge/PegInsert \
#     --max_episode_length 60 \
#     --headless

echo "Starting GearMesh task Training"
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
    --task Isaac-Forge-GearMesh-Direct-v0 \
    --num_envs 50 \
    --checkpoint /workspace/isaaclab/logs/rl_games/Forge/GearMesh/nn/Forge.pth \
    --num_demos 500 \
    --dataset_dir ./datasets/forge/GearMesh \
    --max_episode_length 120 \
    --headless

# echo "Starting NutThread task Training"
# ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/collect_data.py \
#     --task Isaac-Forge-NutThread-Direct-v0 \
#     --num_envs 50 \
#     --checkpoint /workspace/isaaclab/logs/rl_games/Forge/NutThread/nn/Forge.pth \
#     --num_demos 200 \
#     --dataset_dir ./datasets/forge/NutThread \
#     --max_episode_length 150 \
#     --headless
 