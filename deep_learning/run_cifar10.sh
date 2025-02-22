#!/bin/bash

DATASET="cifar10"
MODEL="vgg11"

N_WORKERS=(25)
N_EPOCHS=500
TOPOLOGIES=("one-peer-exp" "ring")
OPTIMIZERS=("sgd" "anytime-sgd")
LEARNING_RATES=(0.1 0.05 0.01 0.005 0.001)
BATCH_SIZE=64
MOMENTUM=0.9
CLASSES_PER_WORKER=(10 6 2)
#DIRICHLET_ALPHAS=(10 0.1)

SEED=42
N_TRIALS=3


# Ask user whether to log wandb MLMC usage
while true; do
    read -p "Log wandb? (Y/N): " answer
    case $answer in
        [Yy]* ) WANDB_FLAG="--log_wandb"; break;;
        [Nn]* ) WANDB_FLAG=""; break;;
        * ) echo "Invalid input. Please answer Y or N.";;
    esac
done


# Outer loop: Iterate over different heterogeneity setups
#for dir_alpha in "${DIRICHLET_ALPHAS[@]}"; do
for classes_per_worker in "${CLASSES_PER_WORKER[@]}"; do
  # Then iterate over each topology
  for topology in "${TOPOLOGIES[@]}"; do
    # Next, loop over the number of workers
    for n_worker in "${N_WORKERS[@]}"; do
      # Next, iterate over the optimizers
      for optimizer in "${OPTIMIZERS[@]}"; do
        # Then, loop over the learning rates
        for lr in "${LEARNING_RATES[@]}"; do
          for trial in $(seq 1 $N_TRIALS); do
            # Calculate a new seed (or use SEED+trial if you prefer that format)
            current_seed=$((SEED + trial))

            echo "--------------------------------------------------------------------------------------------------------------------------------------------------------------------------"
            echo "Running CIFAR10 + ResNet20 experiment with ${n_worker} workers connected via ${topology} topology, optimizer=${optimizer}, learning rate=${lr}, and seed=${current_seed}"
            echo "--------------------------------------------------------------------------------------------------------------------------------------------------------------------------"
            python main.py --dataset "$DATASET" --model "$MODEL" --num_epochs "$N_EPOCHS" \
                           --num_workers "$n_worker" --topology "$topology" --optimizer "$optimizer" \
                           --learning_rate "$lr" --batch_size "$BATCH_SIZE" --momentum "$MOMENTUM" \
                           --classes_per_worker "$classes_per_worker" --seed "$current_seed" $WANDB_FLAG \
                           --experiment_name Decentralized-CIFAR10-VGG11
#                           --dirichlet_alpha "$dir_alpha" --seed "$current_seed" $WANDB_FLAG
          done
        done
      done
    done
  done
done