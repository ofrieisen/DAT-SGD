#!/bin/bash

DATASET="cifar10"
MODEL="vgg11"

N_WORKERS=(25)
N_EPOCHS=500
TOPOLOGIES=("ring" "one-peer-exp")
OPTIMIZERS=("sgd" "anytime-sgd")
LEARNING_RATES=(0.1 0.01 0.001)
BATCH_SIZE=64
MOMENTUM=0.9
CLASSES_PER_WORKER=(2 6 10)
#DIRICHLET_ALPHAS=(10 0.1)

EVAL_INTERVAL=20
SEED=42
N_TRIALS=3

# Define available GPU ids (for instance, if you have 8 GPUs)
AVAILABLE_GPUS=(0 1 2 3 4 5 6 7)

# Ask user whether to log wandb
while true; do
    read -p "Log wandb? (Y/N): " answer
    case $answer in
        [Yy]* ) WANDB_FLAG="--log_wandb"; break;;
        [Nn]* ) WANDB_FLAG=""; break;;
        * ) echo "Invalid input. Please answer Y or N.";;
    esac
done

# Maximum number of concurrent jobs equals twice the number of available GPUs (2 runs per GPU).
max_jobs=$(( ${#AVAILABLE_GPUS[@]} * 2 ))
job_count=0

# Global job counter for round-robin GPU assignment
global_job_counter=0

for classes_per_worker in "${CLASSES_PER_WORKER[@]}"; do
  for topology in "${TOPOLOGIES[@]}"; do
    for n_worker in "${N_WORKERS[@]}"; do
      for optimizer in "${OPTIMIZERS[@]}"; do
        for lr in "${LEARNING_RATES[@]}"; do
          for trial in $(seq 1 $N_TRIALS); do
            # Calculate a new seed (or use SEED+trial)
            current_seed=$((SEED + trial))
            # Assign a GPU in a true round-robin fashion using the global counter:
            gpu_id_index=$(( global_job_counter % ${#AVAILABLE_GPUS[@]} ))
            gpu_id=${AVAILABLE_GPUS[$gpu_id_index]}
            global_job_counter=$((global_job_counter + 1))

            echo "--------------------------------------------------------------------------------------------------------------------------------------------------------------------------"
            echo "Running CIFAR10 + VGG11 experiment with ${n_worker} workers, topology=${topology}, optimizer=${optimizer}, lr=${lr}, seed=${current_seed}, gpu_id=${gpu_id}, classes_per_worker=${classes_per_worker}"
            echo "--------------------------------------------------------------------------------------------------------------------------------------------------------------------------"
            python3 main.py --dataset "$DATASET" --model "$MODEL" --num_epochs "$N_EPOCHS" \
                           --num_workers "$n_worker" --topology "$topology" --optimizer "$optimizer" \
                           --learning_rate "$lr" --batch_size "$BATCH_SIZE" --momentum "$MOMENTUM" \
                           --classes_per_worker "$classes_per_worker" --seed "$current_seed" --gpu_id "$gpu_id" $WANDB_FLAG \
                           --experiment_name Decentralized-CIFAR10-VGG11 --eval_interval $EVAL_INTERVAL &
            job_count=$((job_count + 1))
            # If we've launched the maximum number of concurrent jobs, wait for one to finish.
            if [ "$job_count" -ge "$max_jobs" ]; then
              wait -n
              job_count=$((job_count - 1))
            fi
          done
        done
      done
    done
  done
done

# Wait for all background jobs to finish.
wait