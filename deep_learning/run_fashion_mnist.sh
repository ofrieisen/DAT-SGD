#!/bin/bash

DATASET="fashion_mnist"
MODEL="lenet"

N_WORKERS=(8)
N_EPOCHS=200
TOPOLOGIES=("ring")
OPTIMIZERS=("sgd" "anytime-sgd")
LEARNING_RATES=(0.1 0.01 0.001)
BATCH_SIZE=100
MOMENTUM=0.9
CLASSES_PER_WORKER=(2 4 10)
#DIRICHLET_ALPHAS=(10 0.1)

EVAL_INTERVAL=5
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

# Maximum number of concurrent jobs (e.g., twice the number of GPUs)
max_jobs=$(( ${#AVAILABLE_GPUS[@]} * 2 ))
global_job_counter=0

# Function to wait until the number of running background jobs is less than max_jobs.
function wait_for_slot {
  while [ "$(jobs -r | wc -l)" -ge "$max_jobs" ]; do
      sleep 5  # wait 5 seconds before checking again
  done
}

# Iterate over all configurations, outer loop over heterogeneity
for classes_per_worker in "${CLASSES_PER_WORKER[@]}"; do
  # Then iterate over each topology
  for topology in "${TOPOLOGIES[@]}"; do
    # Next, loop over the number of workers
    for n_worker in "${N_WORKERS[@]}"; do
      # Next, iterate over the optimizers
      for optimizer in "${OPTIMIZERS[@]}"; do
        # Then, loop over the learning rates
        for lr in "${LEARNING_RATES[@]}"; do
          # Finally, perform multiple trials with different seeds
          for trial in $(seq 1 $N_TRIALS); do
            # Calculate a new seed (or use SEED+trial)
            current_seed=$(( SEED + trial ))
            # Assign a GPU in a true round-robin fashion using a global counter:
            gpu_id_index=$(( global_job_counter % ${#AVAILABLE_GPUS[@]} ))
            gpu_id=${AVAILABLE_GPUS[$gpu_id_index]}
            global_job_counter=$(( global_job_counter + 1 ))

            config_id="${classes_per_worker}_${topology}_${n_worker}_${optimizer}_${lr}_${current_seed}"
            echo "Launching config: $config_id on GPU $gpu_id"

            # Launch the job in the background.
            python3 main.py --dataset "$DATASET" --model "$MODEL" --num_epochs "$N_EPOCHS" \
                           --num_workers "$n_worker" --topology "$topology" --optimizer "$optimizer" \
                           --learning_rate "$lr" --batch_size "$BATCH_SIZE" --momentum "$MOMENTUM" \
                           --classes_per_worker "$classes_per_worker" --seed "$current_seed" --gpu_id "$gpu_id" $WANDB_FLAG \
                           --experiment_name Decentralized-FashionMNIST-LeNet-gn-after-maxpool --eval_interval $EVAL_INTERVAL &

            # Wait if the number of concurrent background jobs reaches max_jobs.
            wait_for_slot
          done
        done
      done
    done
  done
done

# Wait for any remaining background jobs to finish.
wait
echo "All jobs completed."