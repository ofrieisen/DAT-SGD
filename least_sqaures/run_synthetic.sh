#!/bin/bash
# run_synthetic.sh

N_NODES=(9 25 100)
DIM=50
LR_GRID=(0.1 0.05 0.01 0.005 0.001 0.0005 0.0001)
TOPOLOGIES=(ring torus er centralized)
N_ITERS=100000
SEED=42
N_TRIALS=5


# Run with method "DSGD"
python run_experiment.py --method DSGD --seed $SEED --num_iter $N_ITERS --num_dim $DIM --num_nodes_grid $N_NODES \
    --eta_grid $LR_GRID --topologies $TOPOLOGIES --num_trials $N_TRIALS

# Run with method "DAT-SGD"
python run_experiment.py --method DAT-SGD --seed $SEED --num_iter $N_ITERS --num_dim $DIM --num_nodes_grid $N_NODES \
    --eta_grid $LR_GRID --topologies $TOPOLOGIES --num_trials $N_TRIALS