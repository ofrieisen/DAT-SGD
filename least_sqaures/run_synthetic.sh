#!/bin/bash
# run_synthetic.sh

N_NODES="4"
DIM=50
ETA_GRID="0.1 0.05 0.01 0.005 0.001 0.0005 0.0001"
TOPOLOGIES="ring torus exp"    #"ring torus er centralized"
N_ITERS=100000
SEED=42
N_TRIALS=5


# Run with method "DSGD"
python3 run_ablation.py --method DSGD --seed $SEED --num_iter $N_ITERS --num_dim $DIM --num_nodes_grid $N_NODES \
    --eta_grid $ETA_GRID --topologies $TOPOLOGIES --num_trials $N_TRIALS

# Run with method "DAT-SGD"
python3 run_ablation.py --method DAT-SGD --seed $SEED --num_iter $N_ITERS --num_dim $DIM --num_nodes_grid $N_NODES \
    --eta_grid $ETA_GRID --topologies $TOPOLOGIES --num_trials $N_TRIALS