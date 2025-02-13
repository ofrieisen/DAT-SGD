import numpy as np
import pickle

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from utils import create_mixing_matrix, generate_functions
from solvers import decentralized_sgd, decentralized_anytime_sgd


def run_ablation(method, output_file):
    np.random.seed(42)

    num_iter = 10000  # 10^4 iterations
    num_dim = 50      # dimension of the variable
    n_nodes = 25      # fixed network size
    eta_grid = [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001]

    # Ablation over sigma (rows) and zeta (columns)
    sigma_values = [0, 1, 10]
    zeta_values = [0, 1, np.sqrt(10)]
    # Topologies to test: torus, ring, and centralized ('complete')
    topologies = ['torus', 'ring', 'centralized']

    # Structure: results[sigma][zeta][topology] = {best_eta, error_curve, final_error}
    results = {}

    # Define target error for selection.
    target = 1e-3

    for sigma in sigma_values:
        results[sigma] = {}
        for zeta in zeta_values:
            results[sigma][zeta] = {}
            for topology in topologies:
                # Create the mixing matrix for the given topology.
                P = create_mixing_matrix(topology, n_nodes)
                # Generate local function parameters.
                A, B = generate_functions(n_nodes, num_dim, zeta)
                # Random initial condition X (shape: num_dim x n_nodes)
                X0 = np.random.randn(num_dim, n_nodes)
                # Save the random state so every candidate sees the same noise.
                init_random_state = np.random.get_state()

                # List to store candidate results:
                # Each candidate is a tuple: (eta, iter_to_target, final_error, error_curve)
                candidate_results = []

                # Grid search over candidate learning rates.
                for eta in eta_grid:
                    np.random.set_state(init_random_state)
                    if method == 'DSGD':
                        errors, _ = decentralized_sgd(X0, P, A, B, eta, sigma, num_iter=num_iter)
                    elif method == 'DAT-SGD':
                        errors, _ = decentralized_anytime_sgd(X0, P, A, B, eta, sigma, num_iter=num_iter)
                    else:
                        raise ValueError('Unknown method')

                    # Determine the first iteration at which error <= target (if any)
                    errors_array = np.array(errors)
                    indices = np.where(errors_array <= target)[0]
                    if len(indices) > 0:
                        # Iteration indices start at 0; we add 1 if you want to display iteration count starting at 1.
                        iter_to_target = indices[0] + 1
                    else:
                        iter_to_target = np.inf

                    candidate_results.append((eta, iter_to_target, errors[-1], errors))

                # Decide on the best candidate:
                # If at least one candidate reached the target error, choose the one that did so the fastest.
                reached_candidates = [cand for cand in candidate_results if cand[1] < np.inf]
                if reached_candidates:
                    best_candidate = min(reached_candidates, key=lambda x: x[1])
                else:
                    # Otherwise, choose the candidate with the lowest final error.
                    best_candidate = min(candidate_results, key=lambda x: x[2])

                best_eta, best_iter_to_target, best_final_error, best_error_curve = best_candidate

                results[sigma][zeta][topology] = {
                    'best_eta': best_eta,
                    'error_curve': best_error_curve,
                    'final_error': best_final_error,
                    'iter_to_target': best_iter_to_target
                }
                print(
                    f"Completed: σ={sigma}, ζ={zeta}, topology={topology}, "
                    f"best_eta={best_eta}, iter_to_target={best_iter_to_target}, final_error={best_final_error}"
                )

    # Save the results to a pickle file.
    with open(f"{output_file}", "wb") as f:
        pickle.dump(results, f)
    print(f"Results saved to {output_file}")


if __name__ == '__main__':
    # method = 'DSGD'
    method = 'DAT-SGD'
    output_file = 'topology_results.pkl' if method == 'DSGD' else 'topology_results_anytime.pkl'

    run_ablation(method, output_file)
