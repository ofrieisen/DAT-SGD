import numpy as np
import pickle

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import create_mixing_matrix, generate_functions
from solvers import decentralized_sgd


def run_experiments():
    # For reproducibility (you can adjust or remove the seed as needed)
    np.random.seed(42)

    # Experiment parameters
    num_iter = 10000  # Run for 10^4 iterations
    num_dim = 50  # Dimension of the optimization variable

    # Grid of candidate learning rates to search over
    eta_grid = [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001]

    # Configurations:
    # Rows: sigma values (noise levels)
    sigma_values = [0, 1, 10]
    # Columns: zeta values (heterogeneity)
    zeta_values = [0, 1, 10]
    # Different network sizes
    node_values = [4, 20, 100]

    # Structure to store results in the following nested dictionary:
    # results[sigma][zeta][n_nodes] = {'best_eta': ..., 'error_curve': ..., 'final_error': ...}
    results = {}

    for sigma in sigma_values:
        results[sigma] = {}
        for zeta in zeta_values:
            results[sigma][zeta] = {}
            for n_nodes in node_values:
                # Create ring topology mixing matrix and local functions for the given configuration.
                P = create_mixing_matrix('ring', n_nodes)
                A, B = generate_functions(n_nodes, num_dim, zeta)
                # Initialize X (shape: (num_dim, n_nodes)) randomly.
                X0 = np.random.randn(num_dim, n_nodes)

                # Save the random state so that each candidate sees the same initial conditions and noise.
                init_random_state = np.random.get_state()

                best_eta = None
                best_error_curve = None
                best_final_error = np.inf

                # Grid search over candidate learning rates.
                for eta in eta_grid:
                    # Reset the random state so that each candidate uses the same noise sequence.
                    np.random.set_state(init_random_state)
                    errors, _ = decentralized_sgd(X0, P, A, B, eta, sigma, num_iter=num_iter)
                    final_error = errors[-1]
                    if final_error < best_final_error:
                        best_final_error = final_error
                        best_eta = eta
                        best_error_curve = errors

                # Save the best result for this configuration.
                results[sigma][zeta][n_nodes] = {
                    'best_eta': best_eta,
                    'error_curve': best_error_curve,
                    'final_error': best_final_error
                }
                print(
                    f"Completed: σ = {sigma}, ζ = {zeta}, n_nodes = {n_nodes}, best_eta = {best_eta}, final_error = {best_final_error}")

    # Save the results dictionary to a pickle file.
    with open("node_results.pkl", "wb") as f:
        pickle.dump(results, f)
    print("Results saved to node_results.pkl")


if __name__ == '__main__':
    run_experiments()
