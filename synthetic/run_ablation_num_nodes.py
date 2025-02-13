
import numpy as np
import pickle

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import create_mixing_matrix
from solvers import decentralized_sgd, decentralized_anytime_sgd
from least_squares import DistributedLeastSquares


def run_ablation_num_nodes(methods, output_file, params):
    """
    Run an ablation study that varies the number of nodes.

    For a fixed topology (specified in params["topology"]) and for each combination of
    sigma (gradient noise variance) and zeta (heterogeneity) as before, we run experiments
    for different numbers of nodes (provided in params["num_nodes_list"]). For each configuration,
    we run both methods (e.g. "DSGD" and "DAT-SGD") over a grid of learning rates (params["eta_grid"])
    and select the candidate that reaches a target error the fastest.

    The candidate selection uses the iteration (based on the error trajectory for the averaged iterate
    X) at which the consensus error first drops below params["target"]. The results are stored in a nested
    dictionary with keys: results[m][sigma][zeta][method].

    Parameters in params (all required):
      - "seed": integer seed (e.g., 42)
      - "num_iter": maximum iterations (e.g., 10000)
      - "num_dim": dimension (e.g., 50)
      - "num_nodes_list": list of node counts (e.g., [10, 25, 50, 100])
      - "eta_grid": list of candidate step sizes (e.g., [0.1, 0.05, 0.01, ...])
      - "sigma_values": list of sigma values (e.g., [0, 1, 10])
      - "zeta_values": list of zeta values (e.g., [0, 1, np.sqrt(10)])
      - "topology": a fixed topology string (e.g., "ring")
      - "target": target consensus error (e.g., 1e-3)

    For the anytime method, additional parameters:
      - "averaging": "running" or "momentum" (default "running")
      - "gamma": momentum parameter (default 0.9)

    :param methods: list of methods to run, e.g., ["DSGD", "DAT-SGD"]
    :param output_file: filename to save the results (pickle)
    :param params: dictionary of parameters.
    """
    np.random.seed(params.get("seed", 42))

    num_iter = params["num_iter"]
    num_dim = params["num_dim"]
    eta_grid = params["eta_grid"]
    sigma_values = params["sigma_values"]
    zeta_values = params["zeta_values"]
    topology = params["topology"]
    target = params["target"]
    num_nodes_list = params["num_nodes_list"]

    # Extra parameters for anytime solver.
    averaging = params.get("averaging", "running")
    gamma = params.get("gamma", 0.9)

    results = {}
    for m in num_nodes_list:
        results[m] = {}
        for sigma in sigma_values:
            results[m][sigma] = {}
            for zeta in zeta_values:
                results[m][sigma][zeta] = {}
                for method in methods:
                    # Create mixing matrix for current m and fixed topology.
                    P = create_mixing_matrix(topology, m)

                    # Create the problem instance.
                    problem = DistributedLeastSquares(num_dim, m, sigma, zeta)

                    # Initialize X0: a single vector replicated for all nodes.
                    x0 = np.random.randn(num_dim)
                    X0 = np.tile(x0[:, np.newaxis], (1, m))

                    # Save the random state so every candidate sees the same noise.
                    init_state = np.random.get_state()

                    candidate_results = []
                    for eta in eta_grid:
                        np.random.set_state(init_state)
                        if method == "DSGD":
                            errors, _ = decentralized_sgd(problem, X0, P, eta, num_iter=num_iter, tol=target)
                            errors_X = errors
                            errors_W = errors  # for DSGD, we only have one error curve
                        elif method == "DAT-SGD":
                            errors_X, errors_W, _, _ = decentralized_anytime_sgd(problem, X0, P, eta,
                                                                                 num_iter=num_iter, tol=target,
                                                                                 averaging=averaging, gamma=gamma)
                        else:
                            raise ValueError("Unknown method: " + method)

                        errors_array = np.array(errors_X)
                        indices = np.where(errors_array <= target)[0]
                        if len(indices) > 0:
                            iter_to_target = indices[0] + 1  # count iterations starting at 1
                        else:
                            iter_to_target = np.inf
                        candidate_results.append((eta, iter_to_target, errors_array[-1], errors_X, errors_W))

                    reached = [cand for cand in candidate_results if cand[1] < np.inf]
                    if reached:
                        best_candidate = min(reached, key=lambda c: c[1])
                    else:
                        best_candidate = min(candidate_results, key=lambda c: c[2])
                    best_eta, best_iter_to_target, best_final_error, best_error_curve_X, best_error_curve_W = best_candidate

                    results[m][sigma][zeta][method] = {
                        "best_eta": best_eta,
                        "error_curve": best_error_curve_X,
                        "error_curve_W": best_error_curve_W,
                        "final_error": best_final_error,
                        "iter_to_target": best_iter_to_target
                    }
                    print(f"Completed: m={m}, σ={sigma}, ζ={zeta}, method={method}, best_eta={best_eta}, "
                          f"iter_to_target={best_iter_to_target}, final_error={best_final_error}")

    with open(output_file, "wb") as f:
        pickle.dump(results, f)
    print(f"Results saved to {output_file}")


if __name__ == '__main__':
    params = {
        "seed": 42,
        "num_iter": 10000,
        "num_dim": 50,
        "num_nodes_list": [10, 25, 50, 100],
        "eta_grid": [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001],
        "sigma_values": [0, 1, 10],
        "zeta_values": [0, 1, np.sqrt(10)],
        "topology": "ring",  # fixed topology for this experiment
        "target": 1e-3,
        # Anytime solver parameters:
        "averaging": "momentum",  # or "running"
        "gamma": 0.9
    }
    # We want to run both methods.
    methods = ["DSGD", "DAT-SGD"]
    run_ablation_num_nodes(methods, "vary_m_results.pkl", params)



if __name__ == '__main__':
    plot_ablation_vary_m()