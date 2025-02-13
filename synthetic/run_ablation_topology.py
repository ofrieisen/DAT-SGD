import numpy as np
import pickle
import datetime
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import create_mixing_matrix
from solvers import decentralized_sgd, decentralized_anytime_sgd
from least_squares import DistributedLeastSquares


def run_ablation(method, params, output_folder=None):
    """
    Run a grid search ablation study over sigma, zeta, and topologies using multiple trials.

    Hyperparameters are provided in the dictionary 'params'. For example, params should include:
        - "seed": integer seed (e.g., 42)
        - "num_iter": maximum iterations (e.g., 10000)
        - "num_dim": dimension of the variable (e.g., 50)
        - "num_nodes": number of nodes (e.g., 25)
        - "eta_grid": list of candidate step sizes (e.g., [0.1, 0.05, 0.01, ...])
        - "sigma_values": list of sigma values (e.g., [0, 1, np.sqrt(10)])
        - "zeta_values": list of zeta values (e.g., [0, 1, np.sqrt(10)])
        - "topologies": list of topologies to test (e.g., ['ring', 'torus', 'centralized'])
        - "num_trials": number of independent trials per candidate (e.g., 5)
        - For anytime method:
              "averaging": either "running" or "momentum" (default "running")
              "gamma": momentum parameter (default 0.9)

    The results are stored in a nested dictionary and saved to a pickle file.
    Additionally, a JSON file with the configuration is stored in the same folder.
    """
    np.random.seed(params.get("seed", 42))

    num_iter = params["num_iter"]
    num_dim = params["num_dim"]
    n_nodes = params["num_nodes"]
    eta_grid = params["eta_grid"]
    sigma_values = params["sigma_values"]
    zeta_values = params["zeta_values"]
    topologies = params["topologies"]
    num_trials = params.get("num_trials", 5)

    averaging = params.get("averaging", "running")
    gamma = params.get("gamma", 0.9)

    results = {}

    # Initialize a base initial iterate X0 once by generating one random vector and replicating it.
    x0 = np.random.randn(num_dim)
    X0_init = np.tile(x0[:, np.newaxis], (1, n_nodes))
    base_state = np.random.get_state()

    for sigma in sigma_values:
        results[sigma] = {}
        for zeta in zeta_values:
            results[sigma][zeta] = {}
            for topology in topologies:
                # Create one problem instance for this (sigma, zeta) combination.
                problem = DistributedLeastSquares(num_dim, n_nodes, sigma, zeta)
                X0 = X0_init.copy()
                # init_state = base_state.copy()
                init_state = base_state


                candidate_results = []
                for eta in eta_grid:
                    trial_final_errors = []
                    trial_error_curves = []
                    for trial in range(num_trials):
                        np.random.set_state(init_state)
                        np.random.seed(params.get("seed", 42) + trial)
                        if method == "DSGD":
                            errors, _ = decentralized_sgd(problem, X0, create_mixing_matrix(topology, n_nodes),
                                                          eta, num_iter=num_iter)
                            errors_X = errors
                        elif method == "DAT-SGD":
                            errors_X, _, _, _ = decentralized_anytime_sgd(problem, X0,
                                                                          create_mixing_matrix(topology, n_nodes),
                                                                          eta, num_iter=num_iter,
                                                                          averaging=averaging, gamma=gamma)
                        else:
                            raise ValueError("Unknown method: " + method)
                        trial_error_curves.append(errors_X)
                        trial_final_errors.append(errors_X[-1])
                    avg_final_error = np.mean(trial_final_errors)
                    avg_error_curve = np.mean(np.array(trial_error_curves), axis=0)
                    candidate_results.append({
                        "eta": eta,
                        "avg_final_error": avg_final_error,
                        "trial_error_curves": trial_error_curves,
                        "avg_error_curve": avg_error_curve
                    })

                # Select the candidate with the lowest average final error.
                best_candidate = min(candidate_results, key=lambda c: c["avg_final_error"])
                best_eta = best_candidate["eta"]
                best_final_error = best_candidate["avg_final_error"]
                best_error_curve = best_candidate["avg_error_curve"]

                results[sigma][zeta][topology] = {
                    "best_eta": best_eta,
                    "best_final_error": best_final_error,
                    "best_error_curve": best_error_curve,
                    "candidate_results": candidate_results
                }
                print(f"Completed: σ={sigma:.2f}, ζ={zeta:.2f}, topology={topology}, "
                      f"best_eta={best_eta}, avg_final_error={best_final_error}")

    # Save results to hierarchical folder.
    if output_folder is None:
        output_folder = method  # e.g., "DSGD" or "DAT-SGD"
    output_dir = os.path.join("outputs", output_folder)
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"run_{timestamp}.pkl"
    output_file_path = os.path.join(output_dir, output_filename)
    with open(output_file_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Results saved to {output_file_path}")

    # Also, save the configuration to a JSON file in the same folder.
    import json
    config_filename = f"config_{timestamp}.json"
    config_file_path = os.path.join(output_dir, config_filename)
    with open(config_file_path, "w") as f:
        json.dump(params, f, indent=4)
    print(f"Config saved to {config_file_path}")

    return results


if __name__ == '__main__':
    method = "DSGD"  # or "DSGD"
    # output_folder = "ablation_runs"  # top-level folder for outputs

    params = {
        "seed": 42,
        "num_iter": 10000,
        "num_dim": 10,
        "num_nodes": 25,
        "eta_grid": [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001],
        "sigma_values": [0, 1, np.sqrt(10)],
        "zeta_values": [0, 1, np.sqrt(10)],
        "topologies": ['ring', 'torus', 'centralized'],
        "num_trials": 5,
        "averaging": "running",  # or "momentum"
        "gamma": 0.9
    }

    # run_ablation(method, params, output_folder=output_folder)
    run_ablation(method, params)
