
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_ablation_nodes():
    # Load the results from the pickle file.
    with open("node_results.pkl", "rb") as f:
        results = pickle.load(f)

    # Define the sigma and zeta values from the results (rows and columns respectively).
    sigma_values = sorted(results.keys())  # e.g., [0, 1, 10]
    zeta_values = sorted(next(iter(results.values())).keys())  # e.g., [0, 1, 10]
    # Get the node values (assumed same for all configurations)
    node_values = sorted(next(iter(next(iter(results.values())).values())).keys())

    num_rows = len(sigma_values)
    num_cols = len(zeta_values)

    fig, axs = plt.subplots(num_rows, num_cols, figsize=(5 * num_cols, 4 * num_rows), sharex=True, sharey=True)

    # Ensure axs is a 2D array (handles cases with one row/column)
    if num_rows == 1:
        axs = np.expand_dims(axs, axis=0)
    if num_cols == 1:
        axs = np.expand_dims(axs, axis=1)

    for i, sigma in enumerate(sigma_values):
        for j, zeta in enumerate(zeta_values):
            ax = axs[i, j]
            for n_nodes in node_values:
                data = results[sigma][zeta][n_nodes]
                best_eta = data['best_eta']
                error_curve = data['error_curve']
                iterations = np.arange(1, len(error_curve) + 1)  # Avoid zero on log-scale
                ax.loglog(iterations, error_curve, linewidth=2,
                          label=f"n = {n_nodes} (η = {best_eta})")

            # Add a horizontal thick gray dashed line at y = 1e-3
            ax.axhline(y=1e-3, color='gray', linestyle='--', linewidth=3)
            ax.set_ylim([0.00001, 100])

            ax.set_title(f"σ = {sigma}, ζ = {zeta}")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Consensus Distance")
            ax.legend()
            ax.grid(True, which="both", linestyle="--")

    plt.tight_layout()
    plt.show()


def plot_ablation_topology():
    # Load the saved results.
    with open("topology_results.pkl", "rb") as f:
        results = pickle.load(f)

    sigma_values = sorted(results.keys())  # e.g., [0, 1, 10]
    zeta_values = sorted(next(iter(results.values())).keys())  # e.g., [0, 1, 10]
    topologies = ['ring', 'torus', 'centralized']
    # For labeling, we use 'complete' in place of 'centralized'
    topo_labels = {'ring': 'ring', 'torus': 'torus', 'centralized': 'complete'}

    num_rows = len(sigma_values)
    num_cols = len(zeta_values)

    fig, axs = plt.subplots(num_rows, num_cols, figsize=(5 * num_cols, 4 * num_rows), sharex=True, sharey=True)

    # Ensure axs is a 2D array.
    if num_rows == 1:
        axs = np.expand_dims(axs, axis=0)
    if num_cols == 1:
        axs = np.expand_dims(axs, axis=1)

    for i, sigma in enumerate(sigma_values):
        for j, zeta in enumerate(zeta_values):
            ax = axs[i][j]
            for topology in topologies:
                data = results[sigma][zeta][topology]
                best_eta = data['best_eta']
                error_curve = data['error_curve']
                iterations = np.arange(1, len(error_curve) + 1)
                ax.loglog(iterations, error_curve, linewidth=2,
                          label=f"{topo_labels[topology]} (η={best_eta})")
            # Add a horizontal thick gray dashed line at 1e-3.
            ax.axhline(y=1e-3, color='gray', linestyle='--', linewidth=3)
            ax.set_ylim([0.00001, 100])

            ax.set_title(fr"$\sigma^2$ = {round(sigma ** 2)}, $\zeta^2$ = {round(zeta ** 2)}")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Consensus Distance")
            ax.legend()
            ax.grid(True, which="both", linestyle="--")

    plt.tight_layout()
    plt.show()


def plot_ablation_topology_comparison():
    # Load results for each method from pickle files.
    # It is assumed that both dictionaries have the same structure:
    # results[sigma][zeta][topology] = { 'best_eta': ..., 'error_curve': ..., ... }
    with open("topology_results.pkl", "rb") as f:
        results_dsgd = pickle.load(f)
    with open("topology_results_anytime.pkl", "rb") as f:
        results_anytime = pickle.load(f)

    # Define the configurations (the keys should match those stored in the results)
    sigma_values = sorted(results_dsgd.keys())  # e.g., [0, 1, 10]
    zeta_values = sorted(next(iter(results_dsgd.values())).keys())  # e.g., [0, 1, np.sqrt(10)]
    # topologies = ['torus', 'ring', 'centralized']
    topologies = ['torus', 'ring']
    # For legend, rename 'centralized' to 'complete'
    topo_labels = {'torus': 'torus', 'ring': 'ring', 'centralized': 'complete'}
    # Fixed color coding for each topology.
    topo_colors = {'torus': 'red', 'ring': 'blue', 'centralized': 'green'}

    # Create a figure with subplots arranged as rows = sigma, columns = zeta.
    n_rows = len(sigma_values)
    n_cols = len(zeta_values)
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), sharex=True, sharey=True)

    # Ensure axs is a 2D array.
    if n_rows == 1:
        axs = np.array([axs])
    if n_cols == 1:
        axs = np.array([[ax] for ax in axs])

    # Loop over sigma and zeta configurations.
    for i, sigma in enumerate(sigma_values):
        for j, zeta in enumerate(zeta_values):
            ax = axs[i, j]
            iterations = None  # will be set based on length of error curve

            # For each topology, plot the error curves for both methods.
            for topology in topologies:
                # Get the error curve for the anytime version (DAT-SGD)
                error_curve_anytime = results_anytime[sigma][zeta][topology]['error_curve']
                if iterations is None:
                    iterations = np.arange(1, len(error_curve_anytime) + 1)
                # Solid line for DAT-SGD (anytime)
                ax.loglog(iterations, error_curve_anytime,
                          linestyle='-', linewidth=3, color=topo_colors[topology])

                # Get the error curve for standard decentralized SGD (D-SGD)
                error_curve_dsgd = results_dsgd[sigma][zeta][topology]['error_curve']
                ax.loglog(iterations, error_curve_dsgd,
                          linestyle='--', linewidth=2, color=topo_colors[topology])

            # Configure the subplot.
            ax.set_title(fr"$\sigma^2$ = {round(sigma ** 2)}, $\zeta^2$ = {round(zeta ** 2)}")
            ax.set_ylim([0.000001, 100])
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Consensus Distance")
            ax.grid(True, which="both", linestyle="--")

    # For the legend we want the order of columns to be: complete, torus, ring.
    # legend_order = ['centralized', 'torus', 'ring']
    legend_order = ['torus', 'ring']

    # Build handles for DAT-SGD and D-SGD in the desired order.
    dat_handles = []
    dsgd_handles = []
    dat_labels = []
    dsgd_labels = []
    for topo in legend_order:
        dat_handles.append(Line2D([0], [0], color=topo_colors[topo],
                                  linestyle='-', linewidth=3))
        dsgd_handles.append(Line2D([0], [0], color=topo_colors[topo],
                                   linestyle='--', linewidth=2))
        dat_labels.append(f"DAT-SGD ({topo_labels[topo]})")
        dsgd_labels.append(f"D-SGD ({topo_labels[topo]})")

    # Rearrange items into the order that will display row-major.
    # We want the final order to be:
    # [DAT(complete), D(complete), DAT(torus), D(torus), DAT(ring), D(ring)]
    final_handles = []
    final_labels = []
    for i in range(len(legend_order)):
        final_handles.append(dat_handles[i])
        final_handles.append(dsgd_handles[i])
        final_labels.append(dat_labels[i])
        final_labels.append(dsgd_labels[i])

    # Now, with ncol=3, Matplotlib will fill the legend in column–major order:
    # Column 1: final_handles[0] (top), final_handles[1] (bottom)
    # Column 2: final_handles[2] (top), final_handles[3] (bottom)
    # Column 3: final_handles[4] (top), final_handles[5] (bottom)
    # Which displays as:
    # First row: [ DAT(complete), DAT(torus), DAT(ring) ]
    # Second row: [ D(complete), D(torus), D(ring) ]

    # fig.legend(final_handles, final_labels, loc='upper center', ncol=3, frameon=False,
    #            bbox_to_anchor=(0.5, 0.97))
    fig.legend(final_handles, final_labels, loc='upper center', ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.97))

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()

if __name__ == '__main__':
    # plot_ablation_nodes()
    # plot_ablation_topology()
    plot_ablation_topology_comparison()

