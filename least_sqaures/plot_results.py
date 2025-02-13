
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os


def load_results(runs):
    """
    Load results from the given list of file paths.
    :param runs: dictionary with key-value pairs corresponding to labels and pickle file paths.
    :return: dictionary mapping each label to the loaded results.
    """
    results_dict = {}
    for label, path in runs.items():
        with open(path, "rb") as f:
            results_dict[label] = pickle.load(f)
    return results_dict


def plot_by_topology(results_dict):
    """
    For each topology, produce one figure (a 3×3 grid with rows = sigma values and columns = zeta values)
    comparing the two methods (DSGD and DAT-SGD) over different values of num_nodes.

    In each subplot, curves are plotted for each candidate result for different num_nodes.
    The color encodes the number of nodes (using a colormap) and the line style distinguishes the method:
      - Solid line for DAT-SGD.
      - Dashed line for DSGD.

    One figure is produced per topology.
    """
    # Assume results_dict is structured as:
    # results[method][num_nodes][sigma][zeta][topology] = { ... }
    methods = list(results_dict.keys())  # e.g., ["DSGD", "DAT-SGD"]
    # For each method, assume the same set of num_nodes.
    sample_method = methods[0]
    num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))

    # Extract sigma and zeta values from one sample configuration.
    sample_config = results_dict[sample_method][num_nodes_list[0]]
    sigma_values = sorted(sample_config.keys())
    zeta_values = sorted(next(iter(sample_config.values())).keys())

    # Get the list of topologies that exist (we'll loop over all).
    sample_topos = set()
    for sigma in sigma_values:
        for zeta in zeta_values:
            sample_topos.update(sample_config[sigma][zeta].keys())
    topologies = sorted(list(sample_topos))

    # For the "by topology" figures, we want one figure per topology.
    # Use a colormap to distinguish different num_nodes.
    cmap = plt.cm.Reds.reversed()
    colors = {m: cmap(i / (1.5 * len(num_nodes_list) - 1)) for i, m in enumerate(num_nodes_list)}

    for topo in topologies:
        fig, axs = plt.subplots(len(sigma_values), len(zeta_values),
                                figsize=(5 * len(zeta_values), 4 * len(sigma_values)),
                                sharex=True, sharey=True)
        if len(sigma_values) == 1:
            axs = np.array([axs])
        if len(zeta_values) == 1:
            axs = np.array([[ax] for ax in axs])

        for i, sigma in enumerate(sigma_values):
            for j, zeta in enumerate(zeta_values):
                ax = axs[i, j]
                for method in methods:
                    for m in num_nodes_list:
                        entry = results_dict[method][m][sigma][zeta].get(topo, None)
                        if entry is None:
                            continue
                        curve = entry["avg_error_curve"]
                        iters = np.arange(1, len(curve) + 1)
                        ls = "-" if method == "DAT-SGD" else "--"
                        # Label indicates method and number of nodes.
                        label = f"{method}, m={m}"
                        ax.loglog(iters, curve, ls, linewidth=2,
                                  color=colors[m], label=label)

                        lower = curve - 1.96 * entry["std_error_curve"] / np.sqrt(5)
                        upper = curve + 1.96 * entry["std_error_curve"] / np.sqrt(5)
                        ax.fill_between(iters, lower, upper, color=colors[m], alpha=0.3)

                ax.set_title(fr"$\sigma^2$={sigma ** 2:.2f}, $\zeta^2$={zeta ** 2:.2f}")
                ax.set_xlabel("Iteration")
                ax.set_ylabel("Consensus Error")
                ax.set_ylim([1e-5, 1e2])
                ax.grid(True, which="both", linestyle="--")
        fig.suptitle(f"Results for topology: {topo}", fontsize=16)
        # Build legend: because we have duplicate labels from different subplots, we build unique entries.
        handles, labels_list = axs[0, 0].get_legend_handles_labels()
        unique = {}
        for h, l in zip(handles, labels_list):
            if l not in unique:
                unique[l] = h
        fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=len(unique),
                   frameon=False, bbox_to_anchor=(0.5, 0.97))
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.show()

def plot_by_num_nodes(results_dict):
    """
    For each fixed number of nodes, produce one figure (a 3×3 grid with rows = sigma and columns = zeta)
    comparing the two methods (DSGD and DAT-SGD) across different topologies.

    In each subplot, curves are plotted for each topology. The color now encodes the number of nodes.
    (Since we're plotting by num_nodes, we fix a single num_nodes per figure.) The line style distinguishes
    the method: solid for DAT-SGD and dashed for DSGD.
    """
    methods = list(results_dict.keys())
    sample_method = methods[0]
    num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))
    # We'll produce one figure per num_nodes.
    sample_config = results_dict[sample_method][num_nodes_list[0]]
    sigma_values = sorted(sample_config.keys())
    zeta_values = sorted(next(iter(sample_config.values())).keys())

    # Determine topologies available.
    sample_topos = set()
    for sigma in sigma_values:
        for zeta in zeta_values:
            sample_topos.update(sample_config[sigma][zeta].keys())
    topologies = sorted(list(sample_topos))

    # Use a fixed colormap for topologies (e.g., red for torus, blue for ring, green for centralized).
    topo_colors = {'torus': 'red', 'ring': 'blue', 'centralized': 'green'}

    for m in num_nodes_list:
        fig, axs = plt.subplots(len(sigma_values), len(zeta_values),
                                figsize=(5 * len(zeta_values), 4 * len(sigma_values)),
                                sharex=True, sharey=True)
        if len(sigma_values) == 1:
            axs = np.array([axs])
        if len(zeta_values) == 1:
            axs = np.array([[ax] for ax in axs])

        for i, sigma in enumerate(sigma_values):
            for j, zeta in enumerate(zeta_values):
                ax = axs[i, j]
                for method in methods:
                    for topo in topologies:
                        entry = results_dict[method][m][sigma][zeta].get(topo, None)
                        if entry is None:
                            continue
                        curve = entry["avg_error_curve"]
                        iters = np.arange(1, len(curve) + 1)
                        ls = "-" if method == "DAT-SGD" else "--"
                        # Label indicates method and topology.
                        label = f"{method}, {topo}"
                        ax.loglog(iters, curve, ls, linewidth=2,
                                  color=topo_colors.get(topo, "black"), label=label)

                        lower = curve - 1.96 * entry["std_error_curve"] / np.sqrt(5)
                        upper = curve + 1.96 * entry["std_error_curve"] / np.sqrt(5)
                        ax.fill_between(iters, lower, upper, color=topo_colors.get(topo, "black"), alpha=0.3)

                ax.set_title(fr"$\sigma^2$={sigma ** 2:.2f}, $\zeta^2$={zeta ** 2:.2f}")
                ax.set_xlabel("Iteration")
                ax.set_ylabel("Consensus Error")
                ax.set_ylim([1e-5, 1e2])
                ax.grid(True, which="both", linestyle="--")
        fig.suptitle(f"Results for num_nodes = {m}", fontsize=16)
        handles, labels_list = axs[0, 0].get_legend_handles_labels()
        unique = {}
        for h, l in zip(handles, labels_list):
            if l not in unique:
                unique[l] = h
        fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=len(unique),
                   frameon=False, bbox_to_anchor=(0.5, 0.97))
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.show()


def plot_over_lr_grid(results_dict):

    pass


if __name__ == '__main__':

    runs = {
        'DSGD': os.path.join("outputs", "DSGD", "run_20250208_135443.pkl"),
        'DAT-SGD': os.path.join("outputs", "DAT-SGD", "run_20250208_200842.pkl"),
        # 'DAT-SGD': os.path.join("outputs", "DAT-SGD", "run_20250212_143754.pkl"),
    }

    print('Loading results...')
    results_loaded = load_results(runs)
    print('Done!')

    # Produce one figure per topology, comparing results across different num_nodes.
    plot_by_topology(results_loaded)
    # Produce one figure per fixed num_nodes, comparing results across different topologies.
    plot_by_num_nodes(results_loaded)