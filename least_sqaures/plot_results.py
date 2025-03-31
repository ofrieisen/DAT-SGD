
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import math
import seaborn as sns
import matplotlib.colors as mcolors

########################################################################################################################

TARGET_ERROR = 1e-7  # Target error for best-eta selection

########################################################################################################################

def set_default_plot_params():
    # plt.rcParams["font.family"] = "Verdana"
    # plt.rcParams["font.sans-serif"] = "Verdana"
    plt.rcParams["savefig.format"] = 'pdf'
    plt.rcParams['axes.edgecolor'] = 'grey'
    plt.rcParams['axes.grid'] = True
    # plt.rcParams['grid.color'] = 'gray'
    # plt.rcParams['text.usetex'] = True
    # sns.set_style("darkgrid")
    sns.set_context("paper")

set_default_plot_params()

palette = sns.color_palette("deep", 10)
marker_list = ["v", "^", "s", "o", "d", "*", "<", ">", "p"]

plot_styles = {
    ("DSGD", "ring"): {"color": palette[0], "linestyle": "--", "marker": "v"},
    ("DSGD", "torus"): {"color": palette[2], "linestyle": "--", "marker": "*"},
    ("DSGD", "exp"): {"color": palette[3], "linestyle": "--", "marker": "d"},
    ("DSGD", "centralized"): {"color": palette[7], "linestyle": "--", "marker": "*"},
    ("DAT-SGD", "ring"): {"color": palette[0], "linestyle": "-", "marker": "s"},
    ("DAT-SGD", "torus"): {"color": palette[2], "linestyle": "-", "marker": "o"},
    ("DAT-SGD", "exp"): {"color": palette[3], "linestyle": "-", "marker": "P"},
    ("DAT-SGD", "centralized"): {"color": palette[7], "linestyle": "-", "marker": ">"},
    # ("d2", "ring"): {"color": palette[0], "linestyle": ":", "marker": ">"},
    # ("d2", "one_peer_base"): {"color": palette[3], "linestyle": ":", "marker": "<"},
}

########################################################################################################################

def load_results(runs):
    """
    Load results from the given list of file paths.
    :param runs: dictionary with key-value pairs corresponding to labels and list of dirs at which pickle files are.
    :return: dictionary mapping each label to the loaded results.
    """
    results_dict = {}
    for label, dirs in runs.items():
        # Ensure dirs is a list
        if not isinstance(dirs, list):
            dirs = [dirs]

        # Combine results from all directories for this label
        combined_results = {}
        for dir in dirs:
            path = os.path.join(dir, "results.pkl")
            with open(path, "rb") as f:
                current_results = pickle.load(f)

            # Merge current results with combined results
            for n_nodes, n_nodes_data in current_results.items():
                if n_nodes not in combined_results:
                    combined_results[n_nodes] = {}

                for topology, topology_data in n_nodes_data.items():
                    if topology not in combined_results[n_nodes]:
                        combined_results[n_nodes][topology] = {}

                    for sigma, sigma_data in topology_data.items():
                        if sigma not in combined_results[n_nodes][topology]:
                            combined_results[n_nodes][topology][sigma] = {}

                        for zeta, zeta_data in sigma_data.items():
                            combined_results[n_nodes][topology][sigma][zeta] = zeta_data

        results_dict[label] = combined_results

    return results_dict

########################################################################################################################

def select_best_eta(error_dict, target_error=TARGET_ERROR):
    """
    Given a dictionary mapping learning rates (eta) to error curves (shape: n_trials x num_iterations),
    select the candidate eta as follows:
      - For each candidate, compute its average error curve (averaged over trials).
      - If the average error curve reaches target_error, record the first iteration index (starting at 1)
        at which it drops to or below target_error.
      - If at least one candidate reaches target_error, choose the one that does so the fastest (smallest iteration).
      - Otherwise, choose the candidate with the lowest final error.

    Returns:
      A tuple: (eta, reach_iter, final_error, avg_curve, std_curve)
      where:
        eta        : selected learning rate (as float)
        reach_iter : iteration index at which avg_curve first <= target_error (or None)
        final_error: the final error (avg_curve[-1])
        avg_curve  : average error curve over trials (1D array)
        std_curve  : standard error curve (std/sqrt(n_trials), 1D array)
    """
    candidates = []
    # Sort etas by their numeric value.
    for eta in sorted(error_dict.keys(), key=lambda x: float(x)):
        curves = error_dict[eta]  # shape: (n_trials, num_iterations)
        avg_curve = np.mean(curves, axis=0)
        # std_curve = np.std(curves, axis=0, ddof=1) / np.sqrt(curves.shape[0])
        std_curve = np.std(curves, axis=0)
        # Determine the first iteration (if any) when avg_curve reaches target_error.
        reach_inds = np.where(avg_curve <= target_error)[0]
        reach_iter = reach_inds[0] + 1 if reach_inds.size > 0 else None
        final_error = avg_curve[-1]
        candidates.append((float(eta), reach_iter, final_error, avg_curve, std_curve))

    # Prefer candidates that reached the target error.
    reached = [cand for cand in candidates if cand[1] is not None]
    if reached:
        best_candidate = min(reached, key=lambda x: x[1])
    else:
        best_candidate = min(candidates, key=lambda x: x[2])

    return best_candidate

########################################################################################################################

def plot_lr_ablation(results_dict, graphs, labels, save=False):
    """
    Produce one figure per n_nodes (number of machines). In each figure, create a 2×2 grid of subplots
    (rows = sigma values and columns = zeta values) where, for each configuration, the final error (with error bars)
    is plotted as a function of the learning rate (η). The x–axis is log-scaled. Each curve corresponds to a
    combination of method and topology.

    Parameters:
      results_dict (dict): Nested dictionary with keys
                           results_dict[method][n_nodes][graph][sigma][zeta]
                           where for each (sigma, zeta), the value is a dict whose keys are learning rate values
                           and each corresponding value is a matrix of shape (n_trials x steps).
      graphs (list): List of topology identifiers.
      labels (list): List of labels corresponding to each topology.
      save (bool): If True, save the figures; otherwise, display them interactively.
    """
    # Mapping for method names.
    optimizer_mapping = {"gossip": "DSGD", "anytime": "DAT-SGD", "d2": r"D$^2$"}
    methods = list(results_dict.keys())
    if not methods:
        print("No results provided.")
        return

    # Extract the sorted list of n_nodes from one method.
    sample_method = methods[0]
    num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))

    # Use a sample topology (the first in the list) to extract sigma and zeta values.
    sample_graph = graphs[0]
    all_sigma_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph].keys(),
                              key=lambda x: float(x))
    all_zeta_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph][all_sigma_values[0]].keys(),
                             key=lambda x: float(x))

    # Filter out sigma and zeta values that equal 0.
    sigma_values = [sigma for sigma in all_sigma_values if float(sigma) != 0]
    zeta_values = [zeta for zeta in all_zeta_values if float(zeta) != 0]

    if not sigma_values or not zeta_values:
        print("No valid sigma or zeta values after filtering.")
        return

    # Loop over each number of nodes (one figure per n_nodes).
    for n_nodes in num_nodes_list:
        fig, axs = plt.subplots(len(sigma_values), len(zeta_values), figsize=(10, 8))
        # Ensure axs is a 2D array.
        if len(sigma_values) == 1:
            axs = np.array([axs])
        if len(zeta_values) == 1:
            axs = np.array([[ax] for ax in axs])

        for i, sigma in enumerate(sigma_values):
            for j, zeta in enumerate(zeta_values):
                ax = axs[i, j]
                curve_idx = 0
                # Loop over each combination of topology and method.
                for graph, label in zip(graphs, labels):
                    for method in methods:
                        # Retrieve configuration for (method, n_nodes, graph, sigma, zeta).
                        config = (results_dict.get(method, {})
                                  .get(n_nodes, {})
                                  .get(graph, {})
                                  .get(sigma, {})
                                  .get(zeta, None))
                        if config is None:
                            continue

                        candidate_lr = []
                        candidate_err = []
                        candidate_std = []
                        # Here, keys are the actual learning rate values.
                        for key in config.keys():
                            try:
                                lr_value = float(key)
                            except Exception as e:
                                print(f"Could not parse learning rate from key '{key}': {e}. Skipping.")
                                continue
                            # Each candidate is a matrix of shape (n_trials x steps).
                            candidate_matrix = np.array(config[key])
                            if candidate_matrix.size == 0:
                                continue
                            # Compute the final error for each trial (last column).
                            final_errors = candidate_matrix[:, -1]
                            avg_err = np.mean(final_errors)
                            std_err = np.std(final_errors)

                            candidate_lr.append(lr_value)
                            candidate_err.append(avg_err)
                            candidate_std.append(std_err)

                        if not candidate_lr:
                            continue
                        # Convert lists to NumPy arrays and sort by learning rate.
                        candidate_lr = np.array(candidate_lr)
                        candidate_err = np.array(candidate_err)
                        candidate_std = np.array(candidate_std)
                        sort_idx = np.argsort(candidate_lr)
                        candidate_lr = candidate_lr[sort_idx]
                        candidate_err = candidate_err[sort_idx]
                        candidate_std = candidate_std[sort_idx]

                        # Retrieve styling from a global plot_styles dict if available,
                        # otherwise use defaults from palette/marker_list.
                        if "plot_styles" in globals():
                            style = plot_styles.get((method, graph), {})
                        else:
                            style = {}
                        color = style.get("color",
                                          palette[curve_idx % len(palette)] if "palette" in globals() else None)
                        linestyle = style.get("linestyle", "solid")
                        marker = style.get("marker", marker_list[
                            curve_idx % len(marker_list)] if "marker_list" in globals() else "o")
                        plot_label = f"{optimizer_mapping.get(method, method)} ({label})"

                        ax.errorbar(candidate_lr, candidate_err, yerr=candidate_std, label=plot_label,
                                    color=color, marker=marker, ls=linestyle, lw=2, markersize=8, capsize=3)
                        curve_idx += 1

                # Set subplot labels and title.
                ax.set_title(fr"$\sigma^2$={round(float(sigma) ** 2)}, $\zeta^2$={round(float(zeta) ** 2)}",
                             fontsize=16)
                ax.tick_params(axis="both", labelsize=12)
                ax.set_xlabel(r"Learning Rate ($\eta$)", fontsize=14)
                ax.set_ylabel("Final Error", fontsize=14)
                ax.set_xscale("log")
                ax.set_yscale("log")

        fig.suptitle(fr"Learning Rate Ablation ($M = {n_nodes}$)", fontsize=20)
        plt.tight_layout()
        plt.subplots_adjust(top=0.88, bottom=0.1, wspace=0.3, hspace=0.3)
        plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=12)
        if save:
            save_name = f"plot_lr_ablation_{n_nodes}_nodes.png"
            plt.savefig(save_name, bbox_inches="tight")
            print(f"Figure saved to {save_name}")
        else:
            plt.show()

# def plot_lr_ablation(results_dict, graphs, labels, save=False):
#     """
#     Produce one figure per n_nodes (number of machines). In each figure, create a 2×2 grid of subplots
#     (rows = sigma values and columns = zeta values) where, for each configuration, the final error (with error bars)
#     is plotted as a function of the learning rate (η). The x–axis and y–axis are log-scaled. Each curve corresponds to a
#     combination of method and topology. Divergence is represented as large final error values.
#     """
#
#
#     optimizer_mapping = {"gossip": "DSGD", "anytime": "DAT-SGD", "d2": r"D$^2$"}
#     methods = list(results_dict.keys())
#     if not methods:
#         print("No results provided.")
#         return
#
#     sample_method = methods[0]
#     num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))
#     sample_graph = graphs[0]
#     all_sigma_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph].keys(),
#                               key=lambda x: float(x))
#     all_zeta_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph][all_sigma_values[0]].keys(),
#                              key=lambda x: float(x))
#
#     sigma_values = [sigma for sigma in all_sigma_values if float(sigma) != 0]
#     zeta_values = [zeta for zeta in all_zeta_values if float(zeta) != 0]
#
#     if not sigma_values or not zeta_values:
#         print("No valid sigma or zeta values after filtering.")
#         return
#
#     for n_nodes in num_nodes_list:
#         fig, axs = plt.subplots(len(sigma_values), len(zeta_values), figsize=(10, 8))
#         if len(sigma_values) == 1:
#             axs = np.array([axs])
#         if len(zeta_values) == 1:
#             axs = np.array([[ax] for ax in axs])
#
#         for i, sigma in enumerate(sigma_values):
#             for j, zeta in enumerate(zeta_values):
#                 ax = axs[i, j]
#                 curve_idx = 0
#
#                 for graph, label in zip(graphs, labels):
#                     for method in methods:
#                         config = (results_dict.get(method, {})
#                                   .get(n_nodes, {})
#                                   .get(graph, {})
#                                   .get(sigma, {})
#                                   .get(zeta, None))
#                         if config is None:
#                             continue
#
#                         valid_lr = []
#                         valid_err = []
#                         valid_std = []
#                         diverged_lr = []
#
#                         max_valid_err = 0
#                         for key in config.keys():
#                             try:
#                                 lr_value = float(key)
#                             except Exception as e:
#                                 print(f"Could not parse learning rate from key '{key}': {e}. Skipping.")
#                                 continue
#
#                             candidate_matrix = np.array(config[key])
#                             if candidate_matrix.ndim != 2 or candidate_matrix.shape[1] < 1:
#                                 continue
#
#                             final_errors = candidate_matrix[:, -1]
#                             if np.any(np.isnan(final_errors)) or np.all(np.isinf(final_errors)):
#                                 diverged_lr.append(lr_value)
#                                 continue
#
#                             avg_err = np.nanmean(final_errors)
#                             std_err = np.nanstd(final_errors)
#
#                             if np.isnan(avg_err) or avg_err <= 0:
#                                 diverged_lr.append(lr_value)
#                                 continue
#
#                             valid_lr.append(lr_value)
#                             valid_err.append(avg_err)
#                             valid_std.append(std_err)
#                             max_valid_err = max(max_valid_err, avg_err)
#
#                         # Add diverged points with large error values to extend the curve upward
#                         for lr_value in diverged_lr:
#                             if max_valid_err > 0:
#                                 valid_lr.append(lr_value)
#                                 valid_err.append(10 * max_valid_err)
#                                 valid_std.append(0)
#
#                         if not valid_lr:
#                             continue
#
#                         valid_lr = np.array(valid_lr)
#                         valid_err = np.array(valid_err)
#                         valid_std = np.array(valid_std)
#                         sort_idx = np.argsort(valid_lr)
#                         valid_lr = valid_lr[sort_idx]
#                         valid_err = valid_err[sort_idx]
#                         valid_std = valid_std[sort_idx]
#
#                         if "plot_styles" in globals():
#                             style = plot_styles.get((method, graph), {})
#                         else:
#                             style = {}
#
#                         color = style.get("color",
#                                           palette[curve_idx % len(palette)] if "palette" in globals() else None)
#                         linestyle = style.get("linestyle", "solid")
#                         marker = style.get("marker", marker_list[
#                             curve_idx % len(marker_list)] if "marker_list" in globals() else "o")
#                         plot_label = f"{optimizer_mapping.get(method, method)} ({label})"
#
#                         ax.errorbar(valid_lr, valid_err, yerr=valid_std, label=plot_label,
#                                     color=color, marker=marker, ls=linestyle, lw=2, markersize=8, capsize=3)
#                         curve_idx += 1
#
#                 ax.set_title(fr"$\sigma^2$={round(float(sigma) ** 2)}, $\zeta^2$={round(float(zeta) ** 2)}",
#                              fontsize=16)
#                 ax.tick_params(axis="both", labelsize=12)
#                 ax.set_xlabel(r"Learning Rate ($\eta$)", fontsize=14)
#                 ax.set_ylabel("Final Error", fontsize=14)
#                 ax.set_xscale("log")
#                 ax.set_yscale("log")
#
#         fig.suptitle(fr"Learning Rate Ablation ($M = {n_nodes}$)", fontsize=20)
#         plt.tight_layout()
#         plt.subplots_adjust(top=0.88, bottom=0.1, wspace=0.3, hspace=0.3)
#         plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=12)
#         if save:
#             save_name = f"plot_lr_ablation_{n_nodes}_nodes.png"
#             plt.savefig(save_name, bbox_inches="tight")
#             print(f"Figure saved to {save_name}")
#         else:
#             plt.show()

########################################################################################################################

def adjust_color_brightness(color, factor):
    """
    Adjust the brightness of a color.
    A factor > 1 makes the color brighter, while a factor < 1 makes it darker.
    """
    rgb = mcolors.to_rgb(color)
    # Multiply each channel by factor and clip to 1
    new_rgb = [min(1, c * factor) for c in rgb]
    return new_rgb


def plot_by_topology(results_dict, graphs, labels, n_nodes=None, save=False):
    """
    For each topology (graph) in 'graphs', produce one figure (2×2 grid with rows = sigma values
    and columns = zeta values) comparing error curves (as a function of iterations) for different methods
    and for different numbers of nodes.

    For each configuration (sigma, zeta), for each method and n_nodes, the best learning rate is selected
    (via select_best_eta) and the corresponding error curve (with standard deviation) is plotted.

    In this version, the base color is defined per method and then its brightness is adjusted based on
    the number of nodes (brighter for fewer nodes, darker for more nodes).

    Parameters:
      results_dict (dict): Nested dictionary containing the experimental results.
      graphs (list): List of topology identifiers.
      labels (list): List of labels corresponding to each topology.
      n_nodes (list, optional): List of n_nodes values to plot. If None, uses all available n_nodes.
      save (bool): If True, save the figures; otherwise, display them interactively.
    """
    # Mapping for method names.
    optimizer_mapping = {"DSGD": "D-SGD", "DAT-SGD": "DAT-SGD"}
    methods = list(results_dict.keys())
    if not methods:
        print("No results provided.")
        return

    # Use one method to extract sigma and zeta values.
    sample_method = methods[0]
    # If a list of n_nodes is provided, use it; otherwise, extract from the results.
    if n_nodes is None:
        num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))
    else:
        num_nodes_list = sorted(n_nodes, key=lambda x: int(x))

    # We'll assume that sigma and zeta values are the same across graphs.
    sample_graph = graphs[0]
    all_sigma_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph].keys(),
                              key=lambda x: float(x))
    all_zeta_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph][all_sigma_values[0]].keys(),
                             key=lambda x: float(x))

    # Filter out zeros.
    sigma_values = [sigma for sigma in all_sigma_values if float(sigma) != 0]
    zeta_values = [zeta for zeta in all_zeta_values if float(zeta) != 0]

    # Produce one figure per graph (topology).
    for graph, label in zip(graphs, labels):
        fig, axs = plt.subplots(len(sigma_values), len(zeta_values), figsize=(8, 7))
        # Ensure axs is 2D.
        if len(sigma_values) == 1:
            axs = np.array([axs])
        if len(zeta_values) == 1:
            axs = np.array([[ax] for ax in axs])

        for i, sigma in enumerate(sigma_values):
            for j, zeta in enumerate(zeta_values):
                ax = axs[i, j]
                curve_idx = 0  # Fallback counter.

                # Loop over each method and number of nodes.
                for n in num_nodes_list:
                    for method_idx, method in enumerate(methods):
                        base_path = results_dict[method].get(n, {}).get(graph, {})
                        config = base_path.get(sigma, {}).get(zeta, None)
                        if config is None:
                            continue
                        # select_best_eta should return: (eta, reach_iter, final_err, avg_curve, std_curve)
                        eta, reach_iter, final_err, avg_curve, std_curve = select_best_eta(config, target_error=TARGET_ERROR)

                        # Prepare iteration numbers.
                        iters = np.arange(1, len(avg_curve) + 1)
                        # Subsample for plotting (e.g., every 100 iterations).
                        iters_sampled = iters[::100]
                        avg_sampled = avg_curve[::100]
                        std_sampled = std_curve[::100]

                        # For evenly spaced markers in log–log space.
                        log_iters = np.log10(iters_sampled)
                        num_markers = 10
                        target_positions = np.linspace(log_iters.min(), log_iters.max(), num_markers)
                        marker_indices = [np.abs(log_iters - t).argmin() for t in target_positions]

                        # Retrieve base color from global styles or a default palette.
                        if "plot_styles" in globals():
                            style = plot_styles.get((method, graph), {})
                        else:
                            style = {}
                        base_color = style.get("color",
                                               palette[method_idx % len(palette)] if "palette" in globals() else None)

                        # Adjust brightness based on the number of nodes.
                        node_idx = num_nodes_list.index(n)
                        if len(num_nodes_list) > 1:
                            factor = 1.2 - 0.4 * (node_idx / (len(num_nodes_list) - 1))
                        else:
                            factor = 1.0
                        adjusted_color = adjust_color_brightness(base_color, factor) if base_color is not None else None

                        linestyle = style.get("linestyle", "solid")
                        marker = style.get("marker", marker_list[curve_idx % len(marker_list)] if "marker_list" in globals() else "o")
                        plot_label = f"{optimizer_mapping.get(method, method)}, M={n}"

                        ax.loglog(iters_sampled, avg_sampled, ls=linestyle, lw=2, marker=marker,
                                  markersize=6, markevery=marker_indices, color=adjusted_color, label=plot_label)
                        lower = avg_sampled - std_sampled
                        upper = avg_sampled + std_sampled
                        ax.fill_between(iters_sampled, lower, upper, color=adjusted_color, alpha=0.2)
                        curve_idx += 1

                # Set subplot title using sigma^2 and zeta^2.
                ax.set_title(fr"$\sigma^2$={round(float(sigma)**2)}, $\zeta^2$={round(float(zeta)**2)}", fontsize=18)
                ax.tick_params(axis="both", labelsize=14)
                ax.set_xticks([1, 1e1, 1e2, 1e3, 1e4, 1e5])
                ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1])
                ax.set_xlabel("Iterations", fontsize=16)
                ax.set_ylabel("Error", fontsize=16)

        fig.suptitle(f"{label}", fontsize=20)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.22, hspace=0.6)
        plt.legend(loc='lower center', bbox_to_anchor=(-0.26, -0.8), shadow=True, ncol=3, fontsize=14,
                   columnspacing=1.5)
        if save:
            save_name = f"plot_by_topology_{graph}"
            plt.savefig(save_name, bbox_inches="tight")
            print(f"Figure saved to {save_name}")
        else:
            plt.show()

########################################################################################################################

def plot_by_num_nodes(results_dict, graphs, labels, save=False):
    """
    For each fixed number of nodes (n_nodes), produce one figure (grid with rows = sigma values and columns = zeta values)
    comparing the methods which are the keys() of results_dict (e.g., "DSGD" and "DAT-SGD") across different topologies.

    For each configuration (sigma, zeta) and for each method and topology, the best learning rate is selected
    (using 'select_best_eta' method) and the corresponding error curve (with std) is plotted.
    """

    # Mapping for optimizer names.
    optimizer_mapping = {"DSGD": "D-SGD", "DAT-SGD": "DAT-SGD"}

    methods = list(results_dict.keys())
    if not methods:
        print("No results provided.")
        return

    sample_method = methods[0]
    num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))

    # For sigma and zeta, choose one topology from the sample n_nodes.
    sample_graph = graphs[0]
    
    # Get all sigma and zeta values
    all_sigma_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph].keys(), key=lambda x: float(x))
    all_zeta_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph][all_sigma_values[0]].keys(),
                         key=lambda x: float(x))
    
    # Filter out values of 0
    sigma_values = [sigma for sigma in all_sigma_values if float(sigma) != 0]
    zeta_values = [zeta for zeta in all_zeta_values if float(zeta) != 0]

    # Produce one figure per n_nodes.
    for n_nodes in num_nodes_list:
        # Skip if there are no sigma or zeta values after filtering
        if not sigma_values or not zeta_values:
            print(f"No valid sigma or zeta values for n_nodes = {n_nodes} after filtering.")
            continue
            
        fig, axs = plt.subplots(len(sigma_values), len(zeta_values), figsize=(8, 7))
        # Ensure axs is 2D.
        if len(sigma_values) == 1:
            axs = np.array([axs])
        if len(zeta_values) == 1:
            axs = np.array([[ax] for ax in axs])

        for i, sigma in enumerate(sigma_values):
            for j, zeta in enumerate(zeta_values):
                ax = axs[i, j]

                curve_idx = 0  # Fallback counter

                for graph, label in zip(graphs, labels):
                    for method in methods:
                        # Access configuration: results[method][n_nodes][topo][sigma][zeta]
                        config = results_dict[method][n_nodes][graph].get(sigma, {}).get(zeta, None)
                        if config is None:
                            continue
                        eta, reach_iter, final_err, avg_curve, std_curve = select_best_eta(
                            config, target_error=TARGET_ERROR)

                        # Sub-sample
                        iters = np.arange(1, len(avg_curve) + 1)

                        style = plot_styles.get((method, graph), {})
                        color = style.get("color", palette[curve_idx % len(palette)])
                        linestyle = style.get("linestyle", "solid")
                        marker = style.get("marker", marker_list[curve_idx % len(marker_list)])
                        plot_label = f"{optimizer_mapping.get(method, method)} ({label})"

                        # This part is for nicely (linearly) spaced markers in log-scale
                        # Compute the log10 of x-values
                        logx = np.log10(iters[::100])
                        # Define target positions in log space (e.g., every 0.5 units)
                        target_positions = np.arange(logx.min(), logx.max(), 0.5)

                        # Find the indices of x-values closest to each target
                        marker_indices = [np.abs(logx - t).argmin() for t in target_positions]

                        # Plot the curve.
                        ax.loglog(iters[::100], avg_curve[::100], linestyle, linewidth=2, label=plot_label,
                                  color=color, marker=marker, markersize=6, markevery=marker_indices)
                        # lower = avg_curve - 1.96 * std_curve
                        # upper = avg_curve + 1.96 * std_curve
                        lower = avg_curve[::100] - std_curve[::100]
                        upper = avg_curve[::100] + std_curve[::100]
                        ax.fill_between(iters[::100], lower, upper, color=color, alpha=0.2)
                        curve_idx += 1

                # Display sigma^2 and zeta^2 as integers.
                ax.set_title(fr"$\sigma^2$={round(float(sigma) ** 2)}, $\zeta^2$={round(float(zeta) ** 2)}", fontsize=18)
                ax.tick_params(axis="both", labelsize=14)
                ax.set_xticks([1, 1e1, 1e2, 1e3, 1e4, 1e5])

                if i == 0:
                    ax.set_ylim([1e-6, 7e1])
                    ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1])
                else:
                    ax.set_ylim([1e-7, 7e1])
                    ax.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1])
                if i == len(sigma_values) - 1:
                    ax.set_xlabel("Iterations", fontsize=16)
                if j == 0:
                    ax.set_ylabel("Error", fontsize=16)

        fig.suptitle(f"M = {n_nodes}", fontsize=20)

        plt.tight_layout()
        plt.subplots_adjust(bottom=0.2, hspace=0.3, wspace=0.2)
        plt.legend(loc='lower center', bbox_to_anchor=(-0.2, -0.68), shadow=True, ncol=3, fontsize=14,
                   columnspacing=1.5)

        # Adjust the subplots to leave space for the legend.
        # fig.tight_layout(rect=[0, 0.075, 1, 1])
        if save:
            save_path = f"outputs/main_results_{n_nodes}_nodes"
            plt.savefig(save_path)
            print(f"Figure saved to {save_path}")
        else:
            plt.show()

########################################################################################################################

def plot_n_nodes_ablation(results_dict, graphs, labels, save=False):
    """
    Produce a single 2×2 figure (grid with rows = sigma values and columns = zeta values)
    in which, for each (sigma, zeta) configuration, we plot the final error (with error bars)
    as a function of the number of nodes. Here, the x–axis positions are equally spaced,
    with tick labels corresponding to the actual number of nodes, and the y–axis is log-scaled.
    Each curve corresponds to a combination of method and topology.
    """
    # Mapping for method names.
    optimizer_mapping = {"DSGD": "D-SGD", "DAT-SGD": "DAT-SGD"}
    methods = list(results_dict.keys())
    if not methods:
        print("No results provided.")
        return

    # Use one method to extract the list of n_nodes.
    sample_method = methods[0]
    num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))
    # Create a mapping from each n_nodes to its equally spaced position (0, 1, 2, …)
    node_positions = {n: pos for pos, n in enumerate(num_nodes_list)}

    # Use a sample topology (first in list) to get sigma and zeta values.
    sample_graph = graphs[0]
    all_sigma_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph].keys(),
                              key=lambda x: float(x))
    all_zeta_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_graph][all_sigma_values[0]].keys(),
                             key=lambda x: float(x))

    # Filter out zero values.
    sigma_values = [sigma for sigma in all_sigma_values if float(sigma) != 0]
    zeta_values = [zeta for zeta in all_zeta_values if float(zeta) != 0]

    if not sigma_values or not zeta_values:
        print("No valid sigma or zeta values after filtering.")
        return

    # Create a 2x2 grid of subplots.
    fig, axs = plt.subplots(len(sigma_values), len(zeta_values), figsize=(8, 7))
    # Ensure axs is 2D.
    if len(sigma_values) == 1:
        axs = np.array([axs])
    if len(zeta_values) == 1:
        axs = np.array([[ax] for ax in axs])

    for i, sigma in enumerate(sigma_values):
        for j, zeta in enumerate(zeta_values):
            ax = axs[i, j]
            curve_idx = 0
            # For each combination of method and topology, plot final error vs. number of nodes.
            for graph, label in zip(graphs, labels):
                for method in methods:
                    x_vals = []  # Equally spaced positions (integers)
                    y_vals = []  # Final error
                    y_errs = []  # Standard deviation for final error

                    for n_nodes in num_nodes_list:
                        config = results_dict[method].get(n_nodes, {}).get(graph, {}).get(sigma, {}).get(zeta, None)
                        if config is None:
                            continue
                        eta, reach_iter, final_err, avg_curve, std_curve = select_best_eta(config,
                                                                                           target_error=TARGET_ERROR)
                        x_vals.append(node_positions[n_nodes])
                        y_vals.append(final_err)
                        y_errs.append(std_curve[-1])
                        print(
                            f"Method {method}, Graph {graph}, n_nodes={n_nodes}, sigma={sigma}, zeta={zeta}: final error={final_err:.2e} ± {std_curve[-1]:.2e}")

                    if x_vals:
                        style = plot_styles.get((method, graph), {}) if "plot_styles" in globals() else {}
                        color = style.get("color", None)
                        linestyle = style.get("linestyle", "solid")
                        marker = style.get("marker", marker_list[
                            curve_idx % len(marker_list)] if "marker_list" in globals() else "o")
                        plot_label = f"{optimizer_mapping.get(method, method)} ({label})"

                        ax.plot(x_vals, y_vals, label=plot_label, color=color,
                                marker=marker, ls=linestyle, lw=2.5, markersize=8)
                        curve_idx += 1

            # Set title for each subplot using sigma^2 and zeta^2.
            ax.set_title(fr"$\sigma^2$={round(float(sigma) ** 2)}, $\zeta^2$={round(float(zeta) ** 2)}", fontsize=18)
            ax.tick_params(axis="both", labelsize=14)
            # Set x-axis tick positions and labels (using equal spacing).
            ax.set_xticks(list(node_positions.values()))
            ax.set_xticklabels(list(node_positions.keys()))
            ax.set_xlabel(r"Number of Machines ($M$)", fontsize=16)
            ax.set_ylabel("Error", fontsize=16)
            # Set y-axis to log scale.
            ax.set_yscale("log")
            if j == 0:
                ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
            elif j == 1:
                ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])

    # fig.suptitle("Final Error vs. Number of Nodes", fontsize=20)
    plt.tight_layout()
    # plt.subplots_adjust(top=0.9, bottom=0.1, wspace=0.3, hspace=0.3)
    plt.subplots_adjust(bottom=0.22, hspace=0.6)
    plt.legend(loc='lower center', bbox_to_anchor=(-0.26, -0.8), shadow=True, ncol=3, fontsize=14,  columnspacing=1.5)
    # plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=12)

    if save:
        save_name = "plot_n_nodes_ablation"
        plt.savefig(save_name, bbox_inches="tight")
        print(f"Figure saved to {save_name}")
    else:
        plt.show()

########################################################################################################################

if __name__ == '__main__':
    runs = {
        'DAT-SGD': [
            os.path.join("outputs", "DAT-SGD", "20250226_075345"),
            os.path.join("outputs", "DAT-SGD", "20250325_212913"),
            os.path.join("outputs", "DAT-SGD", "20250327_120056"),
            os.path.join("outputs", "DAT-SGD", "20250327_172409")

        ],
        'DSGD': [
            os.path.join("outputs", "DSGD", "20250224_120346"),
            os.path.join("outputs", "DSGD", "20250325_165616"),
            os.path.join("outputs", "DSGD", "20250327_113235"),
            os.path.join("outputs", "DSGD", "20250327_132927")
        ]
    }

    print('Loading results...')
    results_loaded = load_results(runs)
    print('Done!')

    exp = 'by_n_nodes'
    # exp = 'by_topology'
    # exp = 'n_nodes_ablation'
    # exp = 'lr_ablation'

    if exp == 'by_n_nodes':

        graphs = ["ring", "torus", "exp"]
        labels = ["Ring", "Torus", "Exp."]

        save = True
        # Produce one figure per fixed num_nodes, comparing results across different topologies.
        plot_by_num_nodes(results_loaded, graphs, labels, save=save)
        print('plot num nodes ablation is Done!')

    elif exp == 'by_topology':

        graphs = ["ring", "torus", "exp"]
        labels = ["Ring", "Torus", "Exponential Graph"]

        save = True
        # Produce one figure per fixed num_nodes, comparing results across different topologies.
        plot_by_topology(results_loaded, graphs, labels, n_nodes=[9, 25, 100], save=save)
        print('plot topology ablation is Done!')

    elif exp == 'n_nodes_ablation':

        graphs = ["ring", "torus", "exp"]
        labels = ["Ring", "Torus", "Exp."]

        save = True
        # Produce one figure per fixed num_nodes, comparing results across different topologies.
        plot_n_nodes_ablation(results_loaded, graphs, labels, save=save)
        print('plot topology ablation is Done!')

    elif exp == 'lr_ablation':

        graphs = ["ring", "torus", "exp"]
        labels = ["Ring", "Torus", "Exp."]

        save = False
        # Produce one figure per fixed num_nodes, comparing results across different topologies.
        plot_lr_ablation(results_loaded, graphs, labels, save=save)
        print('plot topology ablation is Done!')