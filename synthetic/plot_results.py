
# import pickle
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
#
#
# def plot_ablation_topology_comparison():
#     # Load results for each method from pickle files.
#     # It is assumed that both dictionaries have the same structure:
#     # results[sigma][zeta][topology] = { 'best_eta': ..., 'error_curve': ..., ... }
#     with open("topology_results.pkl", "rb") as f:
#         results_dsgd = pickle.load(f)
#     with open("topology_results_anytime.pkl", "rb") as f:
#     # with open("topology_results_anytime_mom99.pkl", "rb") as f:
#         results_anytime = pickle.load(f)
#
#     # Define the configurations (the keys should match those stored in the results)
#     sigma_values = sorted(results_dsgd.keys())  # e.g., [0, 1, 10]
#     zeta_values = sorted(next(iter(results_dsgd.values())).keys())  # e.g., [0, 1, np.sqrt(10)]
#     # topologies = ['torus', 'ring', 'centralized']
#     topologies = ['torus', 'ring']
#     # For legend, rename 'centralized' to 'complete'
#     topo_labels = {'torus': 'torus', 'ring': 'ring', 'centralized': 'complete'}
#     # Fixed color coding for each topology.
#     topo_colors = {'torus': 'red', 'ring': 'blue', 'centralized': 'green'}
#
#     # Create a figure with subplots arranged as rows = sigma, columns = zeta.
#     n_rows = len(sigma_values)
#     n_cols = len(zeta_values)
#     fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), sharex=True, sharey=True)
#
#     # Ensure axs is a 2D array.
#     if n_rows == 1:
#         axs = np.array([axs])
#     if n_cols == 1:
#         axs = np.array([[ax] for ax in axs])
#
#     # Loop over sigma and zeta configurations.
#     for i, sigma in enumerate(sigma_values):
#         for j, zeta in enumerate(zeta_values):
#             ax = axs[i, j]
#
#             # For each topology, plot the error curves for both methods.
#             for topology in topologies:
#                 # Get the error curve for the anytime version (DAT-SGD)
#                 error_curve_anytime = results_anytime[sigma][zeta][topology]['error_curve']
#                 # Solid line for DAT-SGD (anytime)
#                 ax.loglog(np.arange(1, len(error_curve_anytime) + 1), error_curve_anytime,
#                           linestyle='-', linewidth=3, color=topo_colors[topology])
#
#                 # Get the error curve for standard decentralized SGD (D-SGD)
#                 error_curve_dsgd = results_dsgd[sigma][zeta][topology]['error_curve']
#                 ax.loglog(np.arange(1, len(error_curve_dsgd) + 1), error_curve_dsgd,
#                           linestyle='--', linewidth=2, color=topo_colors[topology])
#
#             # Configure the subplot.
#             ax.set_title(fr"$\sigma^2$ = {round(sigma ** 2, 2)}, $\zeta^2$ = {round(zeta ** 2, 2)}")
#             ax.set_ylim([1e-5, 20])
#             ax.set_xlabel("Iteration")
#             ax.set_ylabel("Consensus Distance")
#             ax.grid(True, which="both", linestyle="--")
#
#     # For the legend we want the order of columns to be: complete, torus, ring.
#     # legend_order = ['centralized', 'torus', 'ring']
#     legend_order = ['torus', 'ring']
#
#     # Build handles for DAT-SGD and D-SGD in the desired order.
#     dat_handles = []
#     dsgd_handles = []
#     dat_labels = []
#     dsgd_labels = []
#     for topo in legend_order:
#         dat_handles.append(Line2D([0], [0], color=topo_colors[topo],
#                                   linestyle='-', linewidth=3))
#         dsgd_handles.append(Line2D([0], [0], color=topo_colors[topo],
#                                    linestyle='--', linewidth=2))
#         dat_labels.append(f"DAT-SGD ({topo_labels[topo]})")
#         dsgd_labels.append(f"D-SGD ({topo_labels[topo]})")
#
#     # Rearrange items into the order that will display row-major.
#     # We want the final order to be:
#     # [DAT(complete), D(complete), DAT(torus), D(torus), DAT(ring), D(ring)]
#     final_handles = []
#     final_labels = []
#     for i in range(len(legend_order)):
#         final_handles.append(dat_handles[i])
#         final_handles.append(dsgd_handles[i])
#         final_labels.append(dat_labels[i])
#         final_labels.append(dsgd_labels[i])
#
#     # Now, with ncol=3, Matplotlib will fill the legend in column–major order:
#     # Column 1: final_handles[0] (top), final_handles[1] (bottom)
#     # Column 2: final_handles[2] (top), final_handles[3] (bottom)
#     # Column 3: final_handles[4] (top), final_handles[5] (bottom)
#     # Which displays as:
#     # First row: [ DAT(complete), DAT(torus), DAT(ring) ]
#     # Second row: [ D(complete), D(torus), D(ring) ]
#
#     # fig.legend(final_handles, final_labels, loc='upper center', ncol=3, frameon=False,
#     #            bbox_to_anchor=(0.5, 0.97))
#     fig.legend(final_handles, final_labels, loc='upper center', ncol=2, frameon=False,
#                bbox_to_anchor=(0.5, 0.97))
#
#     plt.tight_layout(rect=[0, 0, 1, 0.93])
#     plt.show()
#
#
#
# def plot_ablation_num_nodes():
#     # Load the results from the pickle file.
#     with open("vary_m_results.pkl", "rb") as f:
#         results = pickle.load(f)
#
#     # The dictionary structure is:
#     # results[m][sigma][zeta][method] = { best_eta, error_curve, error_curve_W, final_error, iter_to_target }
#     # Here, m takes values like 10, 25, 50, 100.
#     # sigma and zeta are as before.
#
#     # Extract unique values.
#     m_values = sorted(results.keys(), key=lambda x: int(x))  # or simply sorted if keys are int
#     sigma_values = sorted(results[m_values[0]].keys())
#     zeta_values = sorted(next(iter(results[m_values[0]].values())).keys())
#
#     # For plotting, we assume we compare two methods: "DSGD" and "DAT-SGD".
#     methods = ["DSGD", "DAT-SGD"]
#
#     # We want a 3x3 grid of subplots: rows for sigma, columns for zeta.
#     n_rows = len(sigma_values)
#     n_cols = len(zeta_values)
#     fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), sharex=True, sharey=True)
#     if n_rows == 1:
#         axs = np.array([axs])
#     if n_cols == 1:
#         axs = np.array([[ax] for ax in axs])
#
#     # We'll use different colors for different m values.
#     # You can choose a colormap or a fixed set of colors.
#     color_list = ["red", "blue", "green", "orange"]
#     color_map = {m: color_list[i % len(color_list)] for i, m in enumerate(m_values)}
#
#     # Loop over sigma and zeta configurations.
#     for i, sigma in enumerate(sigma_values):
#         for j, zeta in enumerate(zeta_values):
#             ax = axs[i, j]
#             iterations = None  # will be determined by length of error curve
#             # For each number of nodes, plot curves for both methods.
#             for m in m_values:
#                 for method in methods:
#                     entry = results[m][sigma][zeta][method]
#                     errors_X = entry["error_curve"]
#                     if iterations is None:
#                         iterations = np.arange(1, len(errors_X) + 1)
#                     # Set line style: for DAT-SGD use solid, for DSGD use dashed.
#                     linestyle = "-" if method == "DAT-SGD" else "--"
#                     ax.loglog(iterations, errors_X, linestyle=linestyle, linewidth=2,
#                               color=color_map[m],
#                               label=f"{method}, m={m}")
#             ax.set_title(fr"$\sigma^2$ = {round(sigma ** 2, 2)}, $\zeta^2$ = {round(zeta ** 2, 2)}")
#             ax.set_xlabel("Iteration")
#             ax.set_ylabel("Consensus Distance")
#             ax.grid(True, which="both", ls="--")
#
#     # Build a custom legend.
#     # For each m value, create two legend entries: one for DAT-SGD (solid) and one for DSGD (dashed).
#     legend_handles = []
#     legend_labels = []
#     for m in m_values:
#         for method in methods:
#             ls = "-" if method == "DAT-SGD" else "--"
#             handle = Line2D([0], [0], color=color_map[m], linestyle=ls, linewidth=2)
#             legend_handles.append(handle)
#             legend_labels.append(f"{method}, m={m}")
#     # Arrange legend in one row.
#     ncol_legend = len(legend_handles)
#     fig.legend(legend_handles, legend_labels, loc="upper center", ncol=ncol_legend, frameon=False,
#                bbox_to_anchor=(0.5, 0.98))
#
#     plt.tight_layout(rect=[0, 0, 1, 0.95])
#     plt.show()
#
#
# # Example usage:
# if __name__ == '__main__':
#     plot_ablation_topology_comparison()


import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os


def load_results(file_paths, labels):
    """
    Load results from the given list of file paths.
    :param file_paths: list of pickle file paths.
    :param labels: list of corresponding labels.
    :return: dictionary mapping each label to the loaded results.
    """
    results_dict = {}
    for path, label in zip(file_paths, labels):
        with open(path, "rb") as f:
            results_dict[label] = pickle.load(f)
    return results_dict


def plot_results(results_dict, topology_filter=None):
    """
    Plot the averaged error curves with 95% confidence intervals for multiple runs.

    The results_dict should have the structure:
      results[sigma][zeta][topology] = {
           "best_eta": ...,
           "best_final_error": ...,
           "best_error_curve": ...,
           "candidate_results": [ { "eta": ..., "trial_error_curves": [...], "avg_error_curve": [...] }, ... ]
      }

    We assume that the sigma and zeta values are the same across all runs.
    A 3×3 grid of subplots is created (rows: sigma, columns: zeta).
    For each subplot and for each run (label), for each topology (if topology_filter is None, use all),
    the averaged error curve is plotted along with a confidence interval computed from the trial error curves.
    The legend shows the run label along with the topology.
    """
    # Extract sigma and zeta values from one run.
    sample_key = list(results_dict.keys())[0]
    sample_results = results_dict[sample_key]
    sigma_values = sorted(sample_results.keys())
    zeta_values = sorted(next(iter(sample_results.values())).keys())

    # Determine which topologies to plot.
    sample_topologies = list(next(iter(next(iter(sample_results.values())).values())).keys())
    if topology_filter is not None:
        topologies = [topology_filter]
    else:
        topologies = sample_topologies

    n_rows = len(sigma_values)
    n_cols = len(zeta_values)
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), sharex=True, sharey=True)
    if n_rows == 1:
        axs = np.array([axs])
    if n_cols == 1:
        axs = np.array([[ax] for ax in axs])

    run_labels = list(results_dict.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(run_labels)))

    for i, sigma in enumerate(sigma_values):
        for j, zeta in enumerate(zeta_values):
            ax = axs[i, j]
            for idx, label in enumerate(run_labels):
                run_res = results_dict[label]
                for topo in topologies:
                    if topo not in run_res[sigma][zeta]:
                        continue
                    entry = run_res[sigma][zeta][topo]
                    # Use the best candidate's averaged error curve.
                    error_curve = entry["best_error_curve"]
                    iters = np.arange(1, len(error_curve) + 1)
                    ax.loglog(iters, error_curve, linestyle="-", linewidth=2,
                              color=colors[idx],
                              label=f"{label} ({topo})")
                    # Compute confidence interval from the trial error curves.
                    trial_curves = None
                    for cand in entry["candidate_results"]:
                        if np.isclose(cand["eta"], entry["best_eta"], atol=1e-6):
                            trial_curves = np.array(cand["trial_error_curves"])
                            break
                    if trial_curves is not None and trial_curves.size > 0:
                        mean_curve = np.mean(trial_curves, axis=0)
                        std_curve = np.std(trial_curves, axis=0)
                        se_curve = std_curve / np.sqrt(trial_curves.shape[0])
                        lower = mean_curve - 1.96 * se_curve
                        upper = mean_curve + 1.96 * se_curve
                        ax.fill_between(iters, lower, upper, color=colors[idx], alpha=0.3)
            ax.set_title(fr"$\sigma^2$ = {sigma ** 2:.2f}, $\zeta^2$ = {zeta ** 2:.2f}")
            ax.set_ylim([1e-5, 100])
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Consensus Error")
            ax.grid(True, which="both", linestyle="--")

    # Create a unique legend.
    handles, labels_legend = ax.get_legend_handles_labels()
    unique = dict(zip(labels_legend, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=len(unique),
               frameon=False, bbox_to_anchor=(0.5, 0.98))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


if __name__ == '__main__':
    # Specify the list of result files and associated labels.
    # For example, compare one run from DSGD and one run from DAT-SGD.
    # Adjust the file paths as necessary.
    files = [
        os.path.join("outputs", "DSGD", "run_20250207_180245.pkl"),
        os.path.join("outputs", "DAT-SGD", "run_20250207_175121.pkl")
    ]
    labels = ["DSGD_run", "DAT-SGD_run"]

    results_loaded = {}
    for file, label in zip(files, labels):
        with open(file, "rb") as f:
            results_loaded[label] = pickle.load(f)

    # Now plot the results for all topologies together.
    plot_results(results_loaded, topology_filter=None)
