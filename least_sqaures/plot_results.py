
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import math
import seaborn as sns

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



# def load_results(runs):
#     """
#     Load results from the given list of file paths.
#     :param runs: dictionary with key-value pairs corresponding to labels and dir at which pickle file is.
#     :return: dictionary mapping each label to the loaded results.
#     """
#     results_dict = {}
#     for label, dir in runs.items():
#         path = os.path.join(dir, "results.pkl")
#         with open(path, "rb") as f:
#             results_dict[label] = pickle.load(f)
#     return results_dict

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
        std_curve = np.std(curves, axis=0, ddof=1) / np.sqrt(curves.shape[0])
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

def plot_lr_ablation(results_dict):
    """
    Plot learning rate ablation curves for multiple configurations.

    The input results_dict is assumed to be organized as:

        results_dict[method][n_nodes][topology][sigma][zeta][eta] = numpy array of error curves
                                                                       (shape: n_trials x num_iterations)

    For each configuration (n_nodes, topology, sigma, zeta) and for each method, the function computes
    the best (lowest) error over iterations per trial for each candidate learning rate (eta),
    averages them over trials, and then plots these averages with error bars (standard error).
    """
    methods = list(results_dict.keys())
    if not methods:
        print("No results provided.")
        return

    # Use one method to extract configuration keys.
    method0 = methods[0]
    config_keys = []
    # New ordering: n_nodes, then topology, then sigma, then zeta.
    for n_nodes in sorted(results_dict[method0].keys(), key=lambda x: int(x)):
        for topology in sorted(results_dict[method0][n_nodes].keys()):
            for sigma in sorted(results_dict[method0][n_nodes][topology].keys(), key=lambda x: float(x)):
                for zeta in sorted(results_dict[method0][n_nodes][topology][sigma].keys(), key=lambda x: float(x)):
                    config_keys.append((n_nodes, topology, sigma, zeta))

    num_configs = len(config_keys)
    if num_configs == 0:
        print("No configurations found in results.")
        return

    # Create subplots (2 columns, enough rows to cover all configurations).
    ncols = 2
    nrows = math.ceil(num_configs / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows), squeeze=False)
    axs = axs.flatten()

    for idx, (n_nodes, topology, sigma, zeta) in enumerate(config_keys):
        ax = axs[idx]
        for method in methods:
            # Access candidate error curves: dictionary mapping eta to array of shape (n_trials, num_iterations)
            config_results = results_dict[method][n_nodes][topology][sigma][zeta]
            etas = sorted(config_results.keys(), key=lambda x: float(x))
            avg_best_errors = []
            conf_intervals = []
            for eta in etas:
                error_curves = config_results[eta]
                best_errors = error_curves.min(axis=1)  # best (minimum) error per trial
                mean_best = best_errors.mean()
                std_err = best_errors.std(ddof=1) / np.sqrt(len(best_errors))
                avg_best_errors.append(mean_best)
                conf_intervals.append(std_err)
            ax.errorbar(
                [float(eta) for eta in etas],
                avg_best_errors,
                yerr=conf_intervals,
                marker='o',
                capsize=5,
                label=method
            )
        ax.set_xscale('log')
        ax.set_xlabel('Learning Rate (η)')
        ax.set_ylabel('Best Average Error')
        ax.set_title(f'n_nodes={n_nodes}, topology={topology}, σ={sigma}, ζ={zeta}')
        ax.legend()

    # Remove any unused subplots.
    for j in range(idx + 1, len(axs)):
        fig.delaxes(axs[j])

    fig.tight_layout()
    plt.show()
    # plt.savefig(f"outputs/figs/lr_ablation_n_nodes={n_nodes}_topology={topology}_σ={sigma}_zeta={zeta}.png")
    plt.savefig(f"outputs/figs/lr_ablation.png")
########################################################################################################################

def plot_by_topology(results_dict):
    """
    For each topology, produce one figure (grid with rows = sigma values and columns = zeta values)
    comparing the two methods (e.g., "DSGD" and "DAT-SGD") over different numbers of nodes.

    For each configuration (n_nodes, sigma, zeta) and for each method, the best learning rate (eta)
    is chosen based on:
      - Computing the average error curve over trials for each candidate eta.
      - If the average error curve reaches TARGET_ERROR (1e-3), select the candidate that reaches it fastest.
      - If none reach TARGET_ERROR, select the candidate with the lowest final error.

    The selected error curve (with its 95% confidence interval) is plotted.
    """
    methods = list(results_dict.keys())
    if not methods:
        print("No results provided.")
        return

    # Assume that for each method the same set of n_nodes exist.
    sample_method = methods[0]
    num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))

    # Extract topologies from one sample n_nodes.
    sample_config = results_dict[sample_method][num_nodes_list[0]]
    topologies = list(sample_config.keys())

    # For sigma and zeta, pick one topology from the sample (assume all have the same sigma,zeta keys).
    sample_topo = topologies[0]
    sigma_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_topo].keys(), key=lambda x: float(x))
    # For each sigma, zeta is in:
    zeta_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_topo][sigma_values[0]].keys(),
                         key=lambda x: float(x))

    # One figure per topology.
    # Use a colormap to distinguish different num_nodes.
    cmap = plt.cm.YlOrRd.reversed()
    colors = {m: cmap(i / (1.5 * len(num_nodes_list) - 1)) for i, m in enumerate(num_nodes_list)}

    for topo in topologies:
        fig, axs = plt.subplots(len(sigma_values), len(zeta_values),
                                figsize=(5 * len(zeta_values), 4 * len(sigma_values)),
                                sharex=True, sharey=True)
        # Ensure axs is 2D.
        if len(sigma_values) == 1:
            axs = np.array([axs])
        if len(zeta_values) == 1:
            axs = np.array([[ax] for ax in axs])

        for i, sigma in enumerate(sigma_values):
            for j, zeta in enumerate(zeta_values):
                ax = axs[i, j]
                for method in methods:
                    for n_nodes in num_nodes_list:
                        # Access configuration: results[method][n_nodes][topo][sigma][zeta]
                        config = results_dict[method][n_nodes][topo].get(sigma, {}).get(zeta, None)
                        if config is None:
                            continue
                        # Select best eta for this configuration.
                        eta, reach_iter, final_err, avg_curve, std_curve = select_best_eta(config,
                                                                                           target_error=TARGET_ERROR)
                        iters = np.arange(1, len(avg_curve) + 1)
                        ls = "-" if method == "DAT-SGD" else "--"
                        # label = f"{method}, M={n_nodes}"
                        # label = f"{method}, m={n_nodes}, η={eta:.2e}"
                        ax.loglog(iters, avg_curve, ls, linewidth=2, color=colors[n_nodes])
                        lower = avg_curve - 1.96 * std_curve
                        upper = avg_curve + 1.96 * std_curve
                        ax.fill_between(iters, lower, upper, color=colors[n_nodes], alpha=0.3)

                ax.set_title(fr"$\sigma^2$={round(sigma ** 2)}, $\zeta^2$={round(zeta ** 2)}")
                if i == len(sigma_values) - 1:
                    ax.set_xlabel("Iterations")
                if j == 0:
                    ax.set_ylabel("Error")
                ax.set_ylim([1e-5, 5e1])
                ax.grid(True, which="both", linestyle="--")
        fig.suptitle(f"Results for topology: {topo}", fontsize=16)

        # Build a custom legend.
        # For each m value, create two legend entries: one for DAT-SGD (solid) and one for DSGD (dashed).
        legend_handles = []
        legend_labels = []
        for n_nodes in num_nodes_list:
            for method in methods:
                ls = "-" if method == "DAT-SGD" else "--"
                handle = Line2D([0], [0], color=colors[n_nodes], linestyle=ls, linewidth=2)
                legend_handles.append(handle)
                legend_labels.append(f"{method}, M={n_nodes}")

        # Arrange legend with ncol equal to the number of n_nodes (e.g., 3 columns).
        fig.legend(legend_handles, legend_labels,
                   loc='lower center',
                   ncol=len(num_nodes_list),
                   frameon=True,
                   # fancybox=True,
                   shadow=True,
                   bbox_to_anchor=(0.5, 0.025))  # places legend at the bottom center

        # Adjust the subplots to leave space for the legend.
        fig.tight_layout(rect=[0, 0.075, 1, 1])
        plt.show()
        plt.savefig(f"outputs/figs/topologies_effect_{topo}.png")

########################################################################################################################
def plot_by_num_nodes(results_dict):
    """
    For each fixed number of nodes (n_nodes), produce one figure (grid with rows = sigma values and columns = zeta values)
    comparing the two methods (e.g., "DSGD" and "DAT-SGD") across different topologies.

    For each configuration (sigma, zeta) and for each method and topology, the best learning rate is selected
    (using the same rule as in plot_by_topology) and the corresponding error curve (with 95% confidence interval)
    is plotted. The line style distinguishes the method (solid for DAT-SGD, dashed for DSGD), and the color distinguishes topology.

    The custom legend is arranged in two rows—each row corresponding to a method—and the columns correspond to topologies.
    """
    methods = list(results_dict.keys())
    if not methods:
        print("No results provided.")
        return

    sample_method = methods[0]
    num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))

    # For sigma and zeta, choose one topology from the sample n_nodes.
    sample_config = results_dict[sample_method][num_nodes_list[0]]
    topologies = list(sample_config.keys())
    sample_topo = topologies[0]
    
    # Get all sigma and zeta values
    all_sigma_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_topo].keys(), key=lambda x: float(x))
    all_zeta_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_topo][all_sigma_values[0]].keys(),
                         key=lambda x: float(x))
    
    # Filter out values of 0
    sigma_values = [sigma for sigma in all_sigma_values if float(sigma) != 0]
    zeta_values = [zeta for zeta in all_zeta_values if float(zeta) != 0]

    # Use a list of standard colors (not a colormap of reds/yellows)
    standard_colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink', 'gray']
    topo_colors = {}
    for i, topo in enumerate(topologies):
        # if topo == "decentralized" or topo == "centralized":
        #     continue
        topo_colors[topo] = standard_colors[i % len(standard_colors)]

    # Produce one figure per n_nodes.
    for n_nodes in num_nodes_list:
        # Skip if there are no sigma or zeta values after filtering
        if not sigma_values or not zeta_values:
            print(f"No valid sigma or zeta values for n_nodes = {n_nodes} after filtering.")
            continue
            
        fig, axs = plt.subplots(len(sigma_values), len(zeta_values),
                                figsize=(5 * len(zeta_values), 4 * len(sigma_values)),
                                sharex=True, sharey=True)
        # Ensure axs is 2D.
        if len(sigma_values) == 1:
            axs = np.array([axs])
        if len(zeta_values) == 1:
            axs = np.array([[ax] for ax in axs])

        for i, sigma in enumerate(sigma_values):
            for j, zeta in enumerate(zeta_values):
                ax = axs[i, j]
                for method in methods:
                    for topo in topologies:
                        # Skip centralized and decentralized topologies
                        # if topo == "centralized" or topo == "decentralized":
                        #     continue
                            
                        # Access configuration: results[method][n_nodes][topo][sigma][zeta]
                        config = results_dict[method][n_nodes][topo].get(sigma, {}).get(zeta, None)
                        if config is None:
                            continue
                        eta, reach_iter, final_err, avg_curve, std_curve = select_best_eta(
                            config, target_error=TARGET_ERROR)
                        iters = np.arange(1, len(avg_curve) + 1)
                        ls = "-" if method == "DAT-SGD" else "--"
                        # Plot the curve.
                        ax.loglog(iters, avg_curve, ls, linewidth=2,
                                  color=topo_colors.get(topo, "black"))
                        lower = avg_curve - 1.96 * std_curve
                        upper = avg_curve + 1.96 * std_curve
                        ax.fill_between(iters, lower, upper, color=topo_colors.get(topo, "black"), alpha=0.3)

                # Display sigma^2 and zeta^2 as integers.
                ax.set_title(fr"$\sigma^2$={round(float(sigma) ** 2)}, $\zeta^2$={round(float(zeta) ** 2)}")
                if i == len(sigma_values) - 1:
                    ax.set_xlabel("Iterations")
                if j == 0:
                    ax.set_ylabel("Error")
                ax.set_ylim([1e-7, 5e1])
                ax.grid(True, which="both", linestyle="--")

        fig.suptitle(f"M = {n_nodes}", fontsize=16)

        # Build a custom legend.
        # Legend: rows correspond to methods, columns correspond to topologies
        legend_handles = []
        legend_labels = []
        
        # Filter out centralized and decentralized topologies
        filtered_topologies = [topo for topo in topologies if topo not in ["er"]]

        # First, create handles and labels organized by method (rows) and topology (columns)
        for topo in filtered_topologies:
            for method in methods: 
                ls = "-" if method == "DAT-SGD" else "--"
                handle = Line2D([0], [0], color=topo_colors.get(topo, "black"), linestyle=ls, linewidth=2)
                legend_handles.append(handle)
                legend_labels.append(f"{method}, {topo}")

        # Arrange the legend with ncol equal to the number of filtered topologies
        # This will make each column represent a different topology
        fig.legend(legend_handles, legend_labels,
                   loc='lower center',
                   ncol=len(filtered_topologies),
                   frameon=True,
                   shadow=True,
                   bbox_to_anchor=(0.5, 0.025))  # places legend at the bottom center

        # Adjust the subplots to leave space for the legend.
        fig.tight_layout(rect=[0, 0.075, 1, 1])
        plt.show()
        plt.savefig(f"outputs/figs_new/num_nodes_effect_{n_nodes}.pdf")
        
# def plot_by_num_nodes(results_dict):
#     """
#     For each fixed number of nodes (n_nodes), produce one figure (grid with rows = sigma values and columns = zeta values)
#     comparing the two methods (e.g., "DSGD" and "DAT-SGD") across different topologies.

#     For each configuration (sigma, zeta) and for each method and topology, the best learning rate is selected
#     (using the same rule as in plot_by_topology) and the corresponding error curve (with 95% confidence interval)
#     is plotted. The line style distinguishes the method (solid for DAT-SGD, dashed for DSGD), and the color distinguishes topology.

#     The custom legend is arranged in two rows—each row corresponding to a method—and the columns correspond to topologies.
#     """
#     methods = list(results_dict.keys())
#     if not methods:
#         print("No results provided.")
#         return

#     sample_method = methods[0]
#     num_nodes_list = sorted(list(results_dict[sample_method].keys()), key=lambda x: int(x))

#     # For sigma and zeta, choose one topology from the sample n_nodes.
#     sample_config = results_dict[sample_method][num_nodes_list[0]]
#     topologies = list(sample_config.keys())
#     sample_topo = topologies[0]
#     sigma_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_topo].keys(), key=lambda x: float(x))
#     zeta_values = sorted(results_dict[sample_method][num_nodes_list[0]][sample_topo][sigma_values[0]].keys(),
#                          key=lambda x: float(x))

#     # Use a list of standard colors (not a colormap of reds/yellows)
#     standard_colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink', 'gray']
#     topo_colors = {}
#     for i, topo in enumerate(topologies):
#         if topo == "centralized":
#             continue
#         topo_colors[topo] = standard_colors[i % len(standard_colors)]

#     # Produce one figure per n_nodes.
#     for n_nodes in num_nodes_list:
#         fig, axs = plt.subplots(len(sigma_values), len(zeta_values),
#                                 figsize=(5 * len(zeta_values), 4 * len(sigma_values)),
#                                 sharex=True, sharey=True)
#         # Ensure axs is 2D.
#         if len(sigma_values) == 1:
#             axs = np.array([axs])
#         if len(zeta_values) == 1:
#             axs = np.array([[ax] for ax in axs])

#         for i, sigma in enumerate(sigma_values):
#             for j, zeta in enumerate(zeta_values):
#                 ax = axs[i, j]
#                 for method in methods:
#                     for topo in topologies:
#                         # Access configuration: results[method][n_nodes][topo][sigma][zeta]
#                         config = results_dict[method][n_nodes][topo].get(sigma, {}).get(zeta, None)
#                         if config is None:
#                             continue
#                         eta, reach_iter, final_err, avg_curve, std_curve = select_best_eta(
#                             config, target_error=TARGET_ERROR)
#                         iters = np.arange(1, len(avg_curve) + 1)
#                         ls = "-" if method == "DAT-SGD" else "--"
#                         # Plot the curve.
#                         ax.loglog(iters, avg_curve, ls, linewidth=2,
#                                   color=topo_colors.get(topo, "black"))
#                         lower = avg_curve - 1.96 * std_curve
#                         upper = avg_curve + 1.96 * std_curve
#                         ax.fill_between(iters, lower, upper, color=topo_colors.get(topo, "black"), alpha=0.3)

#                 # Display sigma^2 and zeta^2 as integers.
#                 ax.set_title(fr"$\sigma^2$={round(sigma ** 2)}, $\zeta^2$={round(zeta ** 2)}")
#                 if i == len(sigma_values) - 1:
#                     ax.set_xlabel("Iterations")
#                 if j == 0:
#                     ax.set_ylabel("Error")
#                 ax.set_ylim([1e-7, 5e1])
#                 ax.grid(True, which="both", linestyle="--")

#         fig.suptitle(f"Results for n_nodes = {n_nodes}", fontsize=16)

#         # Build a custom legend.
#         # Legend: two rows (one per method) and columns correspond to topologies.
#         legend_handles = []
#         legend_labels = []
#         for topo in topologies:
#             if topo == "centralized":
#                 continue
#             for method in methods:
#                 ls = "-" if method == "DAT-SGD" else "--"
#                 handle = Line2D([0], [0], color=topo_colors.get(topo, "black"), linestyle=ls, linewidth=2)
#                 legend_handles.append(handle)
#                 legend_labels.append(f"{method}, {topo}")

#         # Arrange the legend with ncol equal to the number of topologies (i.e. columns) and place it at the bottom.
#         fig.legend(legend_handles, legend_labels,
#                    loc='lower center',
#                    ncol=len(topologies),
#                    frameon=True,
#                    shadow=True,
#                    bbox_to_anchor=(0.5, 0.025))  # places legend at the bottom center

#         # Adjust the subplots to leave space for the legend.
#         fig.tight_layout(rect=[0, 0.075, 1, 1])
#         plt.show()
#         plt.savefig(f"outputs/figs/num_nodes_effect_{n_nodes}.png")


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

# if __name__ == '__main__':

#     runs = {
#         'DAT-SGD': os.path.join("outputs", "DAT-SGD", "20250325_212913"),
#         'DSGD': os.path.join("outputs", "DSGD", "20250325_165616"),
#         # 'DAT-SGD': os.path.join("outputs", "DAT-SGD", "20250216_081901"),   # These 2 are when features normalized
#         # 'DSGD': os.path.join("outputs", "DSGD", "20250216_134922"),         # These 2 are when features normalized
#         # 'DAT-SGD': os.path.join("outputs", "DSGD-GT", "20250215_075156"),
#         # 'DSGD': os.path.join("outputs", "DAT-SGD", "20250214_151812"),
#         # 'DAT-SGD': os.path.join("outputs", "DAT-SGD-GT", "20250215_125840"),
#     }
#     print('Loading results...')
#     results_loaded = load_results(runs)
#     print('Done!')


if __name__ == '__main__':
    runs = {
        'DAT-SGD': [
            os.path.join("outputs", "DAT-SGD", "20250226_075345"),
            os.path.join("outputs", "DAT-SGD", "20250325_212913")  # Features normalized run
        ],
        'DSGD': [
            os.path.join("outputs", "DSGD", "20250224_120346"),
            os.path.join("outputs", "DSGD", "20250325_165616")  # Features normalized run
        ]
    }
    print('Loading results...')
    results_loaded = load_results(runs)
    print('Done!')
   
    set_default_plot_params()
    print('Setting plot - Done!')

  

    # Evaluate learning rate ablation - TODO: adjust
    # plot_lr_ablation(results_loaded)
    # print('plot lr ablation is Done!')

    # Produce one figure per topology, comparing results across different num_nodes.
    # plot_by_topology(results_loaded)
    # print('plot topology ablation is Done!')

    # Produce one figure per fixed num_nodes, comparing results across different topologies.
    plot_by_num_nodes(results_loaded)
    print('plot num nodes ablation is Done!')

    