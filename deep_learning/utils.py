
import numpy as np
import random
import torch
from torch.utils.data import Subset
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns

########################################################################################################################

def set_seed(seed):
    """
    Sets the random seed for reproducibility across various libraries.

    Args:
        seed (int): The seed value to be set.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Ensure deterministic behavior in cuDNN
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

########################################################################################################################

def get_device(gpu_id=None):
    """
    Returns the computing device based on availability and an optional GPU id.
    If CUDA is available and a gpu_id is provided, returns torch.device(f"cuda:{gpu_id}").
    Otherwise, returns available device (e.g., "cuda" if no gpu_id specified, MPS, or CPU).
    """
    if torch.cuda.is_available():
        if gpu_id is not None:
            return torch.device(f"cuda:{gpu_id}")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

########################################################################################################################

def split_dirichlet(dataset, num_splits, seed, alpha=None):
    """
    Splits a dataset into `num_splits` subsets, ensuring class distribution is preserved using stratified k-fold splitting (when alpha = None).
    Optionally, controls data heterogeneity via a Dirichlet distribution and provides an option to visualize class distribution.

    Args:
        dataset (torch.utils.data.Dataset): The input dataset to be split.
        num_splits (int): The number of subsets to generate.
        seed (int): Seed value for reproducibility of random operations.
        alpha (float, optional): Parameter controlling heterogeneity when using a Dirichlet distribution. Defaults to None.

    Returns:
        subsets (list[torch.utils.data.Subset]): List of dataset subsets.
    """

    rng = np.random.RandomState(seed=seed)

    # Convert dataset targets to a NumPy array
    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))
    total_samples = len(dataset)

    if alpha is not None:
        # Create class-wise indices for Dirichlet-based splitting
        indices_per_class = {c: np.where(targets == c)[0] for c in range(num_classes)}
        subset_indices = [[] for _ in range(num_splits)]

        # Generate Dirichlet proportions for each class
        proportions = rng.dirichlet([alpha] * num_splits, num_classes)

        # Initialize ordered proportions and calculate the threshold
        ordered_proportions = np.zeros_like(proportions)
        proportions_threshold = num_classes / num_splits

        # Assign proportions ensuring subset balance
        for c in range(num_classes):
            for i, p in enumerate(proportions[c]):
                assigned = False
                for j, op in enumerate(ordered_proportions[c]):
                    if ((ordered_proportions[:, j].sum() + p < proportions_threshold
                         or ordered_proportions[:, j].sum() == 0) and op == 0):
                        ordered_proportions[c, j] = p
                        assigned = True
                        break
                if not assigned:
                    indices = np.where(ordered_proportions[c] == 0)
                    min_idx = np.argmin(ordered_proportions[:, indices[0]].sum(axis=0))
                    ordered_proportions[c, [indices[0][min_idx]]] = p

        # Normalize proportions to ensure consistent subset sizes
        classes_amounts = ordered_proportions * total_samples // num_classes

        for c, indices in indices_per_class.items():
            random_indices = rng.permutation(indices)
            current_idx = 0
            split_sizes = classes_amounts[c].astype(int)

            for i, size in enumerate(split_sizes):
                subset_indices[i].extend(random_indices[current_idx:current_idx + size])
                current_idx += size

        subsets = [Subset(dataset, indices) for indices in subset_indices]
    else:
        # Use StratifiedKFold for class-balanced splits
        skf = StratifiedKFold(n_splits=num_splits, shuffle=True, random_state=seed)
        subsets = [Subset(dataset, indices) for _, indices in skf.split(np.zeros(len(targets)), targets)]

    return subsets

########################################################################################################################

def split_by_classes(dataset, num_workers, classes_per_worker, seed):
    """
    Splits a dataset into `num_workers` subsets. Each worker split contains samples from classes_per_split classes only.
    Nearly balanced splits (in terms of sample size).
    If classes_per_split = num_classes (e.g., 10), statistically homogeneous distribution.

    Args:
        dataset (torch.utils.data.Dataset): The input dataset to be split.
        num_workers (int): The number of subsets to generate.
        classes_per_worker (int/None): Number of classes per worker; if None - take equal to number of classes.
        seed (int): Seed value for reproducibility of random operations.

    Returns:
        subsets (list[torch.utils.data.Subset]): List of dataset subsets.
    """

    # Convert dataset targets to a NumPy array
    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))

    rng = np.random.RandomState(seed=seed)
    # get worker-classes assignments
    if classes_per_worker is None:
        classes_per_worker = num_classes
    worker_class_assignments, _ = get_balanced_class_assignments(num_workers, num_classes, classes_per_worker, rng)

    # Map each class to its sample indices.
    indices_per_class = {c: np.where(targets == c)[0] for c in range(num_classes)}

    # Shuffle the indices for each class.
    for c in range(num_classes):
        rng.shuffle(indices_per_class[c])

    # Build indices for each worker.
    worker_indices = {worker: [] for worker in worker_class_assignments.keys()}
    for c in range(num_classes):
        # Determine which workers are assigned class c.
        assigned_workers = [w for w, classes in worker_class_assignments.items() if c in classes]
        if not assigned_workers:
            continue  # Skip if no worker is assigned this class.

        class_indices = indices_per_class[c]
        # Split the indices nearly equally among the workers that have class c.
        split_indices = np.array_split(class_indices, len(assigned_workers))
        for w, idx_split in zip(assigned_workers, split_indices):
            worker_indices[w].extend(idx_split.tolist())

    # Sort indices for each worker (not necessary, for easy debugging)
    for w in worker_indices:
        worker_indices[w] = sorted(worker_indices[w])

    # Create torch Subset objects.
    subsets = [Subset(dataset, worker_indices[w]) for w in sorted(worker_indices.keys())]
    return subsets

########################################################################################################################

def get_balanced_class_assignments(num_workers, num_classes, classes_per_worker, rng):
    """
    Greedy assignment of classes to workers with randomness.

    Each worker is assigned exactly k classes.
    The algorithm balances the overall usage of each class while randomizing tie-breaks.

    Args:
        num_workers (int): Number of workers.
        num_classes (int): Total number of classes.
        classes_per_worker (int): Number of classes per worker.
        rng (np.random.RandomState instance): RNG for reproducing randomness.

    Returns:
        assignments (dict): Mapping from worker index to a list of assigned class indices.
        class_counts (list): List of counts for each class (used internally).
    """

    assignments = {worker: [] for worker in range(num_workers)}
    class_counts = [0] * num_classes
    # Target frequency per class.
    target_class_freq = (num_workers * classes_per_worker) // num_classes

    for worker in range(num_workers):
        chosen = []
        # Group classes by their current count.
        count_to_classes = {}
        for j in range(num_classes):
            count_to_classes.setdefault(class_counts[j], []).append(j)

        # Build a sorted list of classes, shuffling within each group.
        sorted_classes = []
        for count in sorted(count_to_classes.keys()):
            group = count_to_classes[count]
            rng.shuffle(group)
            sorted_classes.extend(group)

        # First, try to select classes with count below target.
        for j in sorted_classes:
            if class_counts[j] < target_class_freq:
                chosen.append(j)
                if len(chosen) == classes_per_worker:
                    break

        # If fewer than k are available, fill with remaining smallest-count classes.
        if len(chosen) < classes_per_worker:
            for j in sorted_classes:
                if j not in chosen:
                    chosen.append(j)
                    if len(chosen) == classes_per_worker:
                        break

        assignments[worker] = chosen
        for j in chosen:
            class_counts[j] += 1

    return assignments, class_counts

########################################################################################################################

def plot_class_distribution(subsets, num_classes, palette=None):
    """
    Plots the class distribution across subsets as a scatter plot.
    The size of each scatter point represents the number of samples, and the y-axis represents the class ID.

    Args:
        subsets (list[torch.utils.data.Subset]): List of dataset subsets.
        num_classes (int): Number of unique classes in the dataset.
        palette (list or None, optional): List of colors to use for plotting. If None, a color palette is generated dynamically.
    """
    class_counts = np.zeros((len(subsets), num_classes))

    for i, subset in enumerate(subsets):
        targets = np.array([subset.dataset.targets[idx] for idx in subset.indices])
        counts = np.bincount(targets, minlength=num_classes)
        class_counts[i] = counts

    fig, ax = plt.subplots(figsize=(10, 6))

    # Generate a dynamic palette if not provided
    if palette is None:
        palette = sns.color_palette('tab10', num_classes)  # Use tab10 for up to 10 distinct colors

    # Plot each class with its corresponding color
    for c in range(num_classes):
        ax.scatter(
            np.arange(len(subsets)),
            [c] * len(subsets),
            s=class_counts[:, c],  # Scale size by number of samples
            color=palette[c % len(palette)],  # Cycle through palette if needed
            alpha=0.7
        )

    ax.set_xlabel('Worker ID')
    ax.set_ylabel('Class ID')
    plt.tight_layout()
    plt.savefig(f'class_distribution_{len(subsets)}_workers.png')
    plt.show()

########################################################################################################################

if __name__ == '__main__':

    from datasets import get_dataset

    dataset = get_dataset("fashion_mnist")
    # train_subsets = split_dirichlet(dataset.trainset, 25, 42, alpha=0.1)
    train_subsets = split_by_classes(dataset.trainset, 25, 2, seed=42)
    plot_class_distribution(train_subsets, num_classes=10)
