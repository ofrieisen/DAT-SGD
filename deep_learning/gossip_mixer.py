
import torch
import math
import networkx as nx

########################################################################################################################

class GossipMixer:
    def __init__(self, topology, num_workers, device):
        self.topology = topology
        self.num_workers = num_workers
        self.device = device

        self.mixing_matrix = get_mixing_matrix(topology, num_workers)

    def gossip_update(self, workers):

        workers_state = [w.get_comm_state() for w in workers]
        n = len(workers_state)
        # Assume all state dicts have the same keys.
        keys = list(workers_state[0].keys())
        mixed = {}  # To hold a list of new flattened tensors per key.

        for key in keys:
            # Stack each worker's flattened tensor for this key. X.shape = (num_workers, num_params)
            X = torch.stack([state[key] for state in workers_state], dim=0).to(self.device)
            # Multiply: new_X has shape (num_workers, num_params)
            new_X = torch.matmul(X.t(), self.mixing_matrix).t()
            # Detach and clone each worker's new state for this key.
            mixed[key] = [new_X[i].detach().clone() for i in range(n)]

        # Reassemble updated states as a list of dictionaries.
        for i, worker in enumerate(workers):
            new_worker_state = {key: mixed[key][i] for key in keys}
            worker.set_comm_state(new_worker_state)

        # Possibly, update mixing matrix
        # self.update_mixing_matrix()


    def update_mixing_matrix(self):
        pass    # Can implement dynamic gossip matrix (e.g., exp graph)

########################################################################################################################

def get_mixing_matrix(topology, num_workers):
    if topology == 'ring':
        # For ring, each node averages with itself and its two neighbors.
        # Choose weight = 1/3 if there are at least 3 nodes, otherwise 1/2.
        value = 1.0 / 3 if num_workers >= 3 else 1.0 / 2
        P = torch.zeros((num_workers, num_workers), dtype=torch.float32)
        # Set the diagonal.
        P.fill_diagonal_(value)
        # Set the immediate neighbors.
        for i in range(num_workers - 1):
            P[i, i + 1] = value
            P[i + 1, i] = value
        # Wrap-around for ring connectivity.
        P[0, num_workers - 1] = value
        P[num_workers - 1, 0] = value
        return P

    elif topology == 'torus':
        # Determine grid dimensions.
        # If num_workers is a perfect square, use a square grid.
        sqrt_val = math.sqrt(num_workers)
        if sqrt_val.is_integer():
            r = c = int(sqrt_val)
        else:
            # Factor num_workers into two factors r and c > 1.
            r = int(math.floor(sqrt_val))
            while r > 1 and (num_workers % r) != 0:
                r -= 1
            if r == 1:
                raise ValueError("num_workers cannot be factored into a torus with both dimensions > 1")
            c = num_workers // r

        # Create a periodic 2D grid (torus) using NetworkX.
        G = nx.generators.lattice.grid_2d_graph(r, c, periodic=True)
        # Get the adjacency matrix as a NumPy array.
        A_np = nx.adjacency_matrix(G).toarray().astype(float)
        # Convert to a PyTorch tensor.
        A = torch.from_numpy(A_np)
        # Compute the mixing matrix using Metropolis–Hastings weights.
        P = metropolis_hastings_weights(A)
        return P

    elif topology == 'centralized':
        # Every worker averages with all workers equally.
        P = torch.ones((num_workers, num_workers), dtype=torch.float32) / num_workers
        return P

    else:
        raise ValueError(f"Unknown topology {topology}")

########################################################################################################################

def metropolis_hastings_weights(A):
    """
    Given a symmetric adjacency matrix A (a torch tensor with 0/1 entries and zeros on the diagonal)
    for a graph, generate a doubly stochastic mixing matrix P using the Metropolis–Hastings weights.

    For i != j:
        If A[i,j] == 1, then P[i,j] = 1 / (1 + max(deg(i), deg(j)))
        Otherwise, P[i,j] = 0.
    For i == j:
        P[i,i] = 1 - sum_{j != i} P[i,j]

    Args:
        A (torch.Tensor): (n, n) symmetric adjacency matrix.

    Returns:
        P (torch.Tensor): (n, n) doubly stochastic mixing matrix.
    """
    # Compute the degree of each node.
    degrees = A.sum(dim=1)  # shape: (n,)
    # Compute a matrix of max{deg(i), deg(j)}.
    max_deg = torch.maximum(degrees.unsqueeze(1), degrees.unsqueeze(0))
    # Compute off-diagonal weights: where A==1, weight = 1 / (1 + max_deg), else 0.
    # Create a constant tensor 0.0 on the same device/dtype as A.
    zero_tensor = torch.tensor(0.0, dtype=A.dtype, device=A.device)
    P = torch.where(A == 1, 1.0 / (1 + max_deg), zero_tensor)
    # Now, set the diagonal so that each row sums to 1.
    diag = 1 - P.sum(dim=1)
    P = P.clone()  # ensure we have a writable tensor
    indices = torch.arange(P.shape[0])
    P[indices, indices] = diag
    return P

########################################################################################################################