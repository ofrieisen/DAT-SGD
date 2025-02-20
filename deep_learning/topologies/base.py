
import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

########################################################################################################################

class Topology:
    def __init__(self, n_nodes, **kwargs):
        self.n_nodes = n_nodes

    def get_mixing_matrix(self):
        """ Return the current mixing matrix (torch.Tensor)"""
        return self.matrices[0]

    def update(self):
        """Update internal state (e.g., for dynamic topologies)"""
        # Optionally override in subclass if your topology is dynamic.
        pass

    def visualize(self):

        n_matrices = len(self.matrices)

        pos = {str(n): 0.5 * np.array([np.cos(2 * np.pi * n / self.n_nodes), np.sin(2 * np.pi * n / self.n_nodes)]) for
               n in range(self.n_nodes)}
        plt.figure(figsize=(2 * n_matrices, 2))

        for t in range(n_matrices):
            plt.subplot(1, n_matrices, t + 1)
            G = nx.Graph()

            for i in range(self.n_nodes):
                G.add_node(str(i))

                for i in range(self.n_nodes):
                    for j in range(self.n_nodes):
                        if self.matrices[t][i, j] > 0:
                            G.add_edge(str(i), str(j))

            nx.draw(G, pos=pos)
        plt.show()

    @staticmethod
    def metropolis_hastings_matrix(A):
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
        w = torch.where(A == 1, 1.0 / (1 + max_deg), zero_tensor)
        # Now, set the diagonal so that each row sums to 1.
        diag = 1 - w.sum(dim=1)
        w = w.clone()  # ensure we have a writable tensor
        indices = torch.arange(w.shape[0])
        w[indices, indices] = diag
        return w

########################################################################################################################