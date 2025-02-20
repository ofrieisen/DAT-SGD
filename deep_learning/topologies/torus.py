
from .base import Topology
import torch
import math
import networkx as nx

########################################################################################################################

class Torus(Topology):
    def __init__(self, n_nodes):
        """
        Args:
            n_nodes (int): total number of nodes.
        """
        super().__init__(n_nodes)

        self.matrices = [self._compute_matrix()]

    def _compute_matrix(self):
        # If num_workers is a perfect square, use a square grid.
        sqrt_val = math.sqrt(self.n_nodes)
        if sqrt_val.is_integer():
            r = c = int(sqrt_val)
        else:
            # Factor num_workers into two factors r and c > 1.
            r = int(math.floor(sqrt_val))
            while r > 1 and (self.n_nodes % r) != 0:
                r -= 1
            if r == 1:
                raise ValueError("n_nodes cannot be factored into a torus with both dimensions > 1")
            c = self.n_nodes // r

        # Create a periodic 2D grid (torus) using NetworkX.
        G = nx.generators.lattice.grid_2d_graph(r, c, periodic=True)
        # Get the adjacency matrix as a NumPy array.
        A_np = nx.adjacency_matrix(G).toarray().astype(float)
        # Convert to a PyTorch tensor.
        A = torch.from_numpy(A_np)
        # Compute the mixing matrix using Metropolis–Hastings weights.
        w = self.metropolis_hastings_matrix(A)
        return w

########################################################################################################################