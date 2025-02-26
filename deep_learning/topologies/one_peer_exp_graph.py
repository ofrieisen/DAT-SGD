
from .base import Topology
import torch
import math

########################################################################################################################

class OnePeerExpGraph(Topology):
    def __init__(self, n_nodes):
        """
        Args:
            n_nodes (int): total number of nodes.
        """
        super().__init__(n_nodes)

        # Precompute a list of matrices (one per exponent)
        self.n_exponents = int(math.floor(math.log2(n_nodes - 1))) + 1
        self.matrices = self._compute_all_matrices()
        # Use an index to cycle through the precomputed matrices:
        self.idx = 0

    def _compute_single_matrix(self, exponent):
        """
        Compute a mixing matrix for a given exponent.
        Each node i assigns weight 1/2 to itself and weight 1/2 to one neighbor.
        If randomize is True, the neighbor is chosen with a random sign.
        Otherwise, we use the positive offset.
        """
        w = torch.zeros((self.n_nodes, self.n_nodes))
        for i in range(self.n_nodes):
            # self-weight
            w[i, i] = 0.5
            w[i, (i +  2 ** exponent) % self.n_nodes] = 0.5
        return w

    def _compute_all_matrices(self):
        """
        Precompute one mixing matrix per exponent (0 to n_exponents-1).
        """
        matrices = []
        for j in range(self.n_exponents):
            matrices.append(self._compute_single_matrix(j))
        return matrices

    def get_mixing_matrix(self):
        """
        Returns the current mixing matrix.
        You can either choose to cycle through the precomputed list or, alternatively,
        recompute a new one each time update() is called.
        """
        return self.matrices[self.idx]

    def update(self):
        """
        Update the current mixing matrix. Here, we simply cycle to the next precomputed matrix.
        Alternatively, you could recompute the matrices with a new randomization.
        """
        self.idx = (self.idx + 1) % len(self.matrices)
        # return self.get_mixing_matrix()

########################################################################################################################