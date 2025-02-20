
from .base import Topology
import torch

########################################################################################################################

class Ring(Topology):
    def __init__(self, n_nodes):
        """
        Args:
            n_nodes (int): total number of nodes.
        """
        super().__init__(n_nodes)

        # ring mixing matrix
        value = 1.0 / 3 if self.n_nodes >= 3 else 1.0 / 2
        w = torch.zeros((self.n_nodes, self.n_nodes))
        w.fill_diagonal_(value)
        # Set the immediate neighbors.
        for i in range(self.n_nodes - 1):
            w[i, i + 1] = value
            w[i + 1, i] = value
        # Wrap-around for ring connectivity.
        w[0, self.n_nodes - 1] = value
        w[self.n_nodes - 1, 0] = value

        self.matrices = [w]

########################################################################################################################