
from .base import Topology
import torch

########################################################################################################################

class Centralized(Topology):
    def __init__(self, n_nodes):
        """
        Args:
            n_nodes (int): total number of nodes.
        """
        super().__init__(n_nodes)

        w = torch.ones((n_nodes, n_nodes), dtype=torch.float32) / n_nodes
        self.matrices = [w]

########################################################################################################################