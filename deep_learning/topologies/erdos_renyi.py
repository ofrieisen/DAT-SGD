
from .base import Topology
import numpy as np
import networkx as nx

########################################################################################################################

class ErdosRenyiGraph(Topology):
    def __init__(self, n_nodes, prob=0.5, seed=42):
        """
        Args:
            n_nodes (int): total number of nodes.
            prob (float): ER graph connection probability.
            seed (int): Random seed for reproducing graph.
        """
        super().__init__(n_nodes)
        self.prob = prob
        self.rng = np.random.RandomState(seed)

        self.matrices = [self._compute_matrix()]

    def _compute_matrix(self):
        assert self.prob >= 2 / (self.n_nodes - 1), "Need higher probability to create a connected E-R graph!"

        G = None
        while G is None or not nx.is_connected(G):  # sample until get fully connected graph
            new_seed = int(self.rng.randint(0, 2 ** 31 - 1))
            G = nx.erdos_renyi_graph(self.n_nodes, self.prob, seed=new_seed)

        # Get adjacency matrix
        A = nx.adjacency_matrix(G).toarray().astype(np.float64)
        # Get mixing matrix with Metropolis-Hastings weights
        w = self.metropolis_hastings_matrix(A)
        return w

########################################################################################################################