
import numpy as np
import networkx


def create_mixing_matrix(topology, n_cores):
    assert topology in ['ring', 'torus', 'centralized']
    if topology == 'ring':
        P = np.zeros(shape=(n_cores, n_cores))
        value = 1. / 3 if n_cores >= 3 else 1. / 2
        np.fill_diagonal(P, value)
        np.fill_diagonal(P[1:], value, wrap=False)
        np.fill_diagonal(P[:, 1:], value, wrap=False)
        P[0, n_cores - 1] = value
        P[n_cores - 1, 0] = value
        return P
    elif topology == 'torus':
        # For torus, we allow non-square grids. If n_cores is a perfect square, use that.
        if int(np.sqrt(n_cores)) ** 2 == n_cores:
            r = c = int(np.sqrt(n_cores))
        else:
            # Factor n_cores into two numbers r and c greater than 1.
            r = int(np.floor(np.sqrt(n_cores)))
            while r > 1 and n_cores % r != 0:
                r -= 1
            if r == 1:
                raise ValueError("n_cores cannot be factored into a torus with both dimensions > 1")
            c = n_cores // r
        G = networkx.generators.lattice.grid_2d_graph(r, c, periodic=True)
        # Explicitly cast to float
        P = networkx.adjacency_matrix(G).toarray().astype(np.float64)
        # Add self-loops and normalize each row so that each nonzero entry gets weight = 1/(degree+1)
        for i in range(P.shape[0]):
            P[i, i] = 1
            P[i] = P[i] / P[i].sum()
        return P
    elif topology == 'centralized':
        P = np.ones((n_cores, n_cores), dtype=np.float64) / n_cores
        return P
    # elif topology == 'grid':
    #     assert int(np.sqrt(n_cores)) ** 2 == n_cores
    #     G = networkx.generators.lattice.grid_2d_graph(int(np.sqrt(n_cores)), int(np.sqrt(n_cores)), periodic=True)
    #     P = networkx.adjacency_matrix(G).toarray()
    #     for i in range(0, P.shape[0]):
    #         P[i][i] = 1
    #     P = P / 5
    #     return P


def get_configuration_str(n_nodes, sigma, zeta, topology, lr):
    return f"n_nodes_{n_nodes}_sigma_{sigma:.2f}_zeta_{zeta:.2f}_topology_{topology}_lr_{lr}"