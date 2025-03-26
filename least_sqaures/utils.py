
import numpy as np
import networkx as nx
import math

########################################################################################################################

def create_mixing_matrix(topology, n_nodes, **kwargs):
    if topology == 'ring':

        P = np.zeros(shape=(n_nodes, n_nodes))
        value = 1. / 3 if n_nodes >= 3 else 1. / 2
        np.fill_diagonal(P, value)
        np.fill_diagonal(P[1:], value, wrap=False)
        np.fill_diagonal(P[:, 1:], value, wrap=False)
        P[0, n_nodes - 1] = value
        P[n_nodes - 1, 0] = value
        return P

    elif topology == 'torus':

        # For torus, we allow non-square grids. If n_cores is a perfect square, use that.
        if int(np.sqrt(n_nodes)) ** 2 == n_nodes:
            r = c = int(np.sqrt(n_nodes))
        else:
            # Factor n_cores into two numbers r and c greater than 1.
            r = int(np.floor(np.sqrt(n_nodes)))
            while r > 1 and n_nodes % r != 0:
                r -= 1
            if r == 1:
                raise ValueError("n_cores cannot be factored into a torus with both dimensions > 1")
            c = n_nodes // r
        G = nx.generators.lattice.grid_2d_graph(r, c, periodic=True)
        # Get adjacency matrix
        A = nx.adjacency_matrix(G).toarray().astype(np.float64)
        # Get mixing matrix with Metropolis-Hastings weights
        P = metropolis_hastings_weights(A)
        return P

    elif topology == 'centralized':

        P = np.ones((n_nodes, n_nodes), dtype=np.float64) / n_nodes
        return P

    elif topology == 'er':  # Erdos-Renyi graph

        prob = kwargs.get('er_prob', 0.5)   # get probability of er model
        # Use a dedicated RNG for reproducible sampling
        er_seed = kwargs.get('er_seed', 42)
        rng = np.random.RandomState(seed=er_seed)

        assert prob >= 2 / (n_nodes - 1), "Need higher probability to create a connected E-R graph!"

        G = None
        while G is None or not nx.is_connected(G):   # sample until get fully connected graph
            new_seed = int(rng.randint(0, 2**31 - 1))
            G = nx.erdos_renyi_graph(n_nodes, prob, seed=new_seed)

        # Get adjacency matrix
        A = nx.adjacency_matrix(G).toarray().astype(np.float64)
        # Get mixing matrix with Metropolis-Hastings weights
        P = metropolis_hastings_weights(A)
        return P
 
    elif topology == 'exp':
        # Create exponential graph topology communication matrix
        n_neighbors = int(math.log2(n_nodes-1))
        P = np.zeros((n_nodes, n_nodes))
        
        # Normalize factor
        norm_factor = 1 / (math.ceil(math.log2(n_nodes)) + 1)
        
        for i in range(n_nodes):
            # Self-connection weight
            P[i, i] = norm_factor
            
            # Connections to exponential neighbors
            for j in range(n_neighbors+1):
                neighbor_idx = (i + 2**j) % n_nodes
                P[i, neighbor_idx] = norm_factor
        
        return P

    else:

        raise ValueError(f"Unknown topology {topology}")

########################################################################################################################

def metropolis_hastings_weights(A):
    """
    Given a symmetric adjacency matrix A (with elements 0/1) of a graph,
    generate a doubly stochastic mixing matrix P using the Metropolis-Hastings weights.

    For i != j:
      If A[i, j] == 1 (i.e., i and j are neighbors), then
          P[i, j] = 1 / (1 + max(deg(i), deg(j)))
      Otherwise, P[i, j] = 0.
    For i == j:
      P[i, i] = 1 - sum(P[i, k] for k != i)

    Parameters:
      A (ndarray): n x n symmetric adjacency matrix with zeros on the diagonal.

    Returns:
      P (ndarray): n x n doubly stochastic mixing matrix.
    """

    # Compute the degree of each node
    degrees = np.sum(A, axis=1)

    # Compute a matrix of max{deg(i), deg(j)} for each pair (i,j)
    max_deg = np.maximum(degrees[:, None], degrees[None, :])

    # For each pair (i,j) that are neighbors, assign the weight 1 / (1 + max(deg(i), deg(j))).
    # Since A has zeros on the diagonal, we can directly use it as a mask.
    P = np.where(A == 1, 1.0 / (1 + max_deg), 0.0)

    # Set the diagonal entries so that each row sums to 1.
    diag = 1 - np.sum(P, axis=1)
    np.fill_diagonal(P, diag)

    return P

########################################################################################################################

def spectral_gap(P):
    """
    Compute the spectral gap of the matrix P.

    Parameters:
        P (np.ndarray): The transition/mixing matrix.

    Returns:
        gap (float): The spectral gap defined as 1 - |λ₂|,
                     where |λ₂| is the second largest eigenvalue in absolute value.
    """
    # Compute all eigenvalues.
    eigenvalues = np.linalg.eigvals(P)

    # Sort eigenvalues by their magnitude in descending order.
    sorted_eigs = np.sort(np.abs(eigenvalues))[::-1]

    # Assuming the largest eigenvalue is 1, the spectral gap is defined as:
    gap = 1 - sorted_eigs[1]
    return gap

########################################################################################################################

def is_doubly_stochastic(P, tol=1e-8):
    """
    Check if matrix P is doubly stochastic.

    Parameters:
      P (ndarray): Mixing matrix.
      tol (float): Tolerance for floating point comparisons.

    Returns:
      bool: True if P is doubly stochastic, False otherwise.
    """
    row_sums = np.sum(P, axis=1)
    col_sums = np.sum(P, axis=0)
    nonnegative = np.all(P >= 0)
    row_check = np.all(np.abs(row_sums - 1) < tol)
    col_check = np.all(np.abs(col_sums - 1) < tol)
    return nonnegative and row_check and col_check

########################################################################################################################
########################################################################################################################

if __name__ == '__main__':
    n_nodes = 25
    topologies = ['ring', 'torus', 'er', 'exp', 'centralized']

    for topology in topologies:
        print(f'Topology {topology}')
        P = create_mixing_matrix(topology, n_nodes)
        print(f'Is doubly stochastic: {is_doubly_stochastic(P)}')
        # print("Transition matrix:\n", P)
        rho = spectral_gap(P)
        print(f'Spectral gap: {rho}')
