
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import matplotlib
import networkx
import random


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


def generate_functions(num_nodes, num_dim, zeta):
    A = [1 / np.sqrt(num_nodes) * np.eye(num_dim) * (i + 1) for i in range(num_nodes)]
    B = [np.random.normal(0, zeta / (i + 1), size=num_dim) for i in range(num_nodes)]
    # A.shape = (num_nodes, num_dim, num_dim)
    # B.shape = (num_nodes, num_dim)
    return np.array(A), np.array(B)


def argmin_f(A, B):
    x_star = np.linalg.inv(np.einsum("ijk,ikl->jl", A, A)).dot(np.einsum("ijk,ij->k", A, B))
    return x_star


def argmin_f_noinv(A, B):
    num_nodes, num_dim, _ = A.shape
    scaling_sum = sum(((i + 1) / np.sqrt(num_nodes)) ** 2 for i in range(num_nodes))
    return np.sum(np.einsum("ijk,ij->ik", A, B), axis=0) / scaling_sum


# def consensus_distance(X, A, B, x_star):  # ||x-x*||^2
#     # X.shape = (num_dim, num_nodes)
#     # A.shape = (num_nodes, num_dim, num_dim)
#     # B.shape = (num_nodes, num_dim)
#
#     x_star = argmin_f_noinv(A, B)
#     num_nodes = X.shape[1]
#     dist = [np.linalg.norm(X[:, i] - x_star) ** 2 for i in range(0, num_nodes)]
#     return np.mean(dist)

def consensus_distance(X, x_star):  # ||x-x*||^2
    # X.shape = (num_dim, num_nodes)
    # x_star.shape = (num_dim,)

    num_nodes = X.shape[1]
    dist = [np.linalg.norm(X[:, i] - x_star) ** 2 for i in range(num_nodes)]
    return np.mean(dist)

def stoch_gradient(X: np.ndarray, A, B, sigma):
    # X.shape = (num_dim, num_nodes)
    # A.shape = (num_nodes, num_dim, num_dim)
    # B.shape = (num_nodes, num_dim)
    num_nodes, num_dim = B.shape
    AXmB = np.einsum("ijk, ik -> ij", A, X.T) - B  # shape (num_nodes, num_dim)
    grad = np.einsum("ijk,ij->ik", A, AXmB)  # shape (num_nodes, num_dim)
    noise = np.random.normal(0, sigma / np.sqrt(num_dim), size=B.shape)
    return grad + noise  # shape (num_nodes, num_dim)
