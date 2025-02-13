
import numpy as np


class DistributedLeastSquares:
    def __init__(self, dim, num_nodes, sigma, zeta):
        '''

        :param dim: dimension
        :param num_nodes: number of nodes/machines
        :param sigma: gradient noise std
        :param zeta: heterogeneity parameter
        '''
        self.dim = dim
        self.num_nodes = num_nodes
        self.sigma = sigma
        self.zeta = zeta

        self.generate_functions()

        self.x_star = self.argmin_f()

    def generate_functions(self):
        # sample matrices (data points/features)
        # self.A = np.random.randn(self.num_nodes, self.dim, self.dim) / np.sqrt(self.dim)
        self.A = np.random.randn(self.num_nodes, self.dim, self.dim)

        # sample optimal solution (of global objective)
        self.x_star = np.random.randn(self.dim) / np.sqrt(self.dim)
        # x_sharp = np.random.randn(self.dim) / np.sqrt(self.dim)

        # Introduce heterogeneity via perturbation of x_star -> x_star - N(0,zeta^2/d).  shape = (num_nodes, dim)
        delta = self.zeta * np.random.randn(self.num_nodes, self.dim) / np.sqrt(self.dim)

        # Now, compute b for all nodes in one go.
        # Here, np.einsum('ijk,ik->ij', A, x_star_minus_delta) computes, for each node i:
        #    b[i] = A[i] dot (x_star - delta[i])
        self.b = np.einsum('ijk,ik->ij', self.A, self.x_star - delta)

        # self.A.shape = (num_nodes, dim, dim)
        # self.b.shape = (num_nodes, dim)

    def argmin_f(self):

        ATA = sum([A_i.T.dot(A_i) for A_i in self.A])
        ATB = sum([A_i.T.dot(b_i) for A_i, b_i in zip(self.A, self.b)])
        # Solve the linear system ATA * x_star = ATB.
        x_star = np.linalg.solve(ATA, ATB)
        return x_star

    def stochastic_grads(self, X: np.ndarray):
        '''

        :param X: query point, X.shape=(dim, num_nodes)
        :return: stochastic gradients of shape (dim, num_nodes)
        '''

        # Compute A_i * x_i - b_i for each node.
        # X.T has shape (num_nodes, dim), so:
        residual = np.einsum("ijk,ik->ij", self.A, X.T) - self.b  # shape: (num_nodes, dim)

        # Compute gradient for each node: A_i^T (A_i x_i - b_i)
        grad = np.einsum("ijk,ij->ik", self.A, residual)  # shape: (num_nodes, dim)

        # Add stochastic noise
        noise = np.random.normal(0, self.sigma / np.sqrt(self.dim), size=(self.num_nodes, self.dim))

        # The per-node gradients are in shape (num_nodes, dim); we want to return (dim, num_nodes)
        return (grad + noise).T

    def consensus_distance_from_opt(self, X: np.ndarray):
        '''

        :param X: query point, X.shape=(dim, num_nodes)
        :return: average squared distance from x_star
        '''

        nodes_dist = [np.linalg.norm(x_node - self.x_star) ** 2 for x_node in X.T]
        return np.mean(nodes_dist)
        # return np.mean(np.sum((X - self.x_star[:, None])**2, axis=0))