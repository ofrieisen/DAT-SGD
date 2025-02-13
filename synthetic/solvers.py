
# ----------------------- Solver Functions ---------------------------------
def decentralized_sgd(problem, X_init, P, eta, num_iter=1000, tol=0.0):
    """
    Run decentralized SGD on the given problem.

    :param problem: An instance of DistributedLeastSquares.
    :param X_init: Initial iterate of shape (dim, num_nodes).
    :param P: Mixing matrix of shape (num_nodes, num_nodes).
    :param eta: Step size.
    :param num_iter: Maximum number of iterations.
    :param tol: Tolerance for convergence (consensus distance).
    :return: (errors, X_final), where errors is a list of consensus distances.
    """
    X = X_init.copy()
    errors = [problem.consensus_distance_from_opt(X)]

    for i in range(num_iter):
        # Compute stochastic gradients.
        sgrad = problem.stochastic_grads(X)  # shape: (dim, num_nodes)
        # Local gradient update.
        X = X - eta * sgrad
        # Gossip averaging using mixing matrix.
        X = X.dot(P)
        # Measure consensus distance.
        err = problem.consensus_distance_from_opt(X)
        errors.append(err)
        if err < tol:
            break
    return errors, X


def decentralized_anytime_sgd(problem, X_init, P, eta, num_iter=1000, tol=0.0, averaging='running', gamma=0.9, cutoff=None):
    """
    Run decentralized anytime SGD on the given problem with two averaging options.

    Two averaging mechanisms are supported:
      - 'running': standard running average: X = X + (W - X) / (t+1)
      - 'momentum': momentum-like exponential moving average update: X = gamma * X + (1-gamma) * W (default gamma=0.9)

    Additionally, errors are tracked for both X and W.

    :param problem: an instance of DistributedLeastSquares with methods:
                    - stochastic_grads(X): returns stochastic gradients (shape (dim, num_nodes))
                    - consensus_distance_from_opt(X): returns average squared distance from x_star.
    :param X_init: initial iterate, shape (dim, num_nodes)
    :param P: mixing matrix, shape (num_nodes, num_nodes)
    :param eta: step size
    :param num_iter: maximum number of iterations
    :param tol: tolerance for convergence (measured on both X and W)
    :param averaging: 'running' for running average (default) or 'momentum' for momentum-like averaging
    :param gamma: momentum parameter used when averaging='momentum' (default: 0.9)
    :param cutoff: decay cutoff used when averaging='running' (default: None)
    :return: (errors_X, errors_W, X_final, W_final)
             errors_X: list of consensus distances for X over iterations
             errors_W: list of consensus distances for W over iterations
             X_final: final X iterate (shape (dim, num_nodes))
             W_final: final W iterate (shape (dim, num_nodes))
    """
    X = X_init.copy()
    W = X_init.copy()


    # Track errors on both X and W.
    errors_X = [problem.consensus_distance_from_opt(X)]
    errors_W = [problem.consensus_distance_from_opt(W)]

    for t in range(num_iter):
        # Compute stochastic gradients at X (shape: (dim, num_nodes))
        sgrad = problem.stochastic_grads(X)

        # Local update on the auxiliary iterate W.
        W = W - eta * sgrad

        # Update X with one of the two averaging mechanisms.
        if averaging == 'running':
            # Running average: X = X + (W - X) / (t+1)
            coeff = min(cutoff, t+1) if cutoff is not None else t+1
            X = X + (W - X) / coeff
        elif averaging == 'momentum':
            # Momentum-like update: X = gamma * X + (1 - gamma) * W
            X = gamma * X + (1 - gamma) * W
        else:
            raise ValueError(f"Unknown averaging mechanism: {averaging}")

        # Gossip averaging on both iterates.
        W = W.dot(P)
        X = X.dot(P)

        # Track consensus distances for both X and W.
        err_X = problem.consensus_distance_from_opt(X)
        err_W = problem.consensus_distance_from_opt(W)
        errors_X.append(err_X)
        errors_W.append(err_W)

        # Stop if both iterates are sufficiently close to the optimum.
        if err_X < tol:
            break

    return errors_X, errors_W, X, W
