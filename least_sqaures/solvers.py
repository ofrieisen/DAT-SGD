
# --------------------------------------------- Solver Functions -------------------------------------------------------

def decentralized_sgd(problem, X_init, P, eta, use_gt=False, num_iter=1000, tol=0.0):
    """
    Run decentralized SGD (with or without gradient tracking) on the given problem.

    Both methods update X via a step of the form:
        X = X - eta * update
    where:
      - For decentralized SGD, update is simply the stochastic gradient.
      - For gradient tracking, update is the tracking variable that is updated via:
            update = update.dot(P) + new_grad - grad
        with grad being the previous stochastic gradient.

    :param problem: An instance of DistributedLeastSquares.
    :param X_init: Initial iterate of shape (dim, num_nodes).
    :param P: Mixing matrix of shape (num_nodes, num_nodes).
    :param eta: Step size.
    :param use_gt: Whether to use gradient tracking.
    :param num_iter: Maximum number of iterations.
    :param tol: Tolerance for convergence (consensus distance).
    :return: (errors, X_final), where errors is a list of consensus distances.
    """

    X = X_init.copy()
    errors = [problem.consensus_distance_from_opt(X)]

    # For gradient tracking, initialize the extra variables.
    if use_gt:
        # Compute initial stochastic gradient and set the tracking variable.
        grad = problem.stochastic_grads(X)
        update = grad.copy()  # This serves as Y in GT.
    else:
        update = None  # Will be computed on the fly in each iteration.

    for _ in range(num_iter):
        # For decentralized SGD, compute the stochastic gradient at every iteration.
        # For GT, use the tracking variable (already computed).
        update = update if use_gt else problem.stochastic_grads(X)

        # Update step.
        X -= eta * update

        # Gossip averaging of parameters.
        X = X.dot(P)

        if use_gt:
            # In GT, update the tracking variable.
            new_grad = problem.stochastic_grads(X)
            # Combine the gossip step on the previous tracking variable with the gradient correction.
            update = update.dot(P) + new_grad - grad
            # Update the stored stochastic gradient.
            grad = new_grad.copy()

        err = problem.consensus_distance_from_opt(X)
        errors.append(err)
        if err < tol:
            break

    return errors, X

########################################################################################################################

def decentralized_anytime_sgd(problem, X_init, P, eta, use_gt=False, num_iter=1000, tol=0.0, averaging='running', gamma=0.9, cutoff=None):
    """
    Run decentralized anytime SGD (with or without gradient tracking) on the given problem with two averaging options.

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
    :param use_gt: Whether to use gradient tracking.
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
    # Track error on X.
    errors = [problem.consensus_distance_from_opt(X)]

    # For gradient tracking, initialize the extra variables.
    if use_gt:
        # Compute initial stochastic gradient and set the tracking variable.
        grad = problem.stochastic_grads(X)
        update = grad.copy()  # This serves as Y in GT.
    else:
        update = None  # Will be computed on the fly in each iteration.

    for t in range(1, num_iter + 1):

        update = update if use_gt else problem.stochastic_grads(X)

        # Update step.
        W -= eta * update

        # Update X with one of the two averaging mechanisms.
        if averaging == 'running':
            # Running average: X = X + (W - X) / t
            coeff = 1 / min(cutoff, t) if cutoff is not None else 1 / t
            X = X + coeff * (W - X)
        elif averaging == 'momentum':
            # Momentum-like update: X = gamma * X + (1 - gamma) * W
            X = gamma * X + (1 - gamma) * W
        else:
            raise ValueError(f"Unknown averaging mechanism: {averaging}")

        # Gossip averaging on both iterates.
        W = W.dot(P)
        X = X.dot(P)

        if use_gt:
            # In GT, update the tracking variable.
            new_grad = problem.stochastic_grads(X)
            # Combine the gossip step on the previous tracking variable with the gradient correction.
            update = update.dot(P) + new_grad - grad
            # Update the stored stochastic gradient.
            grad = new_grad.copy()

        err = problem.consensus_distance_from_opt(X)
        errors.append(err)
        if err < tol:
            break

    return errors, X

########################################################################################################################