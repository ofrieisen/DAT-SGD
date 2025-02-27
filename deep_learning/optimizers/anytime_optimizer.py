
import torch
from torch.optim.optimizer import Optimizer, required

########################################################################################################################

class AnytimeSGD(Optimizer):
    def __init__(self, params, lr=required, gamma=0.1, momentum=0.0, weight_decay=0.0):
        """
        Implements SGD with anytime averaging (exponential moving average update).

        Args:
            params (iterable): Iterable of model parameters (the queries, θ).
            lr (float): Learning rate.
            gamma (float): Coefficient for exponential moving average update of queries.
                              For example, queries <- (1 - gamma)*queries + gamma*w.
            momentum (float): Momentum factor.
            weight_decay (float): L2 regularization coefficient.
        """
        defaults = dict(lr=lr, gamma=gamma, momentum=momentum, weight_decay=weight_decay)
        super(AnytimeSGD, self).__init__(params, defaults)

    def step(self, closure=None):
        """
        Performs a single optimization step.
        The gradients are assumed to be computed on the model parameters (queries, θ).
        In this step, we update the underlying weights (w) with the gradients,
        and then update the queries (θ) as an exponential moving average (EMA) of the new w.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            gamma = group['gamma']
            momentum = group['momentum']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue

                # Get the gradient
                grad = p.grad.data

                # Apply weight decay (L2 penalty) if specified.
                if weight_decay != 0:
                    grad.add_(p.data, alpha=weight_decay)

                # Initialize optimizer state for this parameter if needed.
                state = self.state[p]
                if 'w' not in state:
                    # Initialize underlying weight w as a clone of the query p.
                    state['w'] = p.data.detach().clone()
                    # Optionally, if momentum is used, initialize the momentum buffer.
                    if momentum > 0:
                        state['momentum_buffer'] = torch.zeros_like(p.data)

                # If momentum is used, update the momentum buffer.
                if momentum > 0:
                    buf = state.get('momentum_buffer', torch.zeros_like(p.data))
                    buf.mul_(momentum).add_(grad)
                    state['momentum_buffer'] = buf
                    effective_grad = buf
                else:
                    effective_grad = grad

                # Update the underlying weights (w) using the gradient.
                w = state['w']
                w.add_(effective_grad, alpha=-lr)

                # Update the query parameters (x) with an exponential moving average (EMA)
                # Example: new x = (1 - gamma) * old x + gamma * new w.
                p.data.mul_(1 - gamma).add_(w, alpha=gamma)
                # TODO: add option of standard averaging (with anytime weights alpha_t=1)

        return loss

########################################################################################################################