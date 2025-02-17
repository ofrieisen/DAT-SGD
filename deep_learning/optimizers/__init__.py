from torch.optim import SGD
from .anytime_optimizer import AnytimeSGD

########################################################################################################################

OPTIMIZER_REGISTRY = {
    'sgd': SGD,
    'anytime-sgd': AnytimeSGD
}

########################################################################################################################

def get_optimizer(optimizer, params, **kwargs):
    assert optimizer in OPTIMIZER_REGISTRY, "Optimizer {} is unknown/unsupported".format(optimizer)
    return OPTIMIZER_REGISTRY[optimizer](params, **kwargs)

########################################################################################################################