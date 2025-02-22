from .simple_conv import SimpleConv
from .lenet import LeNet
from .resnet import *
from .vgg import *

########################################################################################################################

MODEL_REGISTRY = {
    'simple_conv': SimpleConv,
    'lenet': LeNet,
    'resnet20': resnet20,
    'vgg11': vgg11,
}

########################################################################################################################

def get_model(model, **kwargs):
    assert model in MODEL_REGISTRY, "Model {} is unknown/unsupported".format(model)
    return MODEL_REGISTRY[model](**kwargs)

########################################################################################################################