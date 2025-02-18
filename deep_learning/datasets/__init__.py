from .mnist import MNIST
from .fashion_mnist import FashionMNIST
from .cifar10 import CIFAR10

########################################################################################################################

DATASET_REGISTRY = {
    'mnist': MNIST,
    'fashion_mnist': FashionMNIST,
    'cifar10': CIFAR10
}

########################################################################################################################

def get_dataset(dataset, **kwargs):
    assert dataset in DATASET_REGISTRY, "Dataset {} is unknown/unsupported".format(dataset)
    return DATASET_REGISTRY[dataset](**kwargs)

########################################################################################################################