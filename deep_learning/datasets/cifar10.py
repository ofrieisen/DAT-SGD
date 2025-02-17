
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from .base import Dataset

########################################################################################################################

class CIFAR10(Dataset):
    def __init__(self):
        super().__init__()

        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        self.trainset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_train)
        # if rule_params['data_dist'] == 'noniid':
        #     self.trainset = self.distribute_data(self.trainset, data_dist_rule, **rule_params)

        self.testset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform_test)

        self.num_classes = 10
        self.num_channels = 3
        self.criterion = nn.CrossEntropyLoss()

########################################################################################################################