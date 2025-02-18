
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from .base import Dataset

########################################################################################################################

class FashionMNIST(Dataset):
    def __init__(self):
        super().__init__()

        transform_train = transforms.Compose([
            torchvision.transforms.Resize((32, 32)),    # For LeNet architecture
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])

        transform_test = transforms.Compose([
            torchvision.transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        self.trainset = torchvision.datasets.FashionMNIST(
            root='./data', train=True, download=True, transform=transform_train)

        self.testset = torchvision.datasets.FashionMNIST(
            root='./data', train=False, download=True, transform=transform_test)

        self.num_classes = 10
        self.num_channels = 1
        self.criterion = nn.CrossEntropyLoss()

########################################################################################################################