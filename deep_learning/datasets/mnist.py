
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from .base import Dataset

########################################################################################################################

class MNIST(Dataset):
    def __init__(self):
        super().__init__()

        transform_train = transforms.Compose([
            torchvision.transforms.Resize((32, 32)),    # For LeNet architecture
            transforms.ToTensor(),
            transforms.Normalize((0.1309,), (0.2893,))      # For resized image, mean and std slightly change
            # transforms.Normalize((0.1307,), (0.3081,))
        ])

        transform_test = transforms.Compose([
            torchvision.transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.1309,), (0.2893,))
            # transforms.Normalize((0.1307,), (0.3081,))
        ])

        self.trainset = torchvision.datasets.MNIST(
            root='./data', train=True, download=True, transform=transform_train)

        self.testset = torchvision.datasets.MNIST(
            root='./data', train=False, download=True, transform=transform_test)

        self.num_classes = 10
        self.num_channels = 1
        self.criterion = nn.CrossEntropyLoss()

########################################################################################################################