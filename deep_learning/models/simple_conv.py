
import torch
import torch.nn as nn
import torch.nn.functional as F

########################################################################################################################

class SimpleConv(nn.Module):
    def __init__(self, num_classes=10, num_channels=1):
        super(SimpleConv, self).__init__()
        self.conv1 = nn.Conv2d(num_channels, 16, 5, 1)
        self.conv2 = nn.Conv2d(16, 32, 5, 1)
        self.fc1 = nn.Linear(512, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Feature extractor
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)
        # Classifier
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        output = self.fc2(x)
        return output

########################################################################################################################