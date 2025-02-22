
import torch.nn as nn
import torch.nn.functional as F

########################################################################################################################

class LeNet(nn.Module):
    def __init__(self, num_classes=10, num_channels=1):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(num_channels, 6, 5)
        self.gn1 = nn.GroupNorm(2, 6)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.gn2 = nn.GroupNorm(4, 16)
        self.fc1   = nn.Linear(16*5*5, 120)     # Assuming 32x32 input size (rescaled MNIST)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, num_classes)

    def forward(self, x):
        out = F.relu(self.conv1(x))
        out = self.gn1(out)
        out = F.max_pool2d(out, 2)
        out = F.relu(self.conv2(out))
        out = self.gn2(out)
        out = F.max_pool2d(out, 2)
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out))
        out = F.relu(self.fc2(out))
        out = self.fc3(out)
        return out

########################################################################################################################