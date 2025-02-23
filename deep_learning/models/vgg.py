'''VGG11/13/16/19 in Pytorch.'''
import torch
import torch.nn as nn

########################################################################################################################

cfg = {
    'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}

########################################################################################################################

class VGG(nn.Module):
    def __init__(self, vgg_name, num_channels=3, num_classes=10):
        super(VGG, self).__init__()
        self.num_channels = num_channels
        self.features = self._make_layers(cfg[vgg_name])
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        out = self.features(x)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out

    def _make_layers(self, cfg):
        layers = []
        in_channels = self.num_channels
        for x in cfg:
            if x == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [nn.Conv2d(in_channels, x, kernel_size=3, padding=1),
                           # nn.BatchNorm2d(x),
                           nn.GroupNorm(8,x),
                           nn.ReLU(inplace=True)]
                in_channels = x
        layers += [nn.AvgPool2d(kernel_size=1, stride=1)]
        return nn.Sequential(*layers)

########################################################################################################################

def vgg11(num_channels=3, num_classes=10):
    return VGG('VGG11', num_channels=num_channels, num_classes=num_classes)

def vgg13(num_channels=3, num_classes=10):
    return VGG('VGG13', num_channels=num_channels, num_classes=num_classes)

def vgg16(num_channels=3, num_classes=10):
    return VGG('VGG16', num_channels=num_channels, num_classes=num_classes)

def vgg19(num_channels=3, num_classes=10):
    return VGG('VGG19', num_channels=num_channels, num_classes=num_classes)

########################################################################################################################

def inspect_net(net):
    import numpy as np
    total_params = 0

    for x in filter(lambda p: p.requires_grad, net.parameters()):
        total_params += np.prod(x.data.numpy().shape)
    print("Total number of params", total_params)
    print("Total layers", len(list(filter(lambda p: p.requires_grad and len(p.data.size())>1, net.parameters()))))

########################################################################################################################

if __name__ == "__main__":
    for net_name in cfg.keys():
        if net_name.lower().startswith('vgg'):
            print(net_name)
            inspect_net(globals()[net_name.lower()]())
            print()

########################################################################################################################