import torch
import torch.nn as nn
import torch.nn.functional as F
class GatedDenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate, dilation=1):
        super().__init__()

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, 4 * growth_rate, kernel_size=1, bias=False
        )

        self.bn2 = nn.BatchNorm2d(4 * growth_rate)
        self.conv2 = nn.Conv2d(
            4 * growth_rate,
            growth_rate,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False
        )

        self.gate = nn.Sequential(
            nn.Conv2d(growth_rate, growth_rate, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        out = out * self.gate(out)
        return out
class DenseLayerWrapper(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        new_feat = self.layer(x)
        return torch.cat([x, new_feat], dim=1)

class MultiDilatedDenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()

        self.d1 = GatedDenseLayer(in_channels, growth_rate, dilation=1)
        self.d2 = GatedDenseLayer(in_channels, growth_rate, dilation=2)
        self.d3 = GatedDenseLayer(in_channels, growth_rate, dilation=3)

    def forward(self, x):
        f1 = self.d1(x)
        f2 = self.d2(x)
        f3 = self.d3(x)

        new_feat = torch.cat([f1, f2, f3], dim=1)
        return torch.cat([x, new_feat], dim=1)

class DenseBlock(nn.Module):
    def __init__(self, num_layers, in_channels, growth_rate, multi_scale=False):
        super().__init__()
        layers = []
        channels = in_channels

        for _ in range(num_layers):
            if multi_scale:
                layer = MultiDilatedDenseLayer(channels, growth_rate)
                channels += growth_rate * 3
            else:
                base = GatedDenseLayer(channels, growth_rate)
                layer = DenseLayerWrapper(base)
                channels += growth_rate

            layers.append(layer)

        self.block = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, x):
        return self.block(x)

class TransitionLayer(nn.Module):
    def __init__(self, in_channels, compression=0.5):
        super().__init__()
        out_channels = int(in_channels * compression)

        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        )

        self.out_channels = out_channels

    def forward(self, x):
        return self.layer(x)


class scSE(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.sSE = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)





class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, x, class_idx=None):
        self.model.zero_grad()

        output = self.model(x)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[:, class_idx]
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = F.relu(cam)
        cam -= cam.min()
        cam /= cam.max() + 1e-8

        return cam

class MDGDenseNet(nn.Module):
    def __init__(self, num_classes=4, input_channels=1):
        super().__init__()

        growth_rate = 32
        compression = 0.5
        self.conv0 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        channels = 64

        self.db1 = DenseBlock(6, channels, growth_rate, multi_scale=False)
        channels = self.db1.out_channels
        self.tr1 = TransitionLayer(channels, compression)
        channels = self.tr1.out_channels

        self.db2 = DenseBlock(12, channels, growth_rate, multi_scale=False)
        channels = self.db2.out_channels
        self.tr2 = TransitionLayer(channels, compression)
        channels = self.tr2.out_channels

        self.db3 = DenseBlock(8, channels, growth_rate, multi_scale=True)
        channels = self.db3.out_channels
        self.scse3 = scSE(channels)
        self.tr3 = TransitionLayer(channels, compression)
        channels = self.tr3.out_channels

        self.db4 = DenseBlock(6, channels, growth_rate, multi_scale=False)
        channels = self.db4.out_channels
        self.scse4 = scSE(channels)

        self.bn = nn.BatchNorm2d(channels)
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.conv0(x)

        x = self.db1(x)
        x = self.tr1(x)

        x = self.db2(x)
        x = self.tr2(x)

        x = self.db3(x)
        x = self.scse3(x)
        x = self.tr3(x)

        x = self.db4(x)
        x = self.scse4(x)

        x = F.relu(self.bn(x))
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)

        return self.fc(x)

