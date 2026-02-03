# CNN Architectures Reference

> Comprehensive guide to convolutional neural network architectures from foundational to state-of-the-art.

## Table of Contents
1. [Foundational Architectures](#foundational-architectures)
2. [VGG Networks](#vgg-networks)
3. [Inception/GoogLeNet](#inceptiongooglenet)
4. [ResNet Family](#resnet-family)
5. [Efficient Architectures](#efficient-architectures)
6. [Architecture Selection Guide](#architecture-selection-guide)

---

## Foundational Architectures

### LeNet-5 (1998)
The pioneering CNN architecture for digit recognition.

```
Architecture:
Input (32x32) → Conv(6@5x5) → Pool → Conv(16@5x5) → Pool → FC(120) → FC(84) → Output(10)

Key Innovations:
- First practical CNN
- Alternating conv/pool pattern
- ~60K parameters
```

```python
import torch.nn as nn

class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.Tanh(),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

### AlexNet (2012)
The ImageNet breakthrough that sparked the deep learning revolution.

```
Architecture:
Input (224x224x3) → Conv(96@11x11,s4) → Pool → Conv(256@5x5) → Pool →
Conv(384@3x3) → Conv(384@3x3) → Conv(256@3x3) → Pool → FC(4096) → FC(4096) → Output(1000)

Key Innovations:
- ReLU activation (faster training)
- Dropout regularization
- Data augmentation
- GPU training
- ~60M parameters
```

```python
class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(96, 256, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
```

---

## VGG Networks

### VGG Philosophy
"Deeper is better with small filters" - use 3x3 convolutions stacked.

```
Key Insight:
Two 3x3 convolutions = One 5x5 receptive field
Three 3x3 convolutions = One 7x7 receptive field

Benefits:
- More non-linearities (more ReLUs)
- Fewer parameters
- Better gradient flow
```

### VGG-16 Architecture

```python
# VGG-16 Configuration
vgg16_config = [
    64, 64, 'M',           # Block 1: 2 conv layers
    128, 128, 'M',         # Block 2: 2 conv layers
    256, 256, 256, 'M',    # Block 3: 3 conv layers
    512, 512, 512, 'M',    # Block 4: 3 conv layers
    512, 512, 512, 'M',    # Block 5: 3 conv layers
]

class VGG(nn.Module):
    def __init__(self, config, num_classes=1000):
        super().__init__()
        self.features = self._make_layers(config)
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes),
        )

    def _make_layers(self, config):
        layers = []
        in_channels = 3
        for x in config:
            if x == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.extend([
                    nn.Conv2d(in_channels, x, kernel_size=3, padding=1),
                    nn.BatchNorm2d(x),  # Added in VGG-BN
                    nn.ReLU(inplace=True),
                ])
                in_channels = x
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# VGG variants
# VGG-11: ~133M parameters
# VGG-16: ~138M parameters
# VGG-19: ~144M parameters
```

---

## Inception/GoogLeNet

### Inception Philosophy
"Go wider, not just deeper" - process at multiple scales simultaneously.

### Inception Module

```python
class InceptionModule(nn.Module):
    """
    Inception module processes input at multiple scales:
    - 1x1: Point-wise features
    - 3x3: Local features
    - 5x5: Wider context
    - MaxPool: Spatial invariance
    """
    def __init__(self, in_channels, ch1x1, ch3x3_reduce, ch3x3,
                 ch5x5_reduce, ch5x5, pool_proj):
        super().__init__()

        # Branch 1: 1x1 conv
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, ch1x1, kernel_size=1),
            nn.ReLU(inplace=True),
        )

        # Branch 2: 1x1 reduce → 3x3
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, ch3x3_reduce, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch3x3_reduce, ch3x3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # Branch 3: 1x1 reduce → 5x5
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, ch5x5_reduce, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch5x5_reduce, ch5x5, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )

        # Branch 4: MaxPool → 1x1
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        return torch.cat([b1, b2, b3, b4], dim=1)
```

### Inception v3 Improvements

```python
# Factorized convolutions for efficiency
class InceptionV3Module(nn.Module):
    """
    Inception v3 factorizes large convolutions:
    - 5x5 → Two 3x3 convolutions
    - nxn → 1xn + nx1 convolutions (asymmetric)
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        # Factorized 5x5 as two 3x3
        self.factorized_5x5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # Asymmetric factorization: 7x7 → 1x7 + 7x1
        self.asymmetric = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 7), padding=(0, 3)),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=(7, 1), padding=(3, 0)),
            nn.ReLU(inplace=True),
        )
```

---

## ResNet Family

### The Vanishing Gradient Problem
Deep networks suffered from vanishing gradients - ResNet solved this with skip connections.

### Residual Block

```python
class BasicBlock(nn.Module):
    """
    Basic residual block for ResNet-18/34

    y = F(x) + x

    The network learns the residual F(x) = H(x) - x
    If identity is optimal, F(x) → 0 is easier than H(x) → x
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity  # Skip connection!
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """
    Bottleneck block for ResNet-50/101/152

    Uses 1x1 → 3x3 → 1x1 pattern:
    - 1x1: Reduce dimensions
    - 3x3: Process features
    - 1x1: Restore dimensions
    """
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out
```

### ResNet Configurations

```python
# ResNet variants
resnet_configs = {
    'resnet18':  [2, 2, 2, 2],   # ~11M params
    'resnet34':  [3, 4, 6, 3],   # ~21M params
    'resnet50':  [3, 4, 6, 3],   # ~25M params (bottleneck)
    'resnet101': [3, 4, 23, 3],  # ~44M params
    'resnet152': [3, 8, 36, 3],  # ~60M params
}

# Using pretrained ResNet
import torchvision.models as models

resnet50 = models.resnet50(pretrained=True)

# Modify for custom classes
num_classes = 10
resnet50.fc = nn.Linear(resnet50.fc.in_features, num_classes)
```

---

## Efficient Architectures

### MobileNet (Depthwise Separable Convolutions)

```python
class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise separable convolution:
    Standard conv: C_in × C_out × K × K multiplications
    Depthwise sep: C_in × K × K + C_in × C_out multiplications

    Reduction factor: K²/(1 + K²/C_out) ≈ 8-9x for 3x3 kernels
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # Depthwise: one filter per input channel
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3,
                                   stride=stride, padding=1, groups=in_channels,
                                   bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)

        # Pointwise: 1x1 conv to combine channels
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                                   bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x
```

### EfficientNet (Compound Scaling)

```python
"""
EfficientNet scales all dimensions uniformly:
- Depth (layers): d = α^φ
- Width (channels): w = β^φ
- Resolution: r = γ^φ

Where α·β²·γ² ≈ 2 (doubles compute with each φ)

EfficientNet-B0 to B7 use φ = 0, 1, 2, ..., 7
"""

# Using EfficientNet
from torchvision.models import efficientnet_b0, efficientnet_b4

model = efficientnet_b0(pretrained=True)  # ~5M params, 77.1% top-1
model = efficientnet_b4(pretrained=True)  # ~19M params, 82.9% top-1
```

---

## Architecture Selection Guide

### Quick Selection Matrix

| Scenario | Recommended | Why |
|----------|-------------|-----|
| **Learning/Education** | LeNet, AlexNet | Simple, understand fundamentals |
| **General Purpose** | ResNet-50 | Good balance, widely supported |
| **High Accuracy** | EfficientNet-B4+ | State-of-the-art accuracy |
| **Mobile/Edge** | MobileNetV3 | Optimized for efficiency |
| **Transfer Learning** | ResNet, EfficientNet | Strong pretrained features |
| **Real-time** | MobileNetV2, YOLOv5 | Fast inference |
| **Limited Data** | Use pretrained + fine-tune | Leverage learned features |

### Parameters vs Accuracy Trade-off

```
Architecture       | Params  | Top-1 Acc | Speed
-------------------|---------|-----------|-------
MobileNetV2        | 3.4M    | 72.0%     | Very Fast
ResNet-18          | 11.7M   | 69.8%     | Fast
ResNet-50          | 25.6M   | 76.1%     | Medium
EfficientNet-B0    | 5.3M    | 77.1%     | Fast
EfficientNet-B4    | 19.0M   | 82.9%     | Medium
ResNet-152         | 60.2M   | 78.3%     | Slow
```

### Practical Implementation

```python
import torchvision.models as models

def get_model(name, num_classes, pretrained=True):
    """
    Factory function for common architectures
    """
    if name == 'resnet18':
        model = models.resnet18(pretrained=pretrained)
        model.fc = nn.Linear(512, num_classes)

    elif name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Linear(2048, num_classes)

    elif name == 'mobilenet_v2':
        model = models.mobilenet_v2(pretrained=pretrained)
        model.classifier[1] = nn.Linear(1280, num_classes)

    elif name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(1280, num_classes)

    else:
        raise ValueError(f"Unknown model: {name}")

    return model

# Usage
model = get_model('resnet50', num_classes=10, pretrained=True)
```

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core training concepts for CNN architectures
- [Optimization](../../deep-learning-core/reference/optimization.md) - Optimizers and learning rate schedules

**Related Concepts**
- [Regularization](../../deep-learning-core/reference/regularization.md) - Dropout, BatchNorm in CNN architectures
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory for large CNN models
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training loop patterns

**Advanced Topics**
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Vision Transformers (ViT) as alternative to CNNs
- [Classification NN](../../deep-learning-core/reference/classification_nn.md) - Classification layers and loss functions

**Within This Skill**
- [Convolution Basics](convolution_basics.md) - Convolution operations explained
- [Transfer Learning](transfer_learning.md) - How to fine-tune these architectures
- [Image Preprocessing](image_preprocessing.md) - Preparing data for CNNs
