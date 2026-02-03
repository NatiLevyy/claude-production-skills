# Image Preprocessing Reference

> Complete guide to preparing image data for CNN training and inference.

## Table of Contents
1. [Basic Transformations](#basic-transformations)
2. [Normalization Strategies](#normalization-strategies)
3. [Data Augmentation](#data-augmentation)
4. [PyTorch Transforms Pipeline](#pytorch-transforms-pipeline)
5. [Dataset-Specific Preprocessing](#dataset-specific-preprocessing)

---

## Basic Transformations

### Resizing Images

```python
from torchvision import transforms
from PIL import Image

# Method 1: Resize to exact dimensions (may distort)
resize_exact = transforms.Resize((224, 224))

# Method 2: Resize maintaining aspect ratio, then center crop
resize_crop = transforms.Compose([
    transforms.Resize(256),          # Resize shortest edge to 256
    transforms.CenterCrop(224),      # Crop center 224x224
])

# Method 3: Resize with padding (no distortion, no cropping)
class ResizeWithPad:
    def __init__(self, size, fill=0):
        self.size = size
        self.fill = fill

    def __call__(self, img):
        # Get current size
        w, h = img.size
        ratio = min(self.size / w, self.size / h)
        new_w, new_h = int(w * ratio), int(h * ratio)

        # Resize
        img = transforms.functional.resize(img, (new_h, new_w))

        # Pad to square
        pad_w = self.size - new_w
        pad_h = self.size - new_h
        padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)

        return transforms.functional.pad(img, padding, fill=self.fill)
```

### Color Space Conversions

```python
# RGB to Grayscale
grayscale = transforms.Grayscale(num_output_channels=1)  # Single channel
grayscale_3ch = transforms.Grayscale(num_output_channels=3)  # 3 identical channels

# Custom color conversions
import cv2
import numpy as np

def rgb_to_hsv(image):
    """Convert PIL RGB image to HSV"""
    img_np = np.array(image)
    return cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)

def rgb_to_lab(image):
    """Convert PIL RGB image to LAB (perceptually uniform)"""
    img_np = np.array(image)
    return cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
```

### Tensor Conversion

```python
# PIL Image → Tensor
# - Converts to float32
# - Scales from [0, 255] to [0.0, 1.0]
# - Reorders from HWC to CHW
to_tensor = transforms.ToTensor()

# Tensor → PIL Image
to_pil = transforms.ToPILImage()

# NumPy array handling
import torch

def numpy_to_tensor(img_np):
    """
    Convert numpy array (H, W, C) to tensor (C, H, W)
    """
    if img_np.dtype == np.uint8:
        img_np = img_np.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_np)
    return tensor.permute(2, 0, 1)  # HWC → CHW
```

---

## Normalization Strategies

### Standard Normalization

```python
# ImageNet statistics (most common for pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

normalize_imagenet = transforms.Normalize(
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD
)

# CIFAR-10 statistics
CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]

# MNIST statistics (grayscale)
MNIST_MEAN = [0.1307]
MNIST_STD = [0.3081]
```

### Computing Dataset Statistics

```python
def compute_mean_std(dataset):
    """
    Compute mean and std for a dataset

    Use this for custom datasets to get proper normalization values
    """
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=64, shuffle=False, num_workers=4
    )

    mean = 0.0
    std = 0.0
    n_samples = 0

    for images, _ in loader:
        batch_samples = images.size(0)
        # Reshape: (B, C, H, W) → (B, C, H*W)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        n_samples += batch_samples

    mean /= n_samples
    std /= n_samples

    return mean.tolist(), std.tolist()

# Usage
# mean, std = compute_mean_std(my_dataset)
# normalize = transforms.Normalize(mean=mean, std=std)
```

### Denormalization (for visualization)

```python
class Denormalize:
    """
    Reverse normalization for displaying images
    """
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __call__(self, tensor):
        return tensor * self.std + self.mean

# Usage
denorm = Denormalize(IMAGENET_MEAN, IMAGENET_STD)
display_img = denorm(normalized_tensor)
```

---

## Data Augmentation

### Geometric Augmentations

```python
# Horizontal flip (common for most tasks)
h_flip = transforms.RandomHorizontalFlip(p=0.5)

# Vertical flip (for satellite/medical images)
v_flip = transforms.RandomVerticalFlip(p=0.5)

# Random rotation
rotation = transforms.RandomRotation(degrees=15)  # ±15 degrees

# Random affine (rotation + translation + scale + shear)
affine = transforms.RandomAffine(
    degrees=15,           # Rotation range
    translate=(0.1, 0.1), # Max translation as fraction
    scale=(0.9, 1.1),     # Scale range
    shear=10,             # Shear angle
)

# Random perspective
perspective = transforms.RandomPerspective(
    distortion_scale=0.2,
    p=0.5,
)

# Random crop
random_crop = transforms.RandomResizedCrop(
    size=224,
    scale=(0.8, 1.0),     # Crop 80-100% of image
    ratio=(0.9, 1.1),     # Aspect ratio range
)
```

### Color Augmentations

```python
# Color jitter (brightness, contrast, saturation, hue)
color_jitter = transforms.ColorJitter(
    brightness=0.2,   # ±20%
    contrast=0.2,     # ±20%
    saturation=0.2,   # ±20%
    hue=0.1,          # ±10%
)

# Random grayscale
random_gray = transforms.RandomGrayscale(p=0.1)

# Random posterize (reduce bits)
posterize = transforms.RandomPosterize(bits=4, p=0.3)

# Random solarize (invert above threshold)
solarize = transforms.RandomSolarize(threshold=128, p=0.3)

# Random auto contrast
autocontrast = transforms.RandomAutocontrast(p=0.3)

# Random equalize histogram
equalize = transforms.RandomEqualize(p=0.3)
```

### Advanced Augmentations

```python
# Random erasing (cutout-style)
random_erase = transforms.RandomErasing(
    p=0.5,
    scale=(0.02, 0.33),   # Erase 2-33% of image
    ratio=(0.3, 3.3),     # Aspect ratio of erased area
    value=0,              # Fill with black (or 'random')
)

# Gaussian blur
blur = transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))

# Custom CutMix/MixUp (applied at batch level)
def cutmix(images, labels, alpha=1.0):
    """
    CutMix: Cut and paste patches between images
    """
    batch_size = images.size(0)
    indices = torch.randperm(batch_size)

    lam = np.random.beta(alpha, alpha)

    # Random box
    W, H = images.size(3), images.size(2)
    cut_ratio = np.sqrt(1 - lam)
    cut_w = int(W * cut_ratio)
    cut_h = int(H * cut_ratio)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    # Apply cutmix
    images[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]

    # Adjust labels
    lam = 1 - ((x2 - x1) * (y2 - y1)) / (W * H)
    labels_mixed = lam * labels + (1 - lam) * labels[indices]

    return images, labels_mixed
```

---

## PyTorch Transforms Pipeline

### Training Pipeline

```python
train_transform = transforms.Compose([
    # Resize and crop
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),

    # Color augmentation
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    ),

    # Optional: more augmentations
    transforms.RandomRotation(degrees=15),

    # Convert to tensor
    transforms.ToTensor(),

    # Normalize
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),

    # Optional: random erasing (after tensor conversion)
    transforms.RandomErasing(p=0.2),
])
```

### Validation/Test Pipeline

```python
val_transform = transforms.Compose([
    # Deterministic resize and crop
    transforms.Resize(256),
    transforms.CenterCrop(224),

    # Convert to tensor
    transforms.ToTensor(),

    # Same normalization as training
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
```

### Complete Dataset Setup

```python
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

# Create datasets with transforms
train_dataset = ImageFolder(
    root='data/train',
    transform=train_transform
)

val_dataset = ImageFolder(
    root='data/val',
    transform=val_transform
)

# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
)
```

---

## Dataset-Specific Preprocessing

### MNIST Preprocessing

```python
mnist_train_transform = transforms.Compose([
    transforms.RandomAffine(
        degrees=10,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1),
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.1307], std=[0.3081]),
])

mnist_test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.1307], std=[0.3081]),
])
```

### CIFAR-10 Preprocessing

```python
cifar_train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616]
    ),
])

cifar_test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616]
    ),
])
```

### ImageNet Preprocessing

```python
imagenet_train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.4, 0.4, 0.4),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

imagenet_val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])
```

### Medical Imaging Preprocessing

```python
# Medical images often need special handling
medical_transform = transforms.Compose([
    # Resize maintaining aspect ratio
    transforms.Resize(256),
    transforms.CenterCrop(224),

    # Grayscale for X-rays/CT
    transforms.Grayscale(num_output_channels=3),

    # Contrast enhancement
    transforms.RandomAutocontrast(p=0.5),

    # Careful augmentation (preserve diagnostic features)
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),

    transforms.ToTensor(),
    # Custom normalization for medical data
    transforms.Normalize(mean=[0.5], std=[0.5]),
])
```

---

## See Also

**Prerequisites**
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - General data handling and normalization
- [Tensors Operations](../../pytorch-mastery/reference/tensors_operations.md) - Tensor manipulation for image data

**Related Concepts**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Preprocessing comparison for text vs images
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Feature scaling and normalization techniques
- [Regularization](../../deep-learning-core/reference/regularization.md) - Data augmentation as regularization

**Advanced Topics**
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Image preprocessing for vision transformers
- [Chunking Strategies](../../data-pipeline/reference/chunking_strategies.md) - Processing large images in chunks

**Within This Skill**
- [Convolution Basics](convolution_basics.md) - How CNNs process these images
- [CNN Architectures](cnn_architectures.md) - Input requirements for different architectures
- [MNIST Patterns](mnist_patterns.md) - Complete MNIST preprocessing example
