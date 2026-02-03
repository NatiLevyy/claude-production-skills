# Regularization Reference

> Complete guide to preventing overfitting in deep learning.

## Table of Contents
1. [Regularization Fundamentals](#regularization-fundamentals)
2. [Weight Regularization](#weight-regularization)
3. [Dropout](#dropout)
4. [Batch Normalization](#batch-normalization)
5. [Data Augmentation](#data-augmentation)
6. [Early Stopping](#early-stopping)
7. [Advanced Techniques](#advanced-techniques)

---

## Regularization Fundamentals

### What is Overfitting?

```
Overfitting: Model memorizes training data instead of learning patterns

Symptoms:
- Training loss very low
- Validation loss high (or increasing)
- Large gap between train/val performance
- Perfect training accuracy but poor test accuracy

Causes:
- Model too complex for data
- Not enough training data
- Training too long
- No regularization
```

### The Bias-Variance Tradeoff

```
High Bias (Underfitting):
- Model too simple
- Can't capture patterns
- High error on both train and test

High Variance (Overfitting):
- Model too complex
- Memorizes noise
- Low train error, high test error

Goal: Balance bias and variance

Regularization reduces variance (prevents overfitting)
at slight cost of increased bias
```

---

## Weight Regularization

### L2 Regularization (Weight Decay)

```python
import torch
import torch.nn as nn

# Method 1: In optimizer (most common)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4  # L2 regularization strength
)

# Method 2: Manual in loss
def l2_regularized_loss(model, loss, lambda_l2=1e-4):
    l2_reg = sum(p.pow(2).sum() for p in model.parameters())
    return loss + lambda_l2 * l2_reg

# Mathematical:
# Loss_total = Loss_original + λ * Σ w²
#
# Effect: Pushes weights toward zero
# Prevents any single weight from becoming too large
```

### L1 Regularization (Lasso)

```python
# L1 promotes sparsity (some weights become exactly zero)
def l1_regularized_loss(model, loss, lambda_l1=1e-5):
    l1_reg = sum(p.abs().sum() for p in model.parameters())
    return loss + lambda_l1 * l1_reg

# Mathematical:
# Loss_total = Loss_original + λ * Σ |w|
#
# Effect: Creates sparse models (feature selection)
# Useful when you want interpretability
```

### Elastic Net (L1 + L2)

```python
def elastic_net_loss(model, loss, lambda_l1=1e-5, lambda_l2=1e-4):
    l1_reg = sum(p.abs().sum() for p in model.parameters())
    l2_reg = sum(p.pow(2).sum() for p in model.parameters())
    return loss + lambda_l1 * l1_reg + lambda_l2 * l2_reg
```

### Weight Decay vs L2 Regularization

```python
# For SGD: Weight decay = L2 regularization (equivalent)

# For Adam/AdamW: They differ!
# Adam with weight_decay: Applies L2 to gradient
# AdamW: Decoupled weight decay (better generalization)

# Always use AdamW for transformers/modern architectures
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)
```

---

## Dropout

### Basic Dropout

```python
# Randomly zeros elements during training
# Forces network to be robust

class ModelWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.dropout1 = nn.Dropout(p=0.5)  # 50% dropout
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(p=0.3)  # 30% dropout
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)  # Applied during training only
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

# CRITICAL: Set model.eval() during inference!
model.eval()  # Disables dropout
with torch.no_grad():
    predictions = model(test_data)
```

### Dropout2d (Spatial Dropout)

```python
# For CNNs: Drop entire feature maps instead of individual pixels
# Preserves spatial structure

class CNNWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.dropout2d = nn.Dropout2d(p=0.25)  # Drop feature maps
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 7 * 7, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.dropout2d(x)  # Drops entire channels
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
```

### DropConnect

```python
# Drop weights instead of activations
class DropConnect(nn.Module):
    def __init__(self, in_features, out_features, p=0.5):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.p = p

    def forward(self, x):
        if self.training:
            mask = torch.bernoulli(
                torch.ones_like(self.fc.weight) * (1 - self.p)
            )
            weight = self.fc.weight * mask / (1 - self.p)
            return F.linear(x, weight, self.fc.bias)
        return self.fc(x)
```

### Dropout Guidelines

```
Layer Type          | Typical Dropout Rate
--------------------|----------------------
After FC layers     | 0.5
After Conv layers   | 0.2 - 0.3 (Dropout2d)
After Embedding     | 0.1 - 0.2
Attention           | 0.1
Small dataset       | Higher (0.5 - 0.7)
Large dataset       | Lower (0.1 - 0.3)
```

---

## Batch Normalization

### How BatchNorm Works

```python
# Normalizes activations to zero mean, unit variance
# Also provides regularization effect

class ModelWithBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.bn1 = nn.BatchNorm1d(256)  # After FC
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)  # Normalize
        x = F.relu(x)    # Activation after BN
        x = self.fc2(x)
        return x

# For CNNs
self.conv1 = nn.Conv2d(3, 32, 3)
self.bn1 = nn.BatchNorm2d(32)  # Channels, not features
```

### BatchNorm Mathematics

```
For each mini-batch:
1. μ = mean(x) across batch
2. σ² = var(x) across batch
3. x_norm = (x - μ) / √(σ² + ε)
4. output = γ * x_norm + β

Where:
- γ, β are learnable parameters
- ε is small constant for numerical stability

During inference:
- Uses running mean/var computed during training
- No batch statistics needed
```

### Layer Normalization (Alternative)

```python
# Normalizes across features instead of batch
# Better for NLP and variable batch sizes

self.ln = nn.LayerNorm(hidden_size)

# Used in Transformers
class TransformerBlock(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=8)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Linear(hidden_size, hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))  # Pre-norm
        x = x + self.ffn(self.ln2(x))
        return x
```

---

## Data Augmentation

### Image Augmentation

```python
from torchvision import transforms

train_transform = transforms.Compose([
    # Geometric
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),

    # Color
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    ),

    # Standard
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225]),

    # Cutout/Erasing
    transforms.RandomErasing(p=0.2),
])

# No augmentation for validation!
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225]),
])
```

### MixUp and CutMix

```python
def mixup(images, labels, alpha=0.2):
    """
    MixUp: Blend two images and their labels
    """
    lam = np.random.beta(alpha, alpha)
    batch_size = images.size(0)
    index = torch.randperm(batch_size)

    mixed_images = lam * images + (1 - lam) * images[index]
    labels_a, labels_b = labels, labels[index]

    return mixed_images, labels_a, labels_b, lam

# In training loop
mixed_images, labels_a, labels_b, lam = mixup(images, labels)
outputs = model(mixed_images)
loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
```

### Text Augmentation

```python
# Simple text augmentation techniques

def random_deletion(words, p=0.1):
    """Randomly delete words"""
    return [w for w in words if random.random() > p]

def random_swap(words, n=1):
    """Randomly swap word positions"""
    words = words.copy()
    for _ in range(n):
        if len(words) >= 2:
            i, j = random.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
    return words

# Back-translation (more sophisticated)
# Translate to another language and back
```

---

## Early Stopping

### Basic Early Stopping

```python
class EarlyStopping:
    """
    Stop training when validation loss stops improving
    """
    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

        return self.early_stop

# Usage
early_stopping = EarlyStopping(patience=10)

for epoch in range(max_epochs):
    train_loss = train_one_epoch(model, train_loader)
    val_loss = validate(model, val_loader)

    if early_stopping(val_loss):
        print(f"Early stopping at epoch {epoch}")
        break
```

### With Model Saving

```python
class EarlyStoppingWithCheckpoint:
    def __init__(self, patience=7, path='checkpoint.pt'):
        self.patience = patience
        self.path = path
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            # Save best model
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

# Load best model after training
model.load_state_dict(torch.load('checkpoint.pt'))
```

---

## Advanced Techniques

### Label Smoothing

```python
# Prevent overconfident predictions
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# Manual implementation
class LabelSmoothingLoss(nn.Module):
    def __init__(self, num_classes, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        smooth_value = self.smoothing / (self.num_classes - 1)

        true_dist = torch.full_like(pred, smooth_value)
        true_dist.scatter_(1, target.unsqueeze(1), confidence)

        return F.kl_div(F.log_softmax(pred, dim=1), true_dist, reduction='batchmean')
```

### Stochastic Depth (DropPath)

```python
# Randomly skip layers during training (for ResNets)
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0:
            return x

        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, device=x.device)
        random_tensor.floor_()

        return x.div(keep_prob) * random_tensor
```

### Weight Noise

```python
# Add noise to weights during training
class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma=0.1):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.sigma = sigma

    def forward(self, x):
        if self.training:
            noise = torch.randn_like(self.fc.weight) * self.sigma
            weight = self.fc.weight + noise
            return F.linear(x, weight, self.fc.bias)
        return self.fc(x)
```

### Regularization Comparison

```
Technique           | Effect                    | When to Use
--------------------|---------------------------|------------------------
L2 Regularization   | Shrinks all weights       | Default, always useful
L1 Regularization   | Creates sparse weights    | Feature selection
Dropout             | Ensemble effect           | FC layers, large models
BatchNorm           | Stabilizes + regularizes  | Almost always
Data Augmentation   | More training data        | Always (for images)
Early Stopping      | Prevents overtraining     | Always monitor
Label Smoothing     | Prevents overconfidence   | Classification tasks
```

---

## See Also

**Prerequisites**
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Train/validation/test splits for detecting overfitting; cross-validation strategies
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Feature selection as an alternative to L1 regularization; when to reduce features vs regularize

**Related Concepts**
- [Optimization](./optimization.md) - Weight decay implementation in Adam vs AdamW; decoupled weight decay
- [Loss Functions](./loss_functions.md) - L1/L2 penalty terms in loss; label smoothing as regularization
- [Training Fundamentals](./training_fundamentals.md) - Early stopping and learning rate scheduling as implicit regularization

**Advanced Topics**
- [Transfer Learning](../../cnn-vision/reference/transfer_learning.md) - Fine-tuning pretrained models as a form of regularization; frozen layers and gradual unfreezing
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Dropout in attention layers; layer-wise learning rate decay as regularization
- [Image Preprocessing](../../cnn-vision/reference/image_preprocessing.md) - Data augmentation (MixUp, CutMix, RandAugment) as regularization for vision models
