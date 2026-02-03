# Loss Functions Reference

> Complete guide to loss functions for deep learning.

## Table of Contents
1. [Loss Function Fundamentals](#loss-function-fundamentals)
2. [Classification Losses](#classification-losses)
3. [Regression Losses](#regression-losses)
4. [Advanced Losses](#advanced-losses)
5. [Custom Loss Functions](#custom-loss-functions)
6. [Loss Function Selection Guide](#loss-function-selection-guide)

---

## Loss Function Fundamentals

### What is a Loss Function?

```
Loss Function (Cost Function, Objective Function):
A measure of how wrong the model's predictions are.

Purpose:
1. Quantify prediction error
2. Provide gradient signal for backpropagation
3. Guide the optimization process

Key Properties:
- Lower is better (minimization)
- Must be differentiable (for gradient descent)
- Should align with the actual goal
```

### The Three Pillars Perspective

```
The Three Pillars of Learning:
1. Loss Function - What to optimize
2. Optimizer - How to update weights
3. Learning Rate - How much to update

Loss function choice is CRITICAL:
- Wrong loss = model optimizes wrong objective
- Even perfect optimization of wrong loss fails
```

---

## Classification Losses

### Cross-Entropy Loss (Log Loss)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Binary Cross-Entropy (2 classes)
# For sigmoid output (probability of class 1)
bce_loss = nn.BCELoss()

# With logits (more numerically stable)
bce_with_logits = nn.BCEWithLogitsLoss()

# Example
logits = torch.tensor([0.5, -0.5, 2.0])  # Raw model output
targets = torch.tensor([1.0, 0.0, 1.0])  # Binary labels

loss = bce_with_logits(logits, targets)
print(f"BCE Loss: {loss.item():.4f}")


# Multi-class Cross-Entropy
# For softmax output (probability distribution)
ce_loss = nn.CrossEntropyLoss()

# Example
logits = torch.tensor([[2.0, 1.0, 0.1],   # Batch of 2
                       [0.5, 2.5, 0.3]])
targets = torch.tensor([0, 1])             # Class indices

loss = ce_loss(logits, targets)
print(f"CE Loss: {loss.item():.4f}")
```

### Mathematical Formulation

```
Binary Cross-Entropy:
L = -[y·log(p) + (1-y)·log(1-p)]

Where:
- y = true label (0 or 1)
- p = predicted probability

Multi-class Cross-Entropy:
L = -Σ y_c · log(p_c)

Where:
- y_c = 1 if c is correct class, 0 otherwise
- p_c = predicted probability for class c
```

### Weighted Cross-Entropy (Imbalanced Classes)

```python
# When classes are imbalanced
class_counts = torch.tensor([1000, 100, 50])  # Samples per class
weights = 1.0 / class_counts
weights = weights / weights.sum()  # Normalize

weighted_ce = nn.CrossEntropyLoss(weight=weights)

# Alternative: Inverse frequency
weights = len(train_dataset) / (len(class_counts) * class_counts)
```

### Focal Loss (Hard Examples)

```python
class FocalLoss(nn.Module):
    """
    Focal Loss: Down-weights easy examples, focuses on hard ones

    FL = -α(1-p)^γ · log(p)

    γ (gamma): Focusing parameter
      - γ=0: Same as CE
      - γ=2: Common choice (original paper)

    α (alpha): Class balancing weight
    """
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # Probability of correct class
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
```

### Label Smoothing

```python
class LabelSmoothingCE(nn.Module):
    """
    Label Smoothing: Prevents overconfident predictions

    Instead of [0, 0, 1, 0] (hard labels)
    Use [0.025, 0.025, 0.925, 0.025] (smoothed)

    Benefits:
    - Regularization effect
    - Better calibrated probabilities
    - Prevents overfitting
    """
    def __init__(self, smoothing=0.1, num_classes=10):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        smooth_value = self.smoothing / (self.num_classes - 1)

        # Create smoothed labels
        true_dist = torch.full_like(pred, smooth_value)
        true_dist.scatter_(1, target.unsqueeze(1), confidence)

        return F.kl_div(F.log_softmax(pred, dim=1), true_dist, reduction='batchmean')


# PyTorch built-in (v1.10+)
ce_smooth = nn.CrossEntropyLoss(label_smoothing=0.1)
```

---

## Regression Losses

### Mean Squared Error (L2 Loss)

```python
# MSE Loss
mse_loss = nn.MSELoss()

predictions = torch.tensor([2.5, 0.0, 2.1])
targets = torch.tensor([3.0, -0.5, 2.0])

loss = mse_loss(predictions, targets)
print(f"MSE: {loss.item():.4f}")

# Mathematical:
# MSE = (1/n) Σ (y_pred - y_true)²

# Properties:
# - Penalizes large errors heavily (squared)
# - Differentiable everywhere
# - Sensitive to outliers
```

### Mean Absolute Error (L1 Loss)

```python
# MAE Loss
mae_loss = nn.L1Loss()

loss = mae_loss(predictions, targets)
print(f"MAE: {loss.item():.4f}")

# Mathematical:
# MAE = (1/n) Σ |y_pred - y_true|

# Properties:
# - Linear penalty (more robust to outliers)
# - Not differentiable at 0
# - Constant gradient magnitude
```

### Huber Loss (Smooth L1)

```python
# Huber Loss: Combines MSE and MAE
huber_loss = nn.HuberLoss(delta=1.0)

# Smooth L1 (same as Huber with delta=1)
smooth_l1 = nn.SmoothL1Loss()

# Mathematical:
# L = 0.5 * x² if |x| < δ
# L = δ * (|x| - 0.5δ) otherwise

# Properties:
# - MSE for small errors (smooth gradient)
# - MAE for large errors (robust to outliers)
# - Best of both worlds
```

### Comparison

```python
import matplotlib.pyplot as plt
import numpy as np

errors = np.linspace(-3, 3, 100)

mse = errors ** 2
mae = np.abs(errors)
huber = np.where(np.abs(errors) < 1,
                 0.5 * errors ** 2,
                 np.abs(errors) - 0.5)

plt.figure(figsize=(10, 6))
plt.plot(errors, mse, label='MSE (L2)')
plt.plot(errors, mae, label='MAE (L1)')
plt.plot(errors, huber, label='Huber')
plt.xlabel('Error')
plt.ylabel('Loss')
plt.legend()
plt.title('Regression Loss Comparison')
plt.grid(True)
plt.show()
```

---

## Advanced Losses

### Triplet Loss (Embedding Learning)

```python
class TripletLoss(nn.Module):
    """
    Triplet Loss for learning embeddings

    L = max(0, d(anchor, positive) - d(anchor, negative) + margin)

    Goal: Pull similar items together, push dissimilar apart
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos_dist = F.pairwise_distance(anchor, positive)
        neg_dist = F.pairwise_distance(anchor, negative)
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()

# PyTorch built-in
triplet_loss = nn.TripletMarginLoss(margin=1.0)
```

### Contrastive Loss (Siamese Networks)

```python
class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for similarity learning

    L = (1-y) * D² + y * max(0, margin - D)²

    Where:
    - y = 1 if same class (should be close)
    - y = 0 if different class (should be far)
    - D = distance between embeddings
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        distance = F.pairwise_distance(output1, output2)
        loss = (1 - label) * distance.pow(2) + \
               label * F.relu(self.margin - distance).pow(2)
        return loss.mean()
```

### KL Divergence (Distribution Matching)

```python
# KL Divergence for distribution matching
kl_loss = nn.KLDivLoss(reduction='batchmean')

# Input: log-probabilities, Target: probabilities
log_probs = F.log_softmax(predictions, dim=1)
target_probs = F.softmax(targets, dim=1)

loss = kl_loss(log_probs, target_probs)

# Used in:
# - Knowledge distillation
# - VAE (variational autoencoders)
# - Policy gradient methods
```

### Dice Loss (Segmentation)

```python
class DiceLoss(nn.Module):
    """
    Dice Loss for image segmentation

    Dice = 2|A∩B| / (|A| + |B|)
    Loss = 1 - Dice

    Benefits:
    - Works well with imbalanced classes
    - Commonly used in medical imaging
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / \
               (pred.sum() + target.sum() + self.smooth)

        return 1 - dice
```

---

## Custom Loss Functions

### Creating Custom Losses

```python
# Method 1: Function
def custom_loss(pred, target, weight=0.5):
    mse = F.mse_loss(pred, target)
    mae = F.l1_loss(pred, target)
    return weight * mse + (1 - weight) * mae


# Method 2: Class (for learnable parameters)
class WeightedMSE(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.register_buffer('weights', weights)

    def forward(self, pred, target):
        return (self.weights * (pred - target) ** 2).mean()


# Method 3: Combined losses
class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()

    def forward(self, pred_class, target_class, pred_reg, target_reg):
        loss_ce = self.ce(pred_class, target_class)
        loss_mse = self.mse(pred_reg, target_reg)
        return self.alpha * loss_ce + (1 - self.alpha) * loss_mse
```

### Loss with Regularization

```python
class RegularizedLoss(nn.Module):
    """
    Loss with L1/L2 regularization built in
    """
    def __init__(self, base_loss, model, l1_lambda=0, l2_lambda=0):
        super().__init__()
        self.base_loss = base_loss
        self.model = model
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda

    def forward(self, pred, target):
        loss = self.base_loss(pred, target)

        # L1 regularization
        if self.l1_lambda > 0:
            l1_reg = sum(p.abs().sum() for p in self.model.parameters())
            loss += self.l1_lambda * l1_reg

        # L2 regularization
        if self.l2_lambda > 0:
            l2_reg = sum(p.pow(2).sum() for p in self.model.parameters())
            loss += self.l2_lambda * l2_reg

        return loss
```

---

## Loss Function Selection Guide

### Quick Reference

```
Task                    | Recommended Loss
------------------------|----------------------------------
Binary Classification   | BCEWithLogitsLoss
Multi-class             | CrossEntropyLoss
Imbalanced Classes      | Weighted CE or Focal Loss
Regression              | MSE (or Huber for outliers)
Ordinal Regression      | MSE or Cross-Entropy
Image Segmentation      | Dice + BCE Combined
Object Detection        | Focal Loss + Smooth L1
Embedding Learning      | Triplet Loss or Contrastive
Generation (GAN)        | BCE (discriminator)
VAE                     | Reconstruction + KL Divergence
Knowledge Distillation  | KL Divergence
```

### Decision Tree

```
Classification?
├── Yes
│   ├── Binary? → BCEWithLogitsLoss
│   └── Multi-class?
│       ├── Balanced? → CrossEntropyLoss
│       └── Imbalanced?
│           ├── Slightly → Weighted CE
│           └── Heavily → Focal Loss
└── No (Regression)
    ├── Normal distribution? → MSE
    ├── Outliers present? → Huber
    └── Need robustness? → MAE
```

### Common Mistakes

```python
# WRONG: Using softmax before CrossEntropyLoss
# CrossEntropyLoss applies softmax internally!
output = F.softmax(logits, dim=1)  # Don't do this!
loss = nn.CrossEntropyLoss()(output, targets)

# CORRECT
loss = nn.CrossEntropyLoss()(logits, targets)


# WRONG: Using sigmoid before BCELoss
# Use BCEWithLogitsLoss instead for numerical stability
probs = torch.sigmoid(logits)  # Numerically unstable
loss = nn.BCELoss()(probs, targets)

# CORRECT
loss = nn.BCEWithLogitsLoss()(logits, targets)
```

---

## See Also

**Prerequisites**
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Evaluation metrics (accuracy, precision, recall, F1) that complement loss functions; understanding the difference between optimization target and evaluation target
- [Regression Models](../../ml-fundamentals/reference/regression_models.md) - MSE and MAE in the context of linear regression; closed-form solutions vs gradient-based optimization

**Related Concepts**
- [Optimization](./optimization.md) - Optimizers (Adam, SGD, AdamW) that minimize loss functions; learning rate scheduling
- [Regularization](./regularization.md) - L1/L2 regularization terms added to loss functions; weight decay implementation
- [Training Fundamentals](./training_fundamentals.md) - Complete training pipeline integrating loss, optimizer, and data loading

**Advanced Topics**
- [Debugging Tips](../../pytorch-mastery/reference/debugging_tips.md) - Diagnosing NaN/Inf loss values, loss not decreasing, and gradient issues
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Triplet loss and contrastive loss for learning embeddings in retrieval systems
