# MNIST Patterns Reference

> Complete patterns for working with MNIST, the "Hello World" of deep learning.

## Table of Contents
1. [MNIST Overview](#mnist-overview)
2. [Data Loading Patterns](#data-loading-patterns)
3. [Model Architectures](#model-architectures)
4. [Training Patterns](#training-patterns)
5. [Evaluation and Visualization](#evaluation-and-visualization)
6. [Common Issues and Solutions](#common-issues-and-solutions)

---

## MNIST Overview

### Dataset Characteristics

```
MNIST (Modified National Institute of Standards and Technology)

Images: 70,000 total
  - Training: 60,000
  - Test: 10,000

Format:
  - Size: 28×28 pixels
  - Channels: 1 (grayscale)
  - Values: 0-255 (uint8)

Classes: 10 (digits 0-9)
  - Balanced distribution (~6,000 per class in training)

Why MNIST?
  - Small enough for quick experiments
  - Complex enough to require real learning
  - Standard benchmark for comparison
  - Great for learning CNN fundamentals
```

---

## Data Loading Patterns

### Basic Loading

```python
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Standard MNIST transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Load datasets
train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=1000,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)
```

### With Data Augmentation

```python
train_transform = transforms.Compose([
    # Augmentation for training
    transforms.RandomAffine(
        degrees=10,           # Random rotation ±10°
        translate=(0.1, 0.1), # Random translation 10%
        scale=(0.9, 1.1),     # Random scale 90-110%
    ),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_transform = transforms.Compose([
    # No augmentation for testing
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
```

### Validation Split

```python
from torch.utils.data import random_split

# Split training data into train/val
full_train = datasets.MNIST(root='./data', train=True, transform=transform)

train_size = int(0.9 * len(full_train))  # 54,000
val_size = len(full_train) - train_size   # 6,000

train_dataset, val_dataset = random_split(
    full_train,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)  # Reproducible split
)
```

---

## Model Architectures

### Simple MLP (Baseline)

```python
class MLP(nn.Module):
    """
    Simple Multi-Layer Perceptron
    Expected accuracy: ~97-98%
    """
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.layers(x)
```

### LeNet-5 Style CNN

```python
class LeNet(nn.Module):
    """
    Classic LeNet-5 inspired architecture
    Expected accuracy: ~99%
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        # Input: (B, 1, 28, 28)
        x = self.pool(F.relu(self.conv1(x)))  # (B, 6, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))  # (B, 16, 5, 5)
        x = x.view(-1, 16 * 5 * 5)            # Flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```

### Modern CNN

```python
class ModernMNIST(nn.Module):
    """
    Modern CNN with BatchNorm and Dropout
    Expected accuracy: ~99.4%+
    """
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

---

## Training Patterns

### Basic Training Loop

```python
import torch.optim as optim

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ModernMNIST().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100. * correct / total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100. * correct / total
```

### Training with Scheduler

```python
# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=3,
    verbose=True
)

# Training loop
num_epochs = 20
best_acc = 0

for epoch in range(num_epochs):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = validate(model, val_loader, criterion, device)

    scheduler.step(val_loss)

    print(f'Epoch {epoch+1}/{num_epochs}')
    print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
    print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), 'best_mnist_model.pth')
        print(f'Saved best model with accuracy: {val_acc:.2f}%')
```

---

## Evaluation and Visualization

### Confusion Matrix

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

def get_predictions(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)

# Get predictions
preds, labels = get_predictions(model, test_loader, device)

# Confusion matrix
cm = confusion_matrix(labels, preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('MNIST Confusion Matrix')
plt.show()

# Classification report
print(classification_report(labels, preds, digits=4))
```

### Visualize Predictions

```python
def show_predictions(model, loader, device, num_images=16):
    model.eval()
    images, labels = next(iter(loader))
    images = images[:num_images]
    labels = labels[:num_images]

    with torch.no_grad():
        outputs = model(images.to(device))
        _, preds = outputs.max(1)

    preds = preds.cpu()

    # Denormalize for display
    images = images * 0.3081 + 0.1307

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for idx, ax in enumerate(axes.flat):
        ax.imshow(images[idx].squeeze(), cmap='gray')
        color = 'green' if preds[idx] == labels[idx] else 'red'
        ax.set_title(f'Pred: {preds[idx].item()}, True: {labels[idx].item()}',
                    color=color)
        ax.axis('off')
    plt.tight_layout()
    plt.show()
```

### Visualize Errors

```python
def show_errors(model, loader, device, num_errors=16):
    """Show misclassified examples"""
    model.eval()
    errors = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            _, preds = outputs.max(1)
            preds = preds.cpu()

            # Find misclassified
            mask = preds != labels
            for i in mask.nonzero().flatten():
                errors.append((images[i], labels[i], preds[i]))
                if len(errors) >= num_errors:
                    break
            if len(errors) >= num_errors:
                break

    # Display errors
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for idx, ax in enumerate(axes.flat):
        if idx < len(errors):
            img, true, pred = errors[idx]
            img = img * 0.3081 + 0.1307
            ax.imshow(img.squeeze(), cmap='gray')
            ax.set_title(f'True: {true.item()}, Pred: {pred.item()}', color='red')
        ax.axis('off')
    plt.suptitle('Misclassified Examples')
    plt.tight_layout()
    plt.show()
```

### Visualize Feature Maps

```python
def visualize_feature_maps(model, image, layer_name='conv1'):
    """Visualize what the CNN sees"""
    model.eval()

    # Hook to capture activations
    activations = {}
    def hook(name):
        def fn(module, input, output):
            activations[name] = output.detach()
        return fn

    # Register hook
    for name, layer in model.named_modules():
        if name == layer_name:
            layer.register_forward_hook(hook(name))

    # Forward pass
    with torch.no_grad():
        _ = model(image.unsqueeze(0).to(device))

    # Get activations
    act = activations[layer_name].cpu().squeeze()

    # Plot
    num_filters = min(act.shape[0], 16)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for idx, ax in enumerate(axes.flat):
        if idx < num_filters:
            ax.imshow(act[idx], cmap='viridis')
        ax.axis('off')
    plt.suptitle(f'Feature Maps: {layer_name}')
    plt.tight_layout()
    plt.show()
```

---

## Common Issues and Solutions

### Issue 1: Low Accuracy (~90%)

```python
# Problem: Model not learning well

# Solutions:
# 1. Add BatchNorm
self.bn = nn.BatchNorm2d(num_features)

# 2. Use better optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Instead of SGD

# 3. Add more capacity (channels)
nn.Conv2d(1, 32, ...)  # Instead of 6 channels

# 4. Use dropout properly
nn.Dropout(0.5)  # In FC layers, not conv layers
```

### Issue 2: Overfitting (Train >> Val accuracy)

```python
# Problem: Gap between train and val accuracy

# Solutions:
# 1. Add regularization
nn.Dropout(0.5)  # After FC layers
weight_decay = 1e-4  # In optimizer

# 2. Data augmentation
transforms.RandomAffine(degrees=10, translate=(0.1, 0.1))

# 3. Early stopping
if val_loss > best_val_loss:
    patience_counter += 1
    if patience_counter >= patience:
        break

# 4. Reduce model capacity
# Use fewer layers/channels
```

### Issue 3: Training Too Slow

```python
# Problem: Training takes too long

# Solutions:
# 1. Use GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. Increase batch size
batch_size = 128  # Or 256

# 3. Use num_workers
DataLoader(..., num_workers=4, pin_memory=True)

# 4. Mixed precision training
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
with autocast():
    outputs = model(images)
```

### Issue 4: NaN Loss

```python
# Problem: Loss becomes NaN

# Solutions:
# 1. Lower learning rate
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# 2. Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 3. Check for numerical issues
# Make sure inputs are normalized
# Avoid log(0) or division by zero
```

---

## Expected Performance Benchmarks

```
Architecture         | Params  | Test Accuracy | Training Time*
---------------------|---------|---------------|---------------
MLP (2 hidden)       | ~400K   | 97-98%        | ~2 min
LeNet-5              | ~60K    | 99.0%         | ~3 min
Modern CNN           | ~300K   | 99.4%         | ~5 min
With augmentation    | ~300K   | 99.5%+        | ~10 min

* On modern GPU (RTX 3080), 20 epochs
```

---

## See Also

**Prerequisites**
- [Classification Basics](../../ml-fundamentals/reference/classification_basics.md) - Multi-class classification fundamentals
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Accuracy, confusion matrix, classification report
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Deep learning training concepts

**Related Concepts**
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - CrossEntropyLoss for classification
- [Classification NN](../../deep-learning-core/reference/classification_nn.md) - Neural network classification patterns
- [Code Templates](../../pytorch-mastery/reference/code_templates.md) - Reusable PyTorch training patterns
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Training loop best practices

**Advanced Topics**
- [Sequence Classification](../../sequence-models/reference/sequence_classification.md) - Classification with sequential data
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Transformer-based classification

**Within This Skill**
- [Image Preprocessing](image_preprocessing.md) - General image preprocessing
- [CNN Architectures](cnn_architectures.md) - More CNN architectures
- [Convolution Basics](convolution_basics.md) - Understanding convolutions
