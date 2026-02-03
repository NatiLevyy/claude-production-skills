# PyTorch Essentials - Training Patterns & Best Practices
<!-- Source: pytorch_essentials.md - Hebrew University Course Material -->
<!-- Hebrew content preserved with comments for context -->

<!-- Hebrew: מדריך מעשי ליסודות PyTorch: טנסורים, לולאת אימון, ושכבות -->
A practical guide to PyTorch fundamentals: tensors, training loops, and layers.

## Table of Contents

1. [Core Tensor Operations](#1-core-tensor-operations)
2. [The Training Loop](#2-the-training-loop)
3. [Loss Functions](#3-loss-functions)
4. [Model Architecture (nn.Module)](#4-model-architecture-nnmodule)
5. [Debugging Tips](#5-debugging-tips)
6. [Toy Model vs LLM (Same Pattern!)](#6-toy-model-vs-llm-same-pattern)
7. [Quick Checklist](#quick-checklist)
8. [Custom Dataset Classes](#7-custom-dataset-classes)
9. [Simple Training Without DataLoader](#8-simple-training-without-dataloader)
10. [model_accuracy Function (Best Practice)](#9-model_accuracy-function-best-practice)

---

## 1. Core Tensor Operations

### Multiplication Types (CRITICAL!)

```
Problem: How to multiply tensors?
<!-- Hebrew: כיצד לבצע כפל בין טנסורים? -->
├─ Element-wise (element-by-element) -> operator `*`
└─ Matrix multiplication (linear algebra) -> operator `@`
```

```python
# Element-wise: requires SAME shape
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([2.0, 2.0, 2.0])
c = a * b  # tensor([2., 4., 6.])

# Matrix multiplication: inner dimensions must match
M1 = torch.randn(2, 3)  # 2x3
M2 = torch.randn(3, 2)  # 3x2
result = M1 @ M2        # 2x2 (Linear layers use this!)
```

### Data Types (Float vs Int)

| Use Case | Type | Why |
|----------|------|-----|
| Weights/Bias (learnable) | `float32` | Must be continuous for gradients |
| Labels/Classes | `int64` / `long` | Discrete indices |

```python
# Weights - MUST be float!
w = torch.tensor([1.0, 2.0], requires_grad=True)

# Labels - can be int
labels = torch.tensor([0, 1, 2])  # Class indices
```

### Reduction with `dim` (CRITICAL!)

```python
# Shape: [2 students, 3 assignments]
grades = torch.tensor([[80, 90, 70],   # Student 0
                       [85, 75, 95]])  # Student 1

# dim=1 (horizontal) -> average per student
per_student = grades.mean(dim=1)  # tensor([80., 85.])

# dim=0 (vertical) -> average per assignment
per_assignment = grades.mean(dim=0)  # tensor([82.5, 82.5, 82.5])

# No dim -> average of EVERYTHING (usually wrong!)
total = grades.mean()  # tensor(82.5)
```

### Advanced Selection

**Argmax (Find Winner):**
```python
# Logits from classifier: [batch_size, num_classes]
logits = torch.tensor([[0.1, 0.8, 0.1],   # Class 1 wins
                       [0.3, 0.2, 0.5]])  # Class 2 wins

predictions = torch.argmax(logits, dim=1)  # tensor([1, 2])
```

**Gather (Custom Selection per Row):**
```python
# Expert-level: select specific index from each row
data = torch.tensor([[10, 20, 30],
                     [40, 50, 60],
                     [70, 80, 90]])

# "Shopping list": row 0->idx 2, row 1->idx 0, row 2->idx 1
indices = torch.tensor([[2], [0], [1]])
result = torch.gather(data, dim=1, index=indices)
# tensor([[30], [40], [80]])
```

### Troubleshooting

**Problem:** Runtime errors
- **Cause:** Shape mismatch (90% of cases!)
- **Fix:** Print `tensor.shape` before every operation

**Problem:** Model not learning (weights don't change)
- **Cause:** Using integers instead of floats
- **Fix:** Ensure `dtype=torch.float32` for parameters

---

## 2. The Training Loop

### The "Three Line Mantra" (Professional Pattern)

```python
# EVERY training iteration:
optimizer.zero_grad()  # 1. Clear old gradients
loss.backward()        # 2. Compute new gradients
optimizer.step()       # 3. Update weights
```

### Complete Training Loop

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Setup
model = MyModel()
loss_fn = nn.MSELoss()  # or nn.CrossEntropyLoss() for classification
optimizer = optim.Adam(model.parameters(), lr=0.01)  # MUST pass model.parameters()!

# Training loop
for epoch in range(num_epochs):
    for x_batch, y_batch in dataloader:
        # Forward pass
        y_pred = model(x_batch)
        loss = loss_fn(y_pred, y_batch)

        # Backward pass (The Three Line Mantra)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
```

### Manual vs Professional

| Aspect | Manual | Professional |
|--------|--------|--------------|
| Update | `w -= lr * w.grad` | `optimizer.step()` |
| Zero grad | `w.grad.zero_()` | `optimizer.zero_grad()` |
| Use case | Learning/debugging | Production |

### requires_grad Context

```python
# Manual update MUST be outside gradient tracking!
with torch.no_grad():
    w -= learning_rate * w.grad
```

### Critical Pitfalls

**Forgetting `zero_grad()`:**
PyTorch **accumulates** gradients by default. Without zeroing, steps become wrong!

**Wrong optimizer initialization:**
```python
# WRONG - optimizer doesn't know what to update!
optimizer = optim.Adam(lr=0.01)

# CORRECT - pass model parameters
optimizer = optim.Adam(model.parameters(), lr=0.01)
```

---

## 3. Loss Functions

### Selection Guide

| Task | Loss Function | Notes |
|------|---------------|-------|
| **Regression** (predict number) | `nn.MSELoss()` | Squared distance |
| **Binary Classification** | `nn.BCEWithLogitsLoss()` | Includes Sigmoid |
| **Multi-class Classification** | `nn.CrossEntropyLoss()` | Includes Softmax, used in LLMs |

```python
# Regression
loss_fn = nn.MSELoss()
loss = loss_fn(predictions, targets)  # Both floats

# Classification (LLMs, image classification)
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(logits, labels)  # logits: [B, Classes], labels: [B] (int)
```

---

## 4. Model Architecture (nn.Module)

### Layer Selection

```
Problem: Which layer to choose?
<!-- Hebrew: איזו שכבה לבחור? -->
├─ Linear transformation -> nn.Linear
├─ Non-linearity (modern) -> nn.GELU (smooth, for Transformers)
├─ Non-linearity (classic) -> nn.ReLU (simple, for CNNs)
├─ Probabilities -> nn.Softmax(dim=-1)
├─ Word embeddings -> nn.Embedding
├─ Training stability -> nn.LayerNorm
└─ Prevent overfitting -> nn.Dropout
```

### Basic Model Template

```python
class MyModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()  # ALWAYS call this first!

        # Define layers
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()  # Modern activation
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # Connect layers
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x

# Usage
model = MyModel(10, 64, 2)
output = model(input_tensor)  # Calls forward() automatically
```

### Layer Nuances

**Softmax Dimension:**
```python
# ALWAYS use dim=-1 (last dimension = classes)
softmax = nn.Softmax(dim=-1)
probs = softmax(logits)  # Sums to 1 along class dimension
```

**Embedding Flow (NLP):**
```python
# Input: [Batch, Sequence] of integer IDs
# Output: [Batch, Sequence, Embedding_Dim]
embedding = nn.Embedding(vocab_size=10000, embedding_dim=256)
token_ids = torch.tensor([[1, 5, 3], [2, 4, 6]])  # [2, 3]
vectors = embedding(token_ids)  # [2, 3, 256]
```

### Activation Functions Reference (Course Overview)

<!-- Hebrew: פונקציות האקטיבציה הן הלב של הרשתות - הן מוסיפות את ה-non-linearity שמאפשרת לרשת ללמוד patterns מורכבים! -->
Activation functions are the heart of networks - they add the **non-linearity** that allows the network to learn complex patterns!

```python
import torch
import torch.nn as nn

# All available in PyTorch:
functions = {
    'ReLU': nn.ReLU(),           # f(x) = max(0, x)
    'Sigmoid': nn.Sigmoid(),     # f(x) = 1 / (1 + e^-x)
    'Tanh': nn.Tanh(),           # f(x) = (e^x - e^-x) / (e^x + e^-x)
    'LeakyReLU': nn.LeakyReLU(), # f(x) = x if x>0, else 0.01x
    'GELU': nn.GELU(),           # f(x) = x * Phi(x)  [smooth]
    'Softmax': nn.Softmax(dim=0),# For probability distributions
}
```

**Visual Comparison:**
```
ReLU:           Sigmoid:        Tanh:           LeakyReLU:      GELU:
    |    /          |   ___          |  ____          |    /          |    /
    |   /           |  /             | /              |   /           |   /
----+--/----    ----+-/----     ----+/----      ----+--/----    ----+------
    | /             |/               |               -+-/            | /
    |/              |               /|             --+/              |/
   at x=0       0 to 1          -1 to 1        negative slope    smooth
```

### When to Use Each Activation

| Activation | Use Case | Pros | Cons |
|------------|----------|------|------|
| **ReLU** | Hidden layers (CNNs, MLPs) | Fast, reduces vanishing gradient | "Dead neurons" (always 0) |
| **LeakyReLU** | When ReLU has dead neurons | No dead neurons | Slightly slower |
| **GELU** | Transformers, modern LLMs | Smooth, state-of-the-art | Computationally heavier |
| **Sigmoid** | Binary output (0-1) | Probability interpretation | Vanishing gradient! |
| **Tanh** | RNNs, bounded output (-1 to 1) | Zero-centered | Vanishing gradient |
| **Softmax** | Multi-class output layer | Probabilities sum to 1 | Only for output! |

### Critical Decision Flow

```
Problem: Choosing Activation Function
|
├─ Hidden Layers (Internal)?
|   ├─ CNN/MLP -> ReLU (default) or LeakyReLU
|   ├─ Transformer -> GELU
|   └─ RNN -> Tanh (built-in)
|
└─ Output Layer?
    ├─ Binary Classification -> Sigmoid (with BCELoss)
    ├─ Multi-Class Classification -> Softmax (or none with CrossEntropyLoss!)
    ├─ Regression -> None (linear output)
    └─ Bounded Regression [0,1] -> Sigmoid
```

### Critical Pitfalls

**1. Missing Activation = Single Linear Layer!**
```python
# WRONG - No non-linearity!
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.Linear(64, 32),  # This is mathematically equivalent to ONE linear layer!
    nn.Linear(32, 1)
)

# CORRECT
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),          # Non-linearity enables complex patterns!
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)
```

**2. Sigmoid/Tanh + Many Layers = Vanishing Gradient**
```python
# BAD for deep networks
model = nn.Sequential(
    nn.Linear(784, 256), nn.Sigmoid(),  # Gradient shrinks!
    nn.Linear(256, 128), nn.Sigmoid(),  # Even smaller!
    nn.Linear(128, 64), nn.Sigmoid(),   # Almost zero!
    nn.Linear(64, 10)
)

# GOOD - ReLU preserves gradients
model = nn.Sequential(
    nn.Linear(784, 256), nn.ReLU(),
    nn.Linear(256, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 10)
)
```

**3. Double Softmax/Sigmoid!**
```python
# WRONG - CrossEntropyLoss includes Softmax!
model = nn.Sequential(
    nn.Linear(64, 10),
    nn.Softmax(dim=1)  # Already in CrossEntropyLoss!
)
loss = nn.CrossEntropyLoss()(model(x), y)  # Double softmax!

# CORRECT - Let loss handle it
model = nn.Sequential(
    nn.Linear(64, 10)
    # No Softmax here!
)
loss = nn.CrossEntropyLoss()(model(x), y)

# For inference, apply softmax manually:
probs = torch.softmax(model(x), dim=1)
```

**4. Wrong Dimension for Softmax**
```python
# WRONG - dim=0 sums over batch!
nn.Softmax(dim=0)(x)  # Probabilities across samples, not classes!

# CORRECT - dim=1 for class probabilities
nn.Softmax(dim=1)(x)  # Each sample sums to 1
```

### Activation Visualization Code (from Course)

```python
import torch
import matplotlib.pyplot as plt

x = torch.linspace(-10, 10, 1000)

def plot_activation(func, title):
    y = func(x)
    plt.figure(figsize=(6, 4))
    plt.plot(x.numpy(), y.numpy())
    plt.title(title)
    plt.grid(True)
    plt.xlabel('Input')
    plt.ylabel('Output')
    plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    plt.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    plt.show()

# Visualize all:
for name, func in [('ReLU', torch.nn.ReLU()),
                   ('Sigmoid', torch.nn.Sigmoid()),
                   ('Tanh', torch.nn.Tanh()),
                   ('LeakyReLU', torch.nn.LeakyReLU()),
                   ('GELU', torch.nn.GELU())]:
    plot_activation(func, name)
```

### Quick Reference Table

| Layer Type | Recommended Activation | Loss Function |
|------------|----------------------|---------------|
| Hidden (CNN) | ReLU | - |
| Hidden (Transformer) | GELU | - |
| Hidden (RNN) | Tanh (built-in) | - |
| Output (Binary) | Sigmoid or None | BCELoss or BCEWithLogitsLoss |
| Output (Multi-class) | None! | CrossEntropyLoss |
| Output (Regression) | None | MSELoss |
| Output (Bounded [0,1]) | Sigmoid | MSELoss |

### Dropout Warning

```python
# Training: Dropout is ACTIVE
model.train()
output = model(x)  # Random neurons zeroed

# Evaluation: Dropout is OFF
model.eval()
output = model(x)  # All neurons active (deterministic)
```

### Critical Pitfalls (Layers)

**Missing non-linearity:**
Stacking `nn.Linear` layers without activation = single linear layer!

**Dropout in inference:**
If you don't call `model.eval()`, predictions will be random/noisy!

---

## 5. Debugging Tips

### Shape Debugging (The #1 Tool)

```python
# Print shapes BEFORE the failing operation
print(f"x shape: {x.shape}")
print(f"weight shape: {w.shape}")
result = x @ w  # Now you know why it fails!
```

### Gradient Flow Debugging (`grad_fn`)

```python
# Every tensor from an operation has grad_fn
loss = (pred - target) ** 2
print(loss.grad_fn)  # <PowBackward0 ...>

# Leaf tensors (created manually) have None
w = torch.tensor([1.0], requires_grad=True)
print(w.grad_fn)  # None

# If loss.grad_fn is None, backward() won't work!
# Check if you accidentally used .item() or created a new tensor
```

### Common Error Patterns

| Error | Cause | Fix |
|-------|-------|-----|
| Shape mismatch | Wrong dimensions | Print shapes |
| No gradients | `requires_grad=False` | Set to `True` |
| Gradients accumulate | Missing `zero_grad()` | Add before backward |
| NaN values | Learning rate too high | Lower LR |

---

## 6. Toy Model vs LLM (Same Pattern!)

| Component | Toy (Regression) | LLM (Llama/GPT) |
|-----------|------------------|-----------------|
| Architecture | Single Linear | Stack of Transformers |
| Matrix Size | 1x1 | 4096 x 14336 |
| **Training Loop** | **Same!** | **Same!** |
| Loss | MSE | CrossEntropy |

**The training loop is UNIVERSAL:**
1. Forward pass
2. Compute loss
3. `zero_grad()`
4. `backward()`
5. `step()`

---

## Quick Checklist

### Tensor Setup
- [ ] Use `float32` for learnable parameters
- [ ] Set `requires_grad=True` for weights
- [ ] Check `.shape` before operations
- [ ] Use `@` for matrix multiplication, `*` for element-wise

### Training Loop
- [ ] Create optimizer with `model.parameters()`
- [ ] Call `optimizer.zero_grad()` every iteration
- [ ] Call `loss.backward()` for gradients
- [ ] Call `optimizer.step()` to update

### Model Architecture
- [ ] Inherit from `nn.Module`
- [ ] Call `super().__init__()` first
- [ ] Add non-linearity between Linear layers
- [ ] Call `model.eval()` before inference

### Loss Selection
- [ ] Regression -> `MSELoss`
- [ ] Classification -> `CrossEntropyLoss`

---

## 7. Custom Dataset Classes

### Random Access Dataset (Most Common)

```python
import torch
from torch.utils.data import Dataset, DataLoader, random_split

class MyDataset(torch.utils.data.Dataset):
    """
    Standard Dataset - supports random access via indices.
    Use for: tabular data, images, any data that fits in memory.
    """
    def __init__(self, n):
        self.n = n
        # Load/prepare data here (called once!)

    def __len__(self):                # REQUIRED
        return self.n

    def __getitem__(self, idx):       # REQUIRED - random access
        # Return (features, label) tuple
        # Can apply transforms here
        return idx, idx ** 2

# Usage:
dataset = MyDataset(100)
print(f"Length: {len(dataset)}")
print(f"Sample: {dataset[0]}")
```

### Sequential Access Dataset (Streaming/Large Data)

```python
class StreamingDataset(torch.utils.data.IterableDataset):
    """
    IterableDataset - yields samples one at a time.
    Use for: huge files, streaming data, data that doesn't fit in memory.

    Warning: Cannot use random indexing!
    Warning: shuffle=True in DataLoader may not work as expected!
    """
    def __init__(self, start=0, end=10):
        self.start = start
        self.end = end

    def __iter__(self):               # REQUIRED - yields samples
        idx = self.start
        while idx < self.end:
            yield idx, idx ** 2
            idx += 1

# Usage:
for idx, square in StreamingDataset(0, 10):
    print(f"Index: {idx}, Square: {square}")
```

### Train/Validation/Test Split

```python
dataset = MyDataset(100)

# Calculate sizes (70/20/10 split)
train_size = int(0.7 * len(dataset))
valid_size = int(0.2 * len(dataset))
test_size = len(dataset) - train_size - valid_size

# CRITICAL: random_split returns Subset objects, not new datasets!
train_set, valid_set, test_set = torch.utils.data.random_split(
    dataset,
    [train_size, valid_size, test_size]
)

print(f"Train: {len(train_set)}, Valid: {len(valid_set)}, Test: {len(test_set)}")

# Access original dataset properties through .dataset
# print(train_set.dataset.some_property)

# Get the indices that were assigned to each split
# print(train_set.indices[:10])
```

### DataLoader Parameters

```python
train_loader = torch.utils.data.DataLoader(
    train_set,
    batch_size=32,      # Samples per batch
    shuffle=True,       # Warning: Only for Random Access Dataset!
    drop_last=True,     # Drop incomplete last batch (for BatchNorm stability)
    # drop_last=False,  # Keep incomplete batch (for validation/test)
    pin_memory=True,    # Warning: CPU->GPU optimization (use with CUDA!)
    num_workers=4,      # Parallel data loading (0 for debugging)
)

# Training loop pattern
for epoch in range(num_epochs):
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        # ... training code ...
```

### DataLoader Key Parameters

| Parameter | Value | When to Use |
|-----------|-------|-------------|
| `shuffle` | `True` | Training (randomize order) |
| `shuffle` | `False` | Validation/Test (reproducible) |
| `drop_last` | `True` | Training with BatchNorm (avoid size=1 batches) |
| `drop_last` | `False` | Validation/Test (evaluate all samples) |
| `pin_memory` | `True` | Using CUDA (faster CPU->GPU transfer) |
| `num_workers` | `0` | Debugging / Windows |
| `num_workers` | `4-8` | Production (parallel loading) |

### Real Dataset Example (Tabular from CSV)

```python
import pandas as pd

class TabularDataset(torch.utils.data.Dataset):
    """
    Dataset for tabular data loaded from CSV/pandas.
    """
    def __init__(self, data_folder):
        super().__init__()  # Call parent constructor

        # Load data
        X = pd.read_csv(f'{data_folder}/features.csv', index_col=0)
        y = pd.read_csv(f'{data_folder}/labels.csv', index_col=0)

        # Store useful metadata
        self.number_of_columns = X.shape[1]
        self.column_names = X.columns

        # Convert to tensors (done once, in memory)
        self.X = torch.tensor(X.values, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # Warning: Handle tensor indices (from DataLoader)
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # Return (features, label)
        # unsqueeze(0) if label needs shape [1] instead of scalar
        return (self.X[idx], self.y[idx].unsqueeze(0))

# Usage:
dataset = TabularDataset('./data')
print(f"Features: {dataset.number_of_columns}")
print(f"Columns: {dataset.column_names}")
```

---

## 8. Simple Training Without DataLoader

For very small datasets or learning, you can train without DataLoader:

```python
# Direct tensor approach (no Dataset/DataLoader)
params = torch.tensor([1.0, 0.0, 0.0], requires_grad=True)

def model(x):
    return params[0] * x**2 + params[1] * x + params[2]

# Data as simple tensors
X = torch.arange(100).float()
y = X ** 2 + torch.randn(100) * 0.1  # Noisy quadratic

# Warning: MAE (L1Loss) is more robust to outliers than MSE!
criterion = torch.nn.L1Loss()
optimizer = torch.optim.AdamW([params], lr=0.01)

for epoch in range(1000):
    y_pred = model(X)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Params: {params.data}")
```

---

## 9. model_accuracy Function (Best Practice)

Standard pattern for evaluating model on any dataset:

```python
def model_accuracy(model, data_loader, criterion):
    """
    Evaluate model on a dataset.

    Returns loss value (or custom metric).
    Works with any model/dataloader/criterion combination.
    """
    # Warning: Auto-detect device from model parameters!
    device = next(model.parameters()).device

    model.eval()  # CRITICAL: Disable dropout/batchnorm training behavior

    with torch.no_grad():  # CRITICAL: No gradient computation
        predictions = []
        ground_truth = []

        for data, labels in data_loader:
            data = data.to(device)
            labels = labels.to(device)

            preds = model(data)
            predictions.append(preds)
            ground_truth.append(labels)

        # Concatenate all batches
        all_preds = torch.cat(predictions)
        all_labels = torch.cat(ground_truth)

        # Compute metric on CPU for compatibility
        return criterion(all_preds.cpu(), all_labels.cpu()).item()

# Usage:
train_loss = model_accuracy(model, train_loader, criterion)
val_loss = model_accuracy(model, val_loader, criterion)
print(f"Train: {train_loss:.4f}, Val: {val_loss:.4f}")
```

### Common Mistakes

| Mistake | Consequence | Fix |
|---------|-------------|-----|
| Missing `model.eval()` | Dropout active, BatchNorm uses batch stats | Add before evaluation |
| Missing `torch.no_grad()` | Memory leak, slower | Wrap evaluation code |
| Not moving to device | Runtime error | `data.to(device)` |
| Returning tensor | Can't print/compare | Return `.item()` |

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Theory behind gradient descent, loss functions, and the training process that these patterns implement
- [Tensors Operations](./tensors_operations.md) - Tensor fundamentals (shapes, dtypes, broadcasting) needed before training

**Related Concepts**
- [Optimization](../../deep-learning-core/reference/optimization.md) - Detailed optimizer theory (Adam, SGD momentum, learning rate scheduling) underlying training patterns
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - How to choose and interpret loss functions (MSE, CrossEntropy, BCEWithLogits)
- [Regularization](../../deep-learning-core/reference/regularization.md) - Dropout, weight decay, and early stopping to prevent overfitting

**Advanced Topics**
- [Memory Management](./memory_management.md) - GPU memory optimization, gradient accumulation, and mixed precision training
- [MNIST Patterns](../../cnn-vision/reference/mnist_patterns.md) - Complete training patterns applied to image classification
- [Sequence Classification](../../sequence-models/reference/sequence_classification.md) - Training patterns for text and sequence data with RNNs/Transformers
