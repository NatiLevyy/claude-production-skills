# Optimization Reference

> Complete guide to optimizers and gradient descent for deep learning.

## Table of Contents
1. [Optimization Fundamentals](#optimization-fundamentals)
2. [Gradient Descent Variants](#gradient-descent-variants)
3. [Adaptive Optimizers](#adaptive-optimizers)
4. [Learning Rate Scheduling](#learning-rate-scheduling)
5. [Advanced Techniques](#advanced-techniques)
6. [Optimizer Selection Guide](#optimizer-selection-guide)

---

## Optimization Fundamentals

### The Optimization Problem

```
Goal: Find weights W that minimize loss L

W* = argmin L(W, X, y)
      W

Approach: Iterative gradient descent
W_new = W_old - η · ∇L

Where:
- η = learning rate
- ∇L = gradient of loss w.r.t. weights
```

### The Three Pillars

```
Three Pillars of Learning:
1. Loss Function → What to optimize
2. Optimizer → How to update weights
3. Learning Rate → How much to update

This document focuses on #2 and #3
```

### Gradient Computation

```python
import torch
import torch.nn as nn

# Forward pass computes loss
model = nn.Linear(10, 1)
x = torch.randn(32, 10)
y = torch.randn(32, 1)

output = model(x)
loss = nn.MSELoss()(output, y)

# Backward pass computes gradients
loss.backward()

# Gradients are stored in .grad attribute
print(model.weight.grad.shape)  # (1, 10)
print(model.bias.grad.shape)    # (1,)
```

---

## Gradient Descent Variants

### Batch Gradient Descent

```python
# Uses entire dataset for each update
# Pros: Stable gradients, guaranteed convergence direction
# Cons: Slow, memory intensive

for epoch in range(num_epochs):
    # Forward pass on entire dataset
    outputs = model(X_all)
    loss = criterion(outputs, y_all)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### Stochastic Gradient Descent (SGD)

```python
# Uses single sample for each update
# Pros: Fast updates, can escape local minima
# Cons: Noisy gradients, unstable

for epoch in range(num_epochs):
    for x, y in zip(X, Y):  # One sample at a time
        output = model(x.unsqueeze(0))
        loss = criterion(output, y.unsqueeze(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Mini-Batch Gradient Descent

```python
# Uses small batches - best of both worlds
# Standard approach in deep learning

from torch.utils.data import DataLoader

loader = DataLoader(dataset, batch_size=32, shuffle=True)

for epoch in range(num_epochs):
    for batch_x, batch_y in loader:
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Typical batch sizes: 16, 32, 64, 128, 256
```

### SGD with Momentum

```python
# Momentum: Accumulate gradient history for smoother updates
# Helps escape local minima and saddle points

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9  # Common value
)

# Update rule:
# v_t = β * v_{t-1} + ∇L
# W = W - η * v_t

# Where β is momentum coefficient
```

### Nesterov Momentum

```python
# Look-ahead momentum: Evaluate gradient at anticipated position
# Often faster convergence than standard momentum

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    nesterov=True
)

# Update rule:
# v_t = β * v_{t-1} + ∇L(W - β * v_{t-1})
# W = W - η * v_t
```

---

## Adaptive Optimizers

### Adagrad

```python
# Adapts learning rate per-parameter based on history
# Good for sparse features

optimizer = torch.optim.Adagrad(
    model.parameters(),
    lr=0.01
)

# Update rule:
# G_t = G_{t-1} + (∇L)²
# W = W - η / √(G_t + ε) * ∇L

# Problem: Learning rate decays to zero
```

### RMSprop

```python
# Fixes Adagrad's decaying learning rate
# Uses exponential moving average of squared gradients

optimizer = torch.optim.RMSprop(
    model.parameters(),
    lr=0.001,
    alpha=0.99,  # Decay factor
    eps=1e-8
)

# Update rule:
# G_t = α * G_{t-1} + (1-α) * (∇L)²
# W = W - η / √(G_t + ε) * ∇L
```

### Adam (Adaptive Moment Estimation)

```python
# Combines momentum + RMSprop
# Most popular optimizer for deep learning

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,      # Learning rate
    betas=(0.9, 0.999),  # Momentum coefficients
    eps=1e-8,      # Numerical stability
    weight_decay=0  # L2 regularization
)

# Update rule:
# m_t = β1 * m_{t-1} + (1-β1) * ∇L           # First moment (mean)
# v_t = β2 * v_{t-1} + (1-β2) * (∇L)²        # Second moment (variance)
# m̂_t = m_t / (1 - β1^t)                    # Bias correction
# v̂_t = v_t / (1 - β2^t)                    # Bias correction
# W = W - η * m̂_t / (√v̂_t + ε)
```

### AdamW (Adam with Decoupled Weight Decay)

```python
# Fixes weight decay in Adam
# Better generalization than Adam

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01  # Now properly decoupled
)

# Difference:
# Adam: W = W - η * (m̂/(√v̂+ε) + λW)     # Weight decay in gradient
# AdamW: W = W - η * m̂/(√v̂+ε) - η*λ*W   # Decoupled weight decay
```

### Comparison

```
Optimizer   | Learning Rate | Good For
------------|---------------|----------------------------------
SGD         | 0.01 - 0.1    | Simple tasks, final fine-tuning
SGD+Momentum| 0.01 - 0.1    | CNNs, image classification
Adam        | 0.001 - 0.0001| Most DL tasks, NLP, default choice
AdamW       | 0.001 - 0.0001| Transformers, better generalization
RMSprop     | 0.001         | RNNs, non-stationary problems
```

---

## Learning Rate Scheduling

### Step Decay

```python
# Reduce LR by factor at fixed epochs
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=30,    # Decay every 30 epochs
    gamma=0.1        # Multiply LR by 0.1
)

# Usage in training loop
for epoch in range(num_epochs):
    train_one_epoch(model, ...)
    scheduler.step()  # Update LR
```

### Multi-Step Decay

```python
# Reduce LR at specific epochs
scheduler = torch.optim.lr_scheduler.MultiStepLR(
    optimizer,
    milestones=[30, 60, 90],  # Epochs to decay
    gamma=0.1
)
```

### Exponential Decay

```python
# Continuous exponential decay
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer,
    gamma=0.95  # LR = LR * 0.95 each epoch
)
```

### Reduce On Plateau

```python
# Reduce LR when metric stops improving
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',      # 'min' for loss, 'max' for accuracy
    factor=0.5,      # Reduce by half
    patience=5,      # Wait 5 epochs before reducing
    min_lr=1e-6      # Minimum LR
)

# Usage
for epoch in range(num_epochs):
    train_loss = train_one_epoch(model, ...)
    val_loss = validate(model, ...)
    scheduler.step(val_loss)  # Pass the metric
```

### Cosine Annealing

```python
# Smooth cosine schedule (popular for fine-tuning)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=100,       # Number of epochs
    eta_min=1e-6     # Minimum LR
)

# With warm restarts
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer,
    T_0=10,          # First restart after 10 epochs
    T_mult=2         # Double period after each restart
)
```

### Linear Warmup + Decay

```python
# Popular for transformers: warm up then decay
from torch.optim.lr_scheduler import LambdaLR

def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))
        # Linear decay
        return max(0.0, float(num_training_steps - current_step) /
                   float(max(1, num_training_steps - num_warmup_steps)))

    return LambdaLR(optimizer, lr_lambda)

# Usage
num_epochs = 10
steps_per_epoch = len(train_loader)
total_steps = num_epochs * steps_per_epoch
warmup_steps = total_steps // 10  # 10% warmup

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

# Step after each batch, not epoch
for epoch in range(num_epochs):
    for batch in train_loader:
        ...
        optimizer.step()
        scheduler.step()
```

### OneCycleLR

```python
# Super-convergence: One cycle policy
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=0.1,
    epochs=num_epochs,
    steps_per_epoch=len(train_loader),
    pct_start=0.3,   # 30% warmup
    anneal_strategy='cos'
)

# Step after each batch
```

---

## Advanced Techniques

### Gradient Clipping

```python
# Prevent exploding gradients (especially for RNNs)

# Method 1: Clip by norm
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# Method 2: Clip by value
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)

# Usage in training loop
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Before step!
optimizer.step()
```

### Gradient Accumulation

```python
# Simulate larger batch size with limited memory

accumulation_steps = 4  # Effective batch = 32 * 4 = 128
optimizer.zero_grad()

for i, (inputs, targets) in enumerate(train_loader):
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss = loss / accumulation_steps  # Scale loss
    loss.backward()  # Accumulate gradients

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### Mixed Precision Training

```python
# Use FP16 for faster training, less memory
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for inputs, targets in train_loader:
    optimizer.zero_grad()

    with autocast():  # FP16 forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    scaler.scale(loss).backward()  # Scaled backward
    scaler.step(optimizer)
    scaler.update()
```

### Lookahead Optimizer

```python
# Wrapper that improves any base optimizer
class Lookahead:
    def __init__(self, optimizer, k=5, alpha=0.5):
        self.optimizer = optimizer
        self.k = k
        self.alpha = alpha
        self.counter = 0
        self.slow_weights = [[p.clone() for p in group['params']]
                             for group in optimizer.param_groups]

    def step(self):
        self.optimizer.step()
        self.counter += 1

        if self.counter >= self.k:
            self.counter = 0
            for slow, fast_group in zip(self.slow_weights, self.optimizer.param_groups):
                for s, f in zip(slow, fast_group['params']):
                    s.data = s.data + self.alpha * (f.data - s.data)
                    f.data = s.data.clone()
```

---

## Optimizer Selection Guide

### Quick Reference

```
Task                    | Optimizer      | Learning Rate
------------------------|----------------|---------------
Image Classification    | SGD + Momentum | 0.1 (with decay)
NLP / Transformers      | AdamW          | 1e-4 to 5e-5
GANs                    | Adam           | 2e-4 (β1=0.5)
RNNs / LSTMs           | Adam or RMSprop| 0.001
Quick Experiments       | Adam           | 0.001
Final Fine-tuning       | SGD + Momentum | 0.001 - 0.01
Transfer Learning       | Adam           | 1e-5 to 1e-4
```

### When to Use What

```python
# Default choice for most tasks
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# For CNNs (especially if training from scratch)
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=1e-4
)

# For Transformers / BERT
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-5,
    weight_decay=0.01
)

# For fine-tuning pretrained models
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
```

### Complete Training Setup

```python
def setup_training(model, train_loader, num_epochs):
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.01
    )

    # Scheduler
    total_steps = num_epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1e-3,
        total_steps=total_steps
    )

    # Loss
    criterion = nn.CrossEntropyLoss()

    return optimizer, scheduler, criterion

# Training loop
for epoch in range(num_epochs):
    for batch in train_loader:
        optimizer.zero_grad()

        loss = compute_loss(model, batch, criterion)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
```

---

## See Also

**Prerequisites**
- [Loss Functions](./loss_functions.md) - What optimizers minimize; understanding gradients of MSE, cross-entropy, and custom losses
- [Training Fundamentals](./training_fundamentals.md) - Complete training pipeline context; the Three Pillars of Learning

**Related Concepts**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch-specific patterns: learning rate finder, OneCycleLR, gradient accumulation, mixed precision training
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization when batch size is limited; gradient checkpointing trade-offs
- [Regularization](./regularization.md) - Weight decay (L2) in optimizers; AdamW vs Adam distinction

**Advanced Topics**
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Warmup schedules for transformers; why AdamW is preferred for attention models
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Fine-tuning learning rates (2e-5 to 5e-5) and layer-wise learning rate decay
