# PyTorch Debugging Tips Reference

> Complete guide to debugging common PyTorch issues.

## Table of Contents
1. [Shape Errors](#shape-errors)
2. [CUDA Issues](#cuda-issues)
3. [Training Problems](#training-problems)
4. [Memory Issues](#memory-issues)
5. [Gradient Problems](#gradient-problems)
6. [Debugging Tools](#debugging-tools)

---

## Shape Errors

### Common Shape Mismatches

```python
# ERROR: RuntimeError: mat1 and mat2 shapes cannot be multiplied
# Usually means wrong dimensions in Linear layer

# Debug: Print shapes
print(f"Input shape: {x.shape}")
print(f"Weight shape: {layer.weight.shape}")

# Common fix: Check input dimensions
# Wrong:
x = torch.randn(32, 28, 28)  # Forgot to flatten
out = nn.Linear(784, 128)(x)  # Expects (batch, 784)

# Right:
x = torch.randn(32, 28, 28)
x = x.view(32, -1)  # (32, 784)
out = nn.Linear(784, 128)(x)
```

### CNN Shape Issues

```python
# ERROR: Calculated padded input size... negative size
# Usually kernel larger than input

# Debug: Calculate expected output size
def conv_output_size(input_size, kernel, padding=0, stride=1):
    return (input_size + 2*padding - kernel) // stride + 1

# Check each layer
print(conv_output_size(28, 5))  # 24
print(conv_output_size(24, 5))  # 20
print(conv_output_size(20, 5))  # 16

# After pooling: divide by pool size
```

### Fixing Shape Errors

```python
class DebugModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.fc = nn.Linear(64 * 5 * 5, 10)  # Is this right?

    def forward(self, x):
        print(f"Input: {x.shape}")

        x = F.relu(self.conv1(x))
        print(f"After conv1: {x.shape}")

        x = F.max_pool2d(x, 2)
        print(f"After pool1: {x.shape}")

        x = F.relu(self.conv2(x))
        print(f"After conv2: {x.shape}")

        x = F.max_pool2d(x, 2)
        print(f"After pool2: {x.shape}")

        x = x.view(x.size(0), -1)
        print(f"After flatten: {x.shape}")  # Use this to set fc input!

        x = self.fc(x)
        return x

# Run once to find correct dimensions
model = DebugModel()
dummy = torch.randn(1, 1, 28, 28)
_ = model(dummy)
```

### Broadcasting Issues

```python
# ERROR: tensors cannot be broadcast together
# Check shapes carefully

a = torch.randn(3, 4)
b = torch.randn(4, 3)

# Wrong: shapes don't broadcast
# a + b  # Error

# Fix: transpose or reshape
a + b.T  # Works: (3, 4) + (4, 3).T = (3, 4) + (3, 4)

# Broadcasting rules:
# 1. Align from right
# 2. Dimensions must be same or one must be 1
# (3, 4) + (4,) → (3, 4) + (1, 4) → OK
# (3, 4) + (3,) → (3, 4) + (3, 1) → Error!

# Fix dimension mismatch
c = torch.randn(3)
a + c.unsqueeze(1)  # (3, 4) + (3, 1) → OK
```

---

## CUDA Issues

### Device Mismatches

```python
# ERROR: Expected all tensors to be on the same device

# Check device
print(f"Model device: {next(model.parameters()).device}")
print(f"Data device: {x.device}")

# Fix: Move everything to same device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
x = x.to(device)
y = y.to(device)

# Common mistake: Creating tensor in forward
class BadModel(nn.Module):
    def forward(self, x):
        # This creates tensor on CPU!
        bias = torch.ones(10)  # Wrong!
        return x + bias

class GoodModel(nn.Module):
    def forward(self, x):
        # Use device of input
        bias = torch.ones(10, device=x.device)  # Right!
        return x + bias
```

### Out of Memory (OOM)

```python
# ERROR: CUDA out of memory

# Solutions:
# 1. Reduce batch size
batch_size = 16  # Instead of 64

# 2. Use gradient accumulation
accumulation_steps = 4
for i, (x, y) in enumerate(loader):
    loss = model(x, y) / accumulation_steps
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()

# 3. Clear cache
torch.cuda.empty_cache()

# 4. Use mixed precision
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

with autocast():
    output = model(x)
    loss = criterion(output, y)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()

# 5. Delete unused tensors
del output, loss
torch.cuda.empty_cache()
```

### GPU Not Found

```python
# Check CUDA availability
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# If CUDA not found:
# 1. Check NVIDIA drivers: nvidia-smi
# 2. Check PyTorch CUDA version matches system
# 3. Reinstall PyTorch with correct CUDA version
```

---

## Training Problems

### Loss Not Decreasing

```python
# Debug checklist:

# 1. Verify data is correct
print(f"Data range: [{x.min():.2f}, {x.max():.2f}]")
print(f"Labels: {y[:10]}")

# 2. Check model output range
with torch.no_grad():
    out = model(x[:1])
    print(f"Output: {out}")
    print(f"Output shape: {out.shape}")

# 3. Verify loss is correct
# For classification: make sure not using softmax before CrossEntropyLoss
# CrossEntropyLoss includes softmax!

# 4. Check if model is in train mode
print(f"Training mode: {model.training}")
model.train()  # Make sure!

# 5. Try larger learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)  # Instead of 1e-4

# 6. Check gradients
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad mean = {param.grad.mean():.6f}")
```

### Loss is NaN or Inf

```python
# Common causes and fixes:

# 1. Learning rate too high
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)  # Lower it

# 2. Division by zero
epsilon = 1e-8
x = x / (y + epsilon)  # Add epsilon

# 3. Log of zero
loss = -torch.log(probs + epsilon)

# 4. Use numerically stable loss
# Bad:
probs = torch.softmax(logits, dim=1)
loss = -torch.log(probs[range(len(y)), y])

# Good:
loss = F.cross_entropy(logits, y)  # Numerically stable

# 5. Check for inf in data
print(f"Inf in x: {torch.isinf(x).any()}")
print(f"NaN in x: {torch.isnan(x).any()}")

# 6. Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Overfitting Fast

```python
# Add regularization:

# 1. Dropout
class Model(nn.Module):
    def __init__(self):
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.dropout(x)  # Add dropout
        return x

# 2. Weight decay
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# 3. Data augmentation (for images)
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

# 4. Early stopping
if val_loss > best_val_loss:
    patience_counter += 1
    if patience_counter >= patience:
        break
```

---

## Memory Issues

### Finding Memory Leaks

```python
# Memory profiling
def print_memory():
    if torch.cuda.is_available():
        print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

# Common leak: Accumulating loss
# Wrong:
total_loss = 0
for x, y in loader:
    loss = model(x, y)
    total_loss += loss  # Keeps computation graph!

# Right:
total_loss = 0
for x, y in loader:
    loss = model(x, y)
    total_loss += loss.item()  # .item() detaches

# Common leak: Not using no_grad for validation
# Wrong:
def validate(model, loader):
    for x, y in loader:
        out = model(x)  # Builds graph!

# Right:
def validate(model, loader):
    with torch.no_grad():  # No graph needed
        for x, y in loader:
            out = model(x)
```

### Reducing Memory Usage

```python
# 1. Gradient checkpointing
from torch.utils.checkpoint import checkpoint

class LargeModel(nn.Module):
    def forward(self, x):
        # Checkpoint recomputes forward during backward
        x = checkpoint(self.layer1, x)
        x = checkpoint(self.layer2, x)
        return x

# 2. Delete intermediate tensors
del x, out
torch.cuda.empty_cache()

# 3. Use in-place operations (careful!)
x = F.relu(x, inplace=True)  # Saves memory but can't backward twice

# 4. Reduce precision
model = model.half()  # FP16
x = x.half()
```

---

## Gradient Problems

### Zero Gradients

```python
# Check if gradients are flowing
for name, param in model.named_parameters():
    print(f"{name}: requires_grad={param.requires_grad}")
    if param.grad is not None:
        print(f"  grad norm: {param.grad.norm()}")
    else:
        print("  grad is None!")

# Common causes:
# 1. Forgetting loss.backward()
# 2. requires_grad=False (e.g., frozen layers)
# 3. Detaching somewhere in forward
# 4. Using non-differentiable operations
```

### Exploding Gradients

```python
# Symptoms: Loss becomes NaN, weights become huge

# Fix: Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# Or clip by value
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)

# Add before optimizer.step():
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Here!
optimizer.step()
```

### Vanishing Gradients

```python
# Symptoms: Very slow learning, early layers don't update

# Check gradient magnitudes by layer
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: {param.grad.norm():.6f}")

# Fixes:
# 1. Use ReLU instead of sigmoid/tanh
# 2. Use batch normalization
# 3. Use residual connections
# 4. Careful weight initialization
nn.init.xavier_uniform_(layer.weight)
```

---

## Debugging Tools

### Tensor Inspection

```python
def inspect_tensor(t, name="tensor"):
    """Print comprehensive tensor info"""
    print(f"\n{name}:")
    print(f"  Shape: {t.shape}")
    print(f"  Dtype: {t.dtype}")
    print(f"  Device: {t.device}")
    print(f"  Requires grad: {t.requires_grad}")
    print(f"  Min/Max: [{t.min():.4f}, {t.max():.4f}]")
    print(f"  Mean/Std: {t.mean():.4f} ± {t.std():.4f}")
    print(f"  NaN count: {torch.isnan(t).sum()}")
    print(f"  Inf count: {torch.isinf(t).sum()}")
```

### Anomaly Detection

```python
# Enable anomaly detection (slower but helpful)
torch.autograd.set_detect_anomaly(True)

# This will show where NaN was created:
# RuntimeError: Function 'LogBackward0' returned nan values
# in its 0th output.

# Remember to disable for production:
torch.autograd.set_detect_anomaly(False)
```

### Hook-Based Debugging

```python
# Register hooks to inspect intermediate values
activations = {}

def save_activation(name):
    def hook(module, input, output):
        activations[name] = output.detach()
    return hook

# Register hooks
model.layer1.register_forward_hook(save_activation('layer1'))
model.layer2.register_forward_hook(save_activation('layer2'))

# Run forward pass
output = model(x)

# Inspect activations
for name, act in activations.items():
    print(f"{name}: shape={act.shape}, mean={act.mean():.4f}")
```

### Profiling

```python
# Profile training step
from torch.profiler import profile, record_function, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True) as prof:
    with record_function("model_inference"):
        output = model(x)
    with record_function("backward"):
        loss.backward()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

---

## Quick Debugging Checklist

```
□ Shape errors
  □ Print shapes at each step
  □ Check Linear layer input dims
  □ Verify CNN output before flatten

□ Device errors
  □ Model on correct device
  □ Data on correct device
  □ New tensors created on correct device

□ Training not working
  □ model.train() called
  □ optimizer.zero_grad() before backward
  □ loss.backward() called
  □ optimizer.step() called
  □ Reasonable learning rate

□ NaN/Inf loss
  □ Learning rate not too high
  □ No log(0) or division by zero
  □ Using stable loss functions
  □ Gradient clipping enabled

□ Memory issues
  □ Not accumulating loss tensors
  □ Using torch.no_grad() for validation
  □ Clearing cache when needed
  □ Batch size appropriate for GPU
```

---

## See Also

**Prerequisites**
- [Tensors Operations](./tensors_operations.md) - Tensor fundamentals (shapes, dtypes, broadcasting) that cause most debugging issues
- [Training Patterns](./training_patterns.md) - Correct training loop structure to avoid common bugs

**Related Concepts**
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - Understanding NaN loss, numerical stability, and loss selection
- [Memory Management](./memory_management.md) - GPU memory debugging, OOM errors, and memory leaks
- [Common Misconceptions](../../ml-teaching-assistant/reference/common_misconceptions.md) - Conceptual errors that lead to training bugs

**Advanced Topics**
- [Optimization](../../deep-learning-core/reference/optimization.md) - Gradient clipping, learning rate issues, and optimizer debugging
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Theory behind gradient descent and backpropagation for understanding gradient bugs
- [Regularization](../../deep-learning-core/reference/regularization.md) - Overfitting diagnosis and regularization techniques
