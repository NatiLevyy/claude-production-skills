# Basic Modeling & Training Pipeline

## Table of Contents

- [When to Use](#when-to-use)
- [The Three Pillars of Learning](#the-three-pillars-of-learning)
- [Decision Logic: Model Fitting](#decision-logic-model-fitting)
- [Implementation Steps](#implementation-steps)
- [Code Template](#code-template)
  - [NumPy Implementation (Understanding the Math)](#numpy-implementation-understanding-the-math)
  - [PyTorch Implementation (Modern Deep Learning)](#pytorch-implementation-modern-deep-learning)
- [PyTorch Autograd Mechanics](#pytorch-autograd-mechanics)
  - [How Autograd Works](#how-autograd-works)
  - [The Critical Training Loop Order](#the-critical-training-loop-order)
  - [Manual Parameter Update (Without Optimizer)](#manual-parameter-update-without-optimizer)
- [Data Normalization for Training](#data-normalization-for-training)
  - [Why Normalization Matters](#why-normalization-matters)
  - [Normalization Techniques](#normalization-techniques)
  - [Temperature Conversion Example](#temperature-conversion-example)
- [Gradient Descent Variants](#gradient-descent-variants)
  - [Complete Enumeration vs Gradient Descent](#complete-enumeration-vs-gradient-descent)
- [Loss Functions Reference](#loss-functions-reference)
- [Optimizers Reference](#optimizers-reference)
- [SGD Variants In-Depth](#sgd-variants-in-depth)
  - [Decision Logic: Choosing Optimization Strategy](#decision-logic-choosing-optimization-strategy)
  - [SGD Variants Comparison](#sgd-variants-comparison)
  - [Code Examples](#code-examples)
  - [Batch Size Effects](#batch-size-effects)
  - [Momentum Intuition](#momentum-intuition)
  - [ASGD Warmup Strategy](#asgd-warmup-strategy)
  - [Manual Linear Warmup (Without Scheduler)](#manual-linear-warmup-without-scheduler)
  - [SGD Variants Troubleshooting](#sgd-variants-troubleshooting)
- [Key Parameters](#key-parameters)
- [Troubleshooting](#troubleshooting)
- [Detecting Overfit vs Underfit](#detecting-overfit-vs-underfit)
- [Regularization Techniques](#regularization-techniques)
- [Advanced Debugging & Visualization Tools](#advanced-debugging--visualization-tools)
  - [Visualizing Loss Landscape (Grid Search)](#1-visualizing-loss-landscape-grid-search)
  - [Gradient Checking (Numerical Gradient)](#2-gradient-checking-numerical-gradient)
  - [Correct Inference Pipeline (Normalization Consistency)](#3-correct-inference-pipeline-normalization-consistency)
  - [Alternative Solvers (Non-Gradient)](#4-alternative-solvers-non-gradient)
- [Critical Pitfalls](#critical-pitfalls)
- [vs Alternatives](#vs-alternatives)
- [Optimizer Selection & Normalization Impact](#optimizer-selection--normalization-impact)
  - [Available PyTorch Optimizers](#available-pytorch-optimizers)
  - [Adam vs SGD - Quick Comparison](#adam-vs-sgd---quick-comparison)
  - [Normalization Impact on Convergence](#-normalization-impact-on-convergence)
  - [Quick Optimizer Selection](#quick-optimizer-selection)
  - [Optimizer Setup Patterns](#optimizer-setup-patterns)
- [Real Example from Course](#real-example-from-course)
- [Quick Checklist](#quick-checklist)
- [Gradient Descent from First Principles (Course Notebooks)](#gradient-descent-from-first-principles-course-notebooks)
  - [The Fundamental Intuition](#the-fundamental-intuition)
  - [Manual Gradient Computation (Finite Differences)](#manual-gradient-computation-finite-differences)
  - [Complete Manual Training Loop (Course Pattern)](#complete-manual-training-loop-course-pattern)
  - [Visualizing Convergence (Critical for Debugging!)](#visualizing-convergence-critical-for-debugging)
  - [Learning Rate Effects (Demonstration)](#learning-rate-effects-demonstration)
  - [Degrees of Freedom - Critical Questions!](#-degrees-of-freedom---critical-questions)
  - [Hyperparameter Guidelines (from course)](#hyperparameter-guidelines-from-course)
  - [When to Use Manual vs Autograd](#when-to-use-manual-vs-autograd)
  - [Course Takeaways for Model Building](#course-takeaways-for-model-building)
- [PyTorch Autograd - Deep Dive (Course Notebooks)](#pytorch-autograd---deep-dive-course-notebooks)
  - [How Autograd Works](#how-autograd-works-1)
  - [CRITICAL: Gradient Accumulation Bug](#-critical-gradient-accumulation-bug)
  - [Complete Autograd Training Loop Pattern](#complete-autograd-training-loop-pattern)
- [Analytical Gradient Computation (Chain Rule)](#analytical-gradient-computation-chain-rule)
  - [The Math Behind Backpropagation](#the-math-behind-backpropagation)
  - [Manual Gradient Implementation](#manual-gradient-implementation)
  - [Why Normalization Matters: Gradient Imbalance](#why-normalization-matters-gradient-imbalance)
- [Parameter Translation After Normalization](#parameter-translation-after-normalization)
- [Convergence Comparison: Normalized vs Raw](#convergence-comparison-normalized-vs-raw)
- [Training Progress Visualization](#training-progress-visualization)
- [Complete Enumeration (Grid Search Optimization)](#complete-enumeration-grid-search-optimization)
  - [Loss Functions: MSE vs MAE (Visual Understanding)](#loss-functions-mse-vs-mae-visual-understanding)
  - [Complete Enumeration Implementation](#complete-enumeration-implementation)
  - [meshgrid Pattern for Parameter Space](#meshgrid-pattern-for-parameter-space)
  - [Broadcasting Pattern for Efficient Computation](#broadcasting-pattern-for-efficient-computation)
  - [Finding the Optimal Parameters](#finding-the-optimal-parameters)
  - [Visualization: Loss Surface (3D)](#visualization-loss-surface-3d)
  - [Improving Precision: Finer Grid](#improving-precision-finer-grid)
  - [scipy.optimize.fmin Alternative](#scipyoptimizefmin-alternative)
  - [Complete Enumeration Limitations](#-complete-enumeration-limitations)
  - [Quick Reference: Broadcasting for Grid Search](#quick-reference-broadcasting-for-grid-search)

---

## When to Use
Use when:
<!-- Hebrew: יש לך סט של תצפיות (Data) ואתה רוצה לחזות תצפיות עתידיות. -->
- You have a set of observations (Data) and want to predict future observations.
<!-- Hebrew: המטרה היא למצוא פרמטרים נעלמים של פונקציה שמחקה את התהליך שיצר את הדאטה. -->
- The goal is to find unknown parameters of a function that imitates the process that generated the data.
<!-- Hebrew: המערכת דורשת יכולת הכללה (Generalization) למקרים שלא נראו באימון. -->
- The system requires generalization capability to cases not seen during training.

Don't use when:
<!-- Hebrew: אין יכולת לאמת (Verify) את התוצאות מול נתונים קיימים. -->
- There is no ability to verify results against existing data.
<!-- Hebrew: מחפשים פתרון אנליטי סגור ללא צורך בכיול פרמטרים אינטראקטיבי. -->
- Looking for a closed analytical solution without the need for interactive parameter calibration.

## The Three Pillars of Learning

<!-- Hebrew: כל תהליך למידה מורכב משלושה מרכיבים בסיסיים: -->
Every learning process consists of three basic components:

```
┌─────────────────────────────────────────────────────────────┐
│  1. ASSUMPTION (Model)     - מה הצורה של הפתרון?           │
│     → משפחת הפונקציות (Linear, Polynomial, Neural Network)  │
│                                                             │
│  2. CRITERION (Loss)       - מה נחשב "טוב"?                │
│     → פונקציית ה-Loss (MSE, Cross-Entropy, etc.)           │
│                                                             │
│  3. SEARCH (Optimization)  - איך מוצאים את הפתרון?         │
│     → אלגוריתם האופטימיזציה (Gradient Descent, Adam)       │
└─────────────────────────────────────────────────────────────┘
```

## Decision Logic: Model Fitting

<!-- Hebrew: Problem: התאמת מורכבות המודל לדאטה (Model Fitting) -->
Problem: Fitting model complexity to data (Model Fitting)
<!-- Hebrew: ├─ If המודל פשוט מדי (קו ישר על דאטה מפותל) → **Underfit** (הגדל גמישות/פרמטרים). -->
├─ If the model is too simple (straight line on curved data) → **Underfit** (increase flexibility/parameters).
<!-- Hebrew: ├─ If המודל עובר דרך כל נקודת רעש → **Overfit** (הקטן גמישות/הוסף רגולריזציה). -->
├─ If the model passes through every noise point → **Overfit** (reduce flexibility/add regularization).
<!-- Hebrew: └─ If המודל תופס את המגמה הכללית אך מתעלם מרעש → **Generalized** (מצב רצוי). -->
└─ If the model captures the general trend but ignores noise → **Generalized** (desired state).

```
     Underfit              Generalized              Overfit
    (High Bias)           (Just Right)          (High Variance)
        │                      │                      │
        ▼                      ▼                      ▼
    ────────               ∿∿∿∿∿∿               ∿∿∿∿∿∿∿∿∿
        ●                    ●                    ●●●●●●●
      ●   ●                ●   ●                ●       ●
    ●       ●            ●       ●            ●           ●

    פונקציה פשוטה         פונקציה מאוזנת        פונקציה מורכבת
    לא תופסת מגמה        תופסת מגמה+רעש        עוברת בכל נקודה
```
<!-- Hebrew labels:
פונקציה פשוטה לא תופסת מגמה = Simple function doesn't capture trend
פונקציה מאוזנת תופסת מגמה+רעש = Balanced function captures trend+noise
פונקציה מורכבת עוברת בכל נקודה = Complex function passes through every point
-->

## Implementation Steps
<!-- Hebrew: 1. **הגדרת הנחה (Assumption):** בחר משפחת פונקציות (למשל פולינום, רשת נוירונים) שמגדירה את הקשרים האפשריים. -->
1. **Define Assumption:** Choose a function family (e.g., polynomial, neural network) that defines possible relationships.
<!-- Hebrew: 2. **קביעת קריטריון (Criterion):** הגדר פונקציית Loss (כגון MSE) שתדרג כמה המודל טועה. -->
2. **Set Criterion:** Define a Loss function (such as MSE) that grades how much the model errs.
<!-- Hebrew: 3. **חיפוש (Search/Optimization):** הרץ לולאת אימון לשינוי הפרמטרים עד למינימיזציה של ה-Loss הממוצע. -->
3. **Search (Optimization):** Run a training loop to modify parameters until minimizing average Loss.
<!-- Hebrew: 4. **הערכה (Evaluation):** בדוק את המודל על דאטה שלא ראה באימון. -->
4. **Evaluation:** Test the model on data it hasn't seen during training.

## Code Template

### NumPy Implementation (Understanding the Math)
```python
import numpy as np

# ============================================
# 1. The Model (Assumption)
# ============================================
# Example: Physics model h(t) = 0.5 * g * t^2
def forward(t, g_param):
    """Predict height at time t given gravity parameter g"""
    return 0.5 * g_param * (t ** 2)

# ============================================
# 2. The Loss Function (Criterion): MSE
# ============================================
def mse_loss(predictions, targets):
    """
    Mean Squared Error: (1/n) * Σ(y - y')²

    Properties:
    - Always positive (squared)
    - Penalizes large errors more (quadratic)
    - Differentiable (needed for gradients)
    """
    squared_errors = (targets - predictions) ** 2
    return np.mean(squared_errors)

# ============================================
# 3. Gradient Calculation (For Optimization)
# ============================================
def mse_gradient(predictions, targets, t_data):
    """
    Derivative of MSE with respect to g parameter.
    ∂Loss/∂g = (1/n) * Σ 2*(y' - y) * ∂y'/∂g
    Where ∂y'/∂g = 0.5 * t²
    """
    n = len(targets)
    errors = predictions - targets
    grad = (2/n) * np.sum(errors * 0.5 * (t_data ** 2))
    return grad

# ============================================
# 4. Training Loop (Search)
# ============================================
def train(t_data, y_true, initial_g=5.0, learning_rate=0.01, epochs=100):
    """Simple gradient descent training loop"""
    g = initial_g
    history = {'loss': [], 'g': []}

    for epoch in range(epochs):
        # Forward pass
        y_pred = forward(t_data, g)

        # Compute loss
        loss = mse_loss(y_pred, y_true)

        # Compute gradient
        grad = mse_gradient(y_pred, y_true, t_data)

        # Update parameter (gradient descent step)
        g = g - learning_rate * grad

        # Record history
        history['loss'].append(loss)
        history['g'].append(g)

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss={loss:.4f}, g={g:.4f}")

    return g, history

# Usage:
# t_data = np.array([1, 2, 3, 4, 5])
# y_true = np.array([4.9, 19.6, 44.1, 78.4, 122.5])  # Real g ≈ 9.8
# optimal_g, history = train(t_data, y_true)
```

### PyTorch Implementation (Modern Deep Learning)
```python
import torch
import torch.nn as nn
import torch.optim as optim

# ============================================
# 1. Define Model (Assumption)
# ============================================
class SimpleRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.layers(x)

# ============================================
# 2. Setup Training Components
# ============================================
# Model
model = SimpleRegressor(input_dim=10)

# Loss Function (Criterion)
criterion = nn.MSELoss()  # For regression
# criterion = nn.CrossEntropyLoss()  # For classification

# Optimizer (Search Algorithm)
optimizer = optim.Adam(model.parameters(), lr=0.001)
# optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# ============================================
# 3. Training Loop
# ============================================
def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()  # Set to training mode
    total_loss = 0.0

    for batch_idx, (X_batch, y_batch) in enumerate(dataloader):
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        # Zero gradients from previous step
        optimizer.zero_grad()

        # Forward pass
        predictions = model(X_batch)

        # Compute loss
        loss = criterion(predictions, y_batch)

        # Backward pass (compute gradients)
        loss.backward()

        # Update parameters
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

# ============================================
# 4. Validation Loop
# ============================================
def validate(model, dataloader, criterion, device):
    model.eval()  # Set to evaluation mode
    total_loss = 0.0

    with torch.no_grad():  # No gradient computation needed
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            total_loss += loss.item()

    return total_loss / len(dataloader)

# ============================================
# 5. Full Training Pipeline
# ============================================
def train_model(model, train_loader, val_loader, criterion, optimizer,
                epochs=100, device='cuda', patience=10):
    """
    Complete training pipeline with early stopping.
    """
    model = model.to(device)
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        # Training
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # Validation
        val_loss = validate(model, val_loader, criterion, device)

        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Load best model
    model.load_state_dict(torch.load('best_model.pt'))
    return model, history
```

## PyTorch Autograd Mechanics

<!-- Hebrew: PyTorch's Autograd מאפשר חישוב גרדיאנטים אוטומטי. הבנת המנגנון קריטית לדיבאג. -->
PyTorch's Autograd enables automatic gradient computation. Understanding this mechanism is critical for debugging.

### How Autograd Works
```python
import torch

# 1. Create tensor with gradient tracking
params = torch.tensor([1.0, 0.0], requires_grad=True)

# 2. Forward pass - Autograd builds computation graph
prediction = params[0] * x + params[1]  # w * x + b
loss = ((prediction - target) ** 2).mean()

# 3. Backward pass - compute gradients via chain rule
loss.backward()

# 4. Gradients now available
print(params.grad)  # [dL/dw, dL/db]
```

### The Critical Training Loop Order
<!-- Hebrew: סדר הפעולות הוא קריטי! שינוי הסדר יגרום לבאגים קשים לאיתור: -->
The order of operations is critical! Changing the order will cause hard-to-find bugs:

```python
def training_loop(n_epochs, model, optimizer, criterion, t_input, t_target):
    for epoch in range(1, n_epochs + 1):
        # ============================================
        # סדר הפעולות - חובה לשמור!
        # Order of operations - must maintain!
        # ============================================

        # 1. FORWARD PASS - חישוב תחזית (compute prediction)
        t_pred = model(t_input)

        # 2. COMPUTE LOSS - חישוב שגיאה (compute error)
        loss = criterion(t_pred, t_target)

        # 3. ZERO GRADIENTS - איפוס לפני backward (reset before backward)
        # ⚠️ קריטי! בלי זה הגרדיאנטים נצברים (Critical! Without this gradients accumulate)
        optimizer.zero_grad()

        # 4. BACKWARD PASS - חישוב גרדיאנטים (compute gradients)
        loss.backward()

        # 5. UPDATE PARAMETERS - צעד אופטימיזציה (optimization step)
        optimizer.step()

        if epoch % 500 == 0:
            print(f'Epoch {epoch}, Loss {loss.item():.4f}')

    return model

# Usage:
# params = torch.tensor([1.0, 0.0], requires_grad=True)
# optimizer = torch.optim.Adam([params], lr=0.01)
# trained_model = training_loop(5000, model, optimizer, criterion, t_u, t_c)
```

### Manual Parameter Update (Without Optimizer)
<!-- Hebrew: לפעמים שימושי להבנה או למקרים מיוחדים: -->
Sometimes useful for understanding or special cases:

```python
learning_rate = 0.01

for epoch in range(n_epochs):
    # Forward
    prediction = w * x + b
    loss = mse_loss(prediction, target)

    # Backward
    loss.backward()

    # Manual update (must be in no_grad context!)
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    # Manual zero grad
    w.grad.zero_()
    b.grad.zero_()
```

## Data Normalization for Training

<!-- Hebrew: **זה קריטי!** אימון על נתונים לא מנורמלים כמעט תמיד נכשל. -->
**This is critical!** Training on unnormalized data almost always fails.

### Why Normalization Matters
```
Without Normalization:              With Normalization:
─────────────────────               ─────────────────────
Input: [35.7, 55.9, 58.2]          Input: [0.357, 0.559, 0.582]
       ↓                                  ↓
dL/dw = 2847.3 (huge!)             dL/dw = 2.8 (reasonable)
dL/db = 45.2   (much smaller)      dL/db = 4.5 (similar scale)
       ↓                                  ↓
w changes too fast                 Both parameters update smoothly
b barely changes                   Convergence is fast and stable
```

### Normalization Techniques
```python
# ============================================
# 1. Simple Scaling (Quick & Dirty)
# ============================================
t_un = t_u * 0.1  # Just multiply by a small constant

# ============================================
# 2. Standard Normalization (Recommended)
# ============================================
t_mean = t_u.mean()
t_std = t_u.std()
t_un = (t_u - t_mean) / t_std  # Z-score

# ============================================
# 3. Min-Max Scaling
# ============================================
t_min = t_u.min()
t_max = t_u.max()
t_un = (t_u - t_min) / (t_max - t_min)  # [0, 1] range

# ⚠️ זכור: אותה טרנספורמציה על Train ו-Test!
# Remember: Same transformation on Train and Test!
# Save mean/std from Train and use them on Test
```

### Temperature Conversion Example
```python
# בעיית המרת טמפרטורות: מצלסיוס לפרנהייט
# Temperature conversion problem: Celsius to Fahrenheit
# הקשר האמיתי: t_c = 0.5556 * t_f - 17.78
# The real relationship: t_c = 0.5556 * t_f - 17.78

# נתונים גולמיים (Raw data)
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9])  # Fahrenheit
t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0])     # Celsius

# ❌ ללא נרמול - נכשל! (Without normalization - fails!)
# הגרדיאנטים בסדרי גודל שונים, המודל לא מתכנס
# Gradients in different orders of magnitude, model doesn't converge

# ✅ עם נרמול - מצליח! (With normalization - succeeds!)
t_un = t_u * 0.1  # פשוט להכפיל ב-0.1 (Simply multiply by 0.1)
# עכשיו המודל מתכנס לערכים הנכונים: w≈5.56, b≈-17.78
# Now the model converges to correct values: w≈5.56, b≈-17.78
```

## Gradient Descent Variants

### Complete Enumeration vs Gradient Descent
| Approach | When to Use | Pros | Cons |
|----------|-------------|------|------|
| **Complete Enumeration** | Small and finite parameter space | Guarantees global minimum | Not practical for most cases |
| **Gradient Descent** | Large continuous space | Efficient, scalable | May get stuck in local minimum |

```python
# Complete Enumeration (for illustration only - not practical!)
best_loss = float('inf')
best_params = None

for w in torch.arange(-10, 10, 0.1):
    for b in torch.arange(-50, 50, 0.1):
        pred = w * t_un + b
        loss = mse_loss(pred, t_c)
        if loss < best_loss:
            best_loss = loss
            best_params = (w, b)

# 40,000 combinations for just two parameters!
# For a network with a million parameters - impossible
```

## Loss Functions Reference

| Task | Loss Function | Formula | PyTorch |
|------|--------------|---------|---------|
| **Regression** | MSE | $\frac{1}{n}\sum(y - \hat{y})^2$ | `nn.MSELoss()` |
| **Regression** | MAE | $\frac{1}{n}\sum\|y - \hat{y}\|$ | `nn.L1Loss()` |
| **Regression** | Huber | MSE for small errors, MAE for large | `nn.SmoothL1Loss()` |
| **Binary Classification** | BCE | $-[y\log(\hat{y}) + (1-y)\log(1-\hat{y})]$ | `nn.BCEWithLogitsLoss()` |
| **Multi-class** | Cross-Entropy | $-\sum y_i \log(\hat{y}_i)$ | `nn.CrossEntropyLoss()` |

```python
# Regression
criterion = nn.MSELoss()           # Standard
criterion = nn.L1Loss()            # Robust to outliers
criterion = nn.SmoothL1Loss()      # Best of both

# Classification
criterion = nn.BCEWithLogitsLoss()  # Binary (includes sigmoid)
criterion = nn.CrossEntropyLoss()   # Multi-class (includes softmax)
```

## Optimizers Reference

| Optimizer | When to Use | Key Parameters |
|-----------|-------------|----------------|
| **SGD** | Simple baseline, fine control | `lr`, `momentum`, `weight_decay` |
| **Adam** | Default choice, works well generally | `lr`, `betas`, `weight_decay` |
| **AdamW** | Better weight decay handling | Same as Adam |
| **RMSprop** | RNNs, non-stationary problems | `lr`, `alpha` |

### Adam vs AdamW (Important!)
<!-- Hebrew: בקוד בקורס נעשה שימוש ב-`AdamW` ולא ב-`Adam` הרגיל. -->
In course code, `AdamW` is used instead of regular `Adam`.
<!-- Hebrew: - **ההבדל:** `AdamW` מטפל נכון יותר ב-Weight Decay (Decoupled Weight Decay). -->
- **The difference:** `AdamW` handles Weight Decay correctly (Decoupled Weight Decay).
<!-- Hebrew: - **המלצה:** **העדף `AdamW` כברירת מחדל** אם ראית אותו בקורס או אם משתמשים ברגולריזציה. -->
- **Recommendation:** **Prefer `AdamW` as default** if you saw it in the course or when using regularization.

```python
# SGD with momentum
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam (classic - still works well)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# AdamW (recommended default - better weight decay handling)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

# Learning rate scheduler
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
```

## SGD Variants In-Depth

### Decision Logic: Choosing Optimization Strategy
```
Problem: בחירת אסטרטגיית אופטימיזציה (Choosing optimization strategy)
├─ If [Memory Constrained] → [SGD (Batch Size = 1)]
├─ If [Standard DL Task] → [Mini-Batch SGD (Batch Size > 1)]
├─ If [Getting Stuck / Slow Convergence] → [Add Momentum]
├─ If [Noisy Final Weights] → [Switch to ASGD]
└─ If [Complex Task, Want "Set and Forget"] → [Adam / AdamW]
```

### SGD Variants Comparison
| Variant | Formula | When to Use |
|---------|---------|-------------|
| **Vanilla SGD** | $\theta = \theta - \eta \nabla L$ | Rarely - too noisy, very slow |
| **Mini-Batch SGD** | Same, but gradient averaged over batch | Standard DL tasks |
| **SGD + Momentum** | $v_t = \alpha v_{t-1} + \eta \nabla L$; $\theta = \theta - v_t$ | Slow convergence, getting stuck |
| **Nesterov (NAG)** | Look-ahead momentum | Slightly better than vanilla momentum |
| **ASGD** | Averages weights over time | Better generalization at end |

### Code Examples
```python
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# ============================================
# 1. Vanilla SGD (Batch Size = 1)
# ============================================
# Defined by batch_size=1 in DataLoader
train_loader = DataLoader(dataset, batch_size=1, shuffle=True)
optimizer = optim.SGD(model.parameters(), lr=0.01)
# ⚠️ Very noisy! Use only when memory is extremely constrained

# ============================================
# 2. Mini-Batch SGD (Standard - Recommended)
# ============================================
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
optimizer = optim.SGD(model.parameters(), lr=0.01)
# ✅ Best balance between stability and speed

# ============================================
# 3. SGD with Momentum
# ============================================
# Based on formula: v(t) = α * v(t-1) + η * gradient
# "Momentum accumulator" from previous steps helps overcome local minima
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# ============================================
# 4. Nesterov Accelerated Gradient (NAG)
# ============================================
# "Looks ahead" - computes gradient from expected position after momentum update
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, nesterov=True)

# ============================================
# 5. Averaged SGD (ASGD)
# ============================================
# Averages weights over training - improves Generalization
optimizer = optim.ASGD(model.parameters(), lr=0.01, t0=1000)
# t0: when to start averaging (Warmup - let model stabilize first)
```

### Batch Size Effects
```
Batch Size = 1 (Pure SGD):
────────────────────────────
    ●
     ╲
      ●
       ╱
      ●
     ╲
    ●●───●──→ VERY NOISY PATH

Batch Size = 32 (Mini-Batch):
────────────────────────────
    ●
     ╲
      ●──●
          ╲
           ●──●──→ SMOOTHER PATH

Batch Size = N (Full Batch):
────────────────────────────
    ●
     ╲
      ●────●────●──→ SMOOTHEST (but slow per step)
```

### Momentum Intuition
```python
# Without momentum - each step affected only by current gradient
# With momentum - there's "momentum" from previous steps that helps:
#   1. Overcome local minima
#   2. Smooth noise
#   3. Accelerate along consistent directions

# Mathematical illustration:
# v(t) = 0.9 * v(t-1) + 0.01 * gradient
# θ = θ - v(t)

# Vector v "remembers" 90% of previous direction
# → If gradients are consistent in direction, speed increases
# → If gradients oscillate, they cancel out
```

### ASGD Warmup Strategy
```python
# ❌ Wrong: Start averaging from epoch 0
optimizer = optim.ASGD(model.parameters(), lr=0.01, t0=0)

# ✅ Correct: Let model stabilize first, then average
total_steps = len(train_loader) * num_epochs
warmup_steps = int(0.25 * total_steps)  # 25% warmup
optimizer = optim.ASGD(model.parameters(), lr=0.01, t0=warmup_steps)
```

### Manual Linear Warmup (Without Scheduler)
<!-- Hebrew: תבנית קוד למימוש Warmup ידני כשלא רוצים להשתמש ב-Scheduler מוכן: -->
Code template for manual Warmup implementation when not using a ready Scheduler:

```python
# ============================================
# Manual Linear Warmup Pattern (from course)
# ============================================
base_lr = 0.01
warmup_steps = 1000

for step, (x_batch, y_batch) in enumerate(train_loader):
    # Warmup: Linearly increase LR from 0 to base_lr
    if step < warmup_steps:
        lr = base_lr * step / warmup_steps
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    # Normal training step
    optimizer.zero_grad()
    loss = criterion(model(x_batch), y_batch)
    loss.backward()
    optimizer.step()
```

### SGD Variants Troubleshooting
<!-- Hebrew: Problem: התכנסות איטית מאוד (Slow Convergence) -->
Problem: Very slow convergence
<!-- Hebrew: → Cause: עדכונים רועשים מדי (SGD/MB-SGD) או צעדים קטנים מדי. -->
→ Cause: Updates too noisy (SGD/MB-SGD) or steps too small.
<!-- Hebrew: → Fix: הגדל את ה-Batch Size או הוסף Momentum (0.9). -->
→ Fix: Increase Batch Size or add Momentum (0.9).

<!-- Hebrew: Problem: המודל נתקע בביצועים בינוניים (Local Minima) -->
Problem: Model stuck at medium performance (Local Minima)
<!-- Hebrew: → Cause: הגרדיאנט המקומי קרוב ל-0, והעדכון נעצר. -->
→ Cause: Local gradient close to 0, update stops.
<!-- Hebrew: → Fix: השתמש ב-Momentum כדי לנצל את "התנע" ולהמשיך לנוע. -->
→ Fix: Use Momentum to leverage "momentum" and keep moving.

<!-- Hebrew: Problem: גרף ה-Loss "קופצני" (Oscillating) -->
Problem: Loss graph "jumpy" (Oscillating)
<!-- Hebrew: → Cause: Batch קטן מדי או LR גבוה מדי. -->
→ Cause: Batch too small or LR too high.
<!-- Hebrew: → Fix: הגדל Batch Size או הקטן LR. -->
→ Fix: Increase Batch Size or decrease LR.

<!-- Hebrew: Problem: Generalization גרוע (גבוה ב-Test) -->
Problem: Poor Generalization (high on Test)
<!-- Hebrew: → Cause: המודל התכנס לפרמטרים "חדים" שלא מכלילים טוב. -->
→ Cause: Model converged to "sharp" parameters that don't generalize well.
<!-- Hebrew: → Fix: נסה ASGD עם Warmup מתאים. -->
→ Fix: Try ASGD with appropriate Warmup.

## Key Parameters
| Parameter | Values | When to Change |
|-----------|--------|----------------|
| **Learning Rate** ($\eta$) | 0.001-0.1 | Increase if learning slowly, decrease if Loss jumps |
| **Batch Size** | 16-256 | Increase for speed improvement, decrease if OOM |
| **Epochs** | 10-1000 | Use Early Stopping instead of fixed number |
| **Hidden Dim** | 32-512 | Increase for more complex models |
| **Weight Decay** | 0-0.1 | Increase to prevent Overfitting |

## Troubleshooting

<!-- Hebrew: Problem: ה-Loss לא יורד (מודל לא לומד) -->
Problem: Loss doesn't decrease (model not learning)
<!-- Hebrew: → Cause: Learning rate גבוה מדי / נמוך מדי. -->
→ Cause: Learning rate too high / too low.
<!-- Hebrew: → Fix: נסה טווח של LR (למשל 0.1, 0.01, 0.001, 0.0001). -->
→ Fix: Try a range of LR (e.g., 0.1, 0.01, 0.001, 0.0001).

<!-- Hebrew: Problem: Loss יורד באימון אבל עולה בולידציה -->
Problem: Loss decreases in training but increases in validation
<!-- Hebrew: → Cause: Overfitting - המודל מתאים לרעש באימון. -->
→ Cause: Overfitting - model fits noise in training.
<!-- Hebrew: → Fix: הוסף Dropout, Weight Decay, או Early Stopping. -->
→ Fix: Add Dropout, Weight Decay, or Early Stopping.

<!-- Hebrew: Problem: Loss קופץ (Oscillating) -->
Problem: Loss jumps (Oscillating)
<!-- Hebrew: → Cause: Learning rate גבוה מדי. -->
→ Cause: Learning rate too high.
<!-- Hebrew: → Fix: הקטן LR ב-factor של 10. -->
→ Fix: Decrease LR by a factor of 10.

<!-- Hebrew: Problem: Loss תקוע (Plateau) -->
Problem: Loss stuck (Plateau)
<!-- Hebrew: → Cause: מינימום לוקאלי או LR נמוך מדי. -->
→ Cause: Local minimum or LR too low.
<!-- Hebrew: → Fix: השתמש ב-Learning Rate Scheduler או Momentum. -->
→ Fix: Use Learning Rate Scheduler or Momentum.

Problem: NaN in results
<!-- Hebrew: → Cause: Exploding gradients או חלוקה באפס. -->
→ Cause: Exploding gradients or division by zero.
<!-- Hebrew: → Fix: הוסף Gradient Clipping או בדוק את הדאטה. -->
→ Fix: Add Gradient Clipping or check the data.

<!-- Hebrew: Problem: Loss "מתפוצץ" או עולה במהירות -->
Problem: Loss "explodes" or rises rapidly
<!-- Hebrew: → Cause: Learning rate גבוה מדי או נתונים לא מנורמלים. -->
→ Cause: Learning rate too high or unnormalized data.
<!-- Hebrew: → Fix: הקטן LR ובצע נרמול לקלט. -->
→ Fix: Decrease LR and normalize input.

<!-- Hebrew: Problem: גרדיאנטים בסדרי גודל שונים (dL/dw ענק, dL/db קטן) -->
Problem: Gradients in different orders of magnitude (dL/dw huge, dL/db small)
<!-- Hebrew: → Cause: סקלות שונות של משתני הקלט. -->
→ Cause: Different scales of input variables.
<!-- Hebrew: → Fix: נרמול הנתונים כדי להביא את כולם לאותו סדר גודל. -->
→ Fix: Normalize data to bring all to same order of magnitude.

<!-- Hebrew: Problem: הגרדיאנטים גדלים בכל איטרציה -->
Problem: Gradients grow every iteration
<!-- Hebrew: → Cause: שכחה של `zero_grad()`. ב-PyTorch הגרדיאנטים נצברים כברירת מחדל. -->
→ Cause: Forgetting `zero_grad()`. In PyTorch gradients accumulate by default.
<!-- Hebrew: → Fix: הוסף `optimizer.zero_grad()` או `params.grad.zero_()` בתחילת כל איטרציה. -->
→ Fix: Add `optimizer.zero_grad()` or `params.grad.zero_()` at start of each iteration.

```python
# Gradient Clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

## Detecting Overfit vs Underfit

```python
def diagnose_fit(train_losses, val_losses):
    """
    Diagnose model fitting based on learning curves.
    """
    final_train = train_losses[-1]
    final_val = val_losses[-1]
    gap = final_val - final_train

    if final_train > 0.5 and final_val > 0.5:
        print("UNDERFIT: Both losses high")
        print("   → Increase model capacity")
        print("   → Train longer")
        print("   → Better features")
    elif gap > 0.2:
        print("OVERFIT: Large train-val gap")
        print("   → Add regularization (dropout, weight decay)")
        print("   → Get more training data")
        print("   → Reduce model complexity")
    else:
        print("GOOD FIT: Low loss, small gap")

# Visualize learning curves
import matplotlib.pyplot as plt

def plot_learning_curves(history):
    plt.figure(figsize=(10, 4))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Learning Curves')
    plt.show()

# ============================================
# Log Loss Visualization (טיפ מהקורס / tip from course)
# ============================================
# כשה-Loss מתכנס לערכים קטנים, קשה לראות פרטים בגרף רגיל.
# When Loss converges to small values, hard to see details in regular graph.
# פתרון: השתמש ב-Log scale לראות את ההתכנסות בפרטים.
# Solution: Use Log scale to see convergence details.

def plot_log_loss(losses):
    """Plot loss in log scale for better visibility of convergence details."""
    plt.figure(figsize=(10, 4))
    plt.plot(torch.log(torch.tensor(losses)))
    plt.xlabel('Epoch')
    plt.ylabel('Log(Loss)')
    plt.title('Log Loss - Better for small values')
    plt.show()

# או פשוט (or simply):
# plt.plot(torch.log(torch.tensor(losses)))
```

## Regularization Techniques

| Technique | How it Works | PyTorch Implementation |
|-----------|--------------|------------------------|
| **L2 (Weight Decay)** | Penalizes large weights | `optimizer = Adam(..., weight_decay=0.01)` |
| **Dropout** | Randomly turns off neurons | `nn.Dropout(p=0.5)` |
| **Early Stopping** | Stops when Val loss rises | Manual implementation |
| **Batch Normalization** | Normalizes layer outputs | `nn.BatchNorm1d(features)` |
| **Data Augmentation** | Increases synthetic data | `torchvision.transforms` |

```python
class RegularizedModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout_rate=0.3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),  # Batch normalization
            nn.ReLU(),
            nn.Dropout(dropout_rate),     # Dropout
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.layers(x)
```

## Advanced Debugging & Visualization Tools

### 1. Visualizing Loss Landscape (Grid Search)
<!-- Hebrew: כשהמודל לא מתכנס, שימושי למפות את "השטח" כדי להבין אם אנחנו במינימום מקומי או בעמק שטוח: -->
When the model doesn't converge, useful to map the "terrain" to understand if we're in a local minimum or flat valley:

```python
import torch
import matplotlib.pyplot as plt

def visualize_loss_landscape(t_u, t_c, model_fn, loss_fn,
                             w_range=(0, 5, 50), b_range=(-100, 100, 101)):
    """
    Create a 2D visualization of the loss landscape.
    Useful for debugging convergence issues.
    """
    # יצירת רשת של פרמטרים לבדיקה (Create parameter grid for testing)
    w_vals = torch.linspace(*w_range)
    b_vals = torch.linspace(*b_range)
    w_grid, b_grid = torch.meshgrid(w_vals, b_vals, indexing='ij')

    # חישוב Loss לכל נקודה ברשת (Brute Force with Broadcasting)
    # Compute Loss for each grid point
    # Shape: [w_points, b_points, data_points]
    t_p_grid = (w_grid.unsqueeze(-1) * t_u.unsqueeze(0).unsqueeze(0) +
                b_grid.unsqueeze(-1))

    # Loss per grid point
    loss_grid = torch.mean(
        (t_p_grid - t_c.unsqueeze(0).unsqueeze(0))**2,
        dim=-1
    )

    # ציור מפת חום (Heatmap) / Draw heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Contour plot
    ax1 = axes[0]
    contour = ax1.contourf(w_grid.numpy(), b_grid.numpy(),
                           loss_grid.numpy(), levels=50, cmap='viridis')
    ax1.set_xlabel('w')
    ax1.set_ylabel('b')
    ax1.set_title('Loss Landscape (Contour)')
    plt.colorbar(contour, ax=ax1)

    # Find minimum
    min_idx = loss_grid.argmin()
    min_w_idx, min_b_idx = min_idx // loss_grid.shape[1], min_idx % loss_grid.shape[1]
    ax1.scatter(w_vals[min_w_idx], b_vals[min_b_idx], c='red', s=100, marker='*')

    # 3D surface
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot_surface(w_grid.numpy(), b_grid.numpy(),
                     loss_grid.numpy(), cmap='viridis', alpha=0.8)
    ax2.set_xlabel('w')
    ax2.set_ylabel('b')
    ax2.set_zlabel('Loss')
    ax2.set_title('Loss Landscape (3D)')

    plt.tight_layout()
    plt.show()

    # Return minimum found
    return w_vals[min_w_idx].item(), b_vals[min_b_idx].item(), loss_grid.min().item()

# Usage:
# best_w, best_b, min_loss = visualize_loss_landscape(t_u, t_c, model, mse_loss)
# print(f"Grid search found: w={best_w:.3f}, b={best_b:.3f}, loss={min_loss:.3f}")
```

### 2. Gradient Checking (Numerical Gradient)
<!-- Hebrew: כיצד לוודא שה-Autograd או הנגזרת הידנית נכונים? מחשבים את השיפוע "ידנית" על ידי הזזה זעירה (δ) של הפרמטר. -->
How to verify that Autograd or manual derivative is correct? Compute the slope "manually" by tiny shift (δ) of the parameter.

<!-- Hebrew: **זהו כלי הזהב ל-Unit Testing של שכבות חדשות!** -->
**This is the gold tool for Unit Testing new layers!**

**Technique:** $\frac{df}{dw} \approx \frac{f(w+\delta) - f(w-\delta)}{2\delta}$

```python
def numerical_gradient(loss_fn, model_fn, t_u, t_c, w, b, delta=1e-4):
    """
    Compute numerical gradient for verification.
    Use this to test custom backward implementations.
    """
    # dL/dw
    loss_w_plus = loss_fn(model_fn(t_u, w + delta, b), t_c)
    loss_w_minus = loss_fn(model_fn(t_u, w - delta, b), t_c)
    grad_w = (loss_w_plus - loss_w_minus) / (2 * delta)

    # dL/db
    loss_b_plus = loss_fn(model_fn(t_u, w, b + delta), t_c)
    loss_b_minus = loss_fn(model_fn(t_u, w, b - delta), t_c)
    grad_b = (loss_b_plus - loss_b_minus) / (2 * delta)

    return grad_w, grad_b

def verify_gradients(params, t_u, t_c, loss_fn, model_fn, rtol=1e-4):
    """
    Verify PyTorch autograd against numerical gradients.
    Critical for debugging custom layers!
    """
    # Compute analytical gradients (autograd)
    params.grad = None
    pred = model_fn(t_u, *params)
    loss = loss_fn(pred, t_c)
    loss.backward()
    analytical_grads = params.grad.clone()

    # Compute numerical gradients
    numerical_grads = numerical_gradient(
        loss_fn, model_fn, t_u, t_c,
        params[0].item(), params[1].item()
    )

    # Compare
    print("Gradient Verification:")
    print(f"  Analytical: {analytical_grads.tolist()}")
    print(f"  Numerical:  {list(numerical_grads)}")

    for i, (a, n) in enumerate(zip(analytical_grads, numerical_grads)):
        diff = abs(a.item() - n)
        rel_diff = diff / max(abs(a.item()), abs(n), 1e-8)
        status = "PASS" if rel_diff < rtol else "FAIL"
        print(f"  Param {i}: diff={diff:.2e}, rel_diff={rel_diff:.2e} {status}")

    return all(abs(a.item() - n) / max(abs(a.item()), abs(n), 1e-8) < rtol
               for a, n in zip(analytical_grads, numerical_grads))

# Usage:
# is_correct = verify_gradients(params, t_u, t_c, mse_loss, linear_model)
```

### 3. Correct Inference Pipeline (Normalization Consistency)
<!-- Hebrew: **טעות קריטית נפוצה:** נרמול נתוני האימון, אך שכחה לנרמל את הקלט בזמן חיזוי (Inference) באותה צורה בדיוק! -->
**Common critical mistake:** Normalizing training data, but forgetting to normalize input during inference in exactly the same way!

```python
class NormalizedModel:
    """
    Wrapper that handles normalization consistently for train and inference.
    """
    def __init__(self, model_fn):
        self.model_fn = model_fn
        self.train_mean = None
        self.train_std = None
        self.params = None

    def fit(self, t_u, t_c, optimizer, criterion, n_epochs=1000):
        """Train the model, saving normalization statistics."""
        # שמירת סטטיסטיקות מה-Training Set (Save statistics from Training Set)
        self.train_mean = t_u.mean()
        self.train_std = t_u.std()

        # נרמול הדאטה (Normalize data)
        t_u_normalized = (t_u - self.train_mean) / self.train_std

        # Training loop
        for epoch in range(n_epochs):
            pred = self.model_fn(t_u_normalized, *self.params)
            loss = criterion(pred, t_c)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        return self

    def predict(self, t_u_new):
        """
        Make predictions on new data.
        ⚠️ חובה להשתמש ב-mean/std של האימון! (Must use training mean/std!)
        """
        if self.train_mean is None:
            raise ValueError("Model must be fit before predict!")

        # נרמול עם סטטיסטיקות האימון (לא לחשב חדש!)
        # Normalize with training statistics (don't compute new!)
        t_u_normalized = (t_u_new - self.train_mean) / self.train_std

        with torch.no_grad():
            return self.model_fn(t_u_normalized, *self.params)

# Simple usage pattern:
# Step 1: Save statistics during training
train_mean = t_u.mean()
train_std = t_u.std()

# Step 2: Train with normalized data
t_u_normalized = (t_u - train_mean) / train_std
# ... training loop ...

# Step 3: Inference - use SAME statistics!
t_u_new = torch.tensor([10.0, 20.0, 30.0])
t_u_new_normalized = (t_u_new - train_mean) / train_std  # Correct!
# NOT: (t_u_new - t_u_new.mean()) / t_u_new.std()        # Wrong!
prediction = model(t_u_new_normalized, *params)

# ============================================
# Exact pattern from course notebooks:
# ============================================
# שימוש בממוצע וסטייה שנשמרו מהאימון (t_u.mean, t_u.std)
# Using mean and std saved from training
# ולא חישוב מחדש על הנתונים החדשים (t_us)
# and not computing new on new data
t_ps = model(t_u=(t_us - t_u.mean()) / t_u.std(), w=w, b=b)
```

### 4. Alternative Solvers (Non-Gradient)
<!-- Hebrew: לבעיות קטנות או לא גזירות, לפעמים עדיף להשתמש באלגוריתמים קלאסיים שאינם דורשים גרדיאנטים: -->
For small or non-differentiable problems, sometimes better to use classic algorithms that don't require gradients:

```python
import numpy as np
from scipy import optimize

def alternative_solvers(loss_func_numpy, initial_guess, t_u_np, t_c_np):
    """
    Non-gradient optimization methods for small problems or non-differentiable losses.
    """
    results = {}

    # 1. Nelder-Mead (Simplex) - no gradients needed
    result_nm = optimize.minimize(
        loss_func_numpy,
        x0=initial_guess,
        args=(t_u_np, t_c_np),
        method='Nelder-Mead'
    )
    results['Nelder-Mead'] = result_nm.x

    # 2. Powell - no gradients, good for noisy functions
    result_powell = optimize.minimize(
        loss_func_numpy,
        x0=initial_guess,
        args=(t_u_np, t_c_np),
        method='Powell'
    )
    results['Powell'] = result_powell.x

    # 3. L-BFGS-B - quasi-Newton, very efficient
    result_lbfgs = optimize.minimize(
        loss_func_numpy,
        x0=initial_guess,
        args=(t_u_np, t_c_np),
        method='L-BFGS-B'
    )
    results['L-BFGS-B'] = result_lbfgs.x

    # 4. fmin - classic simplex (legacy but simple)
    result_fmin = optimize.fmin(
        func=loss_func_numpy,
        x0=initial_guess,
        args=(t_u_np, t_c_np),
        disp=False
    )
    results['fmin'] = result_fmin

    return results

# Example loss function for scipy (numpy-based)
def mse_loss_numpy(params, t_u, t_c):
    w, b = params
    pred = w * t_u + b
    return np.mean((pred - t_c)**2)

# Usage:
# t_u_np = t_u.numpy()
# t_c_np = t_c.numpy()
# solutions = alternative_solvers(mse_loss_numpy, (1.0, 0.0), t_u_np, t_c_np)
# for method, params in solutions.items():
#     print(f"{method}: w={params[0]:.4f}, b={params[1]:.4f}")
```

**When to Use Alternative Solvers:**
| Scenario | Recommended Solver |
|----------|-------------------|
| Small problem, no gradients | `Nelder-Mead` |
| Noisy loss function | `Powell` |
| Need bounds on parameters | `L-BFGS-B` |
| Quick sanity check | `scipy.optimize.fmin` |
| Large scale, differentiable | Stick with PyTorch + Adam |

## Critical Pitfalls

<!-- Hebrew: ⚠️ **Memorization vs Learning (Overfitting):** -->
**Memorization vs Learning (Overfitting):**
<!-- Hebrew: למה קורה: המודל "זוכר" את הדאטה במקום ללמוד את התהליך שיצר אותו. -->
Why it happens: Model "memorizes" data instead of learning the process that generated it.
<!-- Hebrew: תוצאה: ביצועים מצוינים באימון, כישלון בטסט. -->
Result: Excellent training performance, failure on test.
<!-- Hebrew: איך להימנע: השתמש ב-Train/Val/Test split, הוסף רגולריזציה, עקוב אחר Learning Curves. -->
How to avoid: Use Train/Val/Test split, add regularization, follow Learning Curves.

<!-- Hebrew: ⚠️ **Lack of Signal (Bad Loss Function):** -->
**Lack of Signal (Bad Loss Function):**
<!-- Hebrew: למה קורה: שימוש במדד הצלחה שלא נותן כיוון לשיפור. -->
Why it happens: Using a success metric that doesn't provide direction for improvement.
<!-- Hebrew: תוצאה: הגרדיאנטים לא מספקים מידע שימושי. -->
Result: Gradients don't provide useful information.
<!-- Hebrew: איך להימנע: השתמש ב-Loss function מתאים למשימה (MSE לרגרסיה, CE לקלסיפיקציה). -->
How to avoid: Use appropriate Loss function for task (MSE for regression, CE for classification).

<!-- Hebrew: ⚠️ **Forgetting to set model.train()/eval():** -->
**Forgetting to set model.train()/eval():**
<!-- Hebrew: למה קורה: Dropout ו-BatchNorm מתנהגים שונה באימון ובהערכה. -->
Why it happens: Dropout and BatchNorm behave differently in training and evaluation.
<!-- Hebrew: תוצאה: תוצאות הערכה לא עקביות. -->
Result: Inconsistent evaluation results.
<!-- Hebrew: איך להימנע: תמיד `model.train()` לפני אימון, `model.eval()` לפני הערכה. -->
How to avoid: Always `model.train()` before training, `model.eval()` before evaluation.

<!-- Hebrew: ⚠️ **Not zeroing gradients:** -->
**Not zeroing gradients:**
<!-- Hebrew: למה קורה: PyTorch צובר גרדיאנטים כברירת מחדל. -->
Why it happens: PyTorch accumulates gradients by default.
<!-- Hebrew: תוצאה: גרדיאנטים מצטברים משגיאות קודמות. -->
Result: Gradients accumulate from previous errors.
<!-- Hebrew: איך להימנע: תמיד `optimizer.zero_grad()` בתחילת כל step. -->
How to avoid: Always `optimizer.zero_grad()` at start of each step.

<!-- Hebrew: ⚠️ **Accumulating Gradients (הסבר מעמיק):** -->
**Accumulating Gradients (Deep Explanation):**
<!-- Hebrew: למה קורה: ב-PyTorch, כל קריאה ל-`backward()` **מוסיפה** את הגרדיאנטים לערכים הקיימים. -->
Why it happens: In PyTorch, each call to `backward()` **adds** gradients to existing values.
<!-- Hebrew: תוצאה: צעדים ענקיים בכיוון לא נכון, Loss מתפוצץ או מתנהג מוזר. -->
Result: Huge steps in wrong direction, Loss explodes or behaves strangely.
<!-- Hebrew: איך להימנע: -->
How to avoid:
```python
# ❌ Wrong - gradients accumulate!
for epoch in range(epochs):
    loss = compute_loss()
    loss.backward()  # Adds to existing gradients!
    optimizer.step()

# ✅ Correct - zero gradients first
for epoch in range(epochs):
    optimizer.zero_grad()  # Reset to zero
    loss = compute_loss()
    loss.backward()
    optimizer.step()
```

<!-- Hebrew: ⚠️ **Unnormalized Data:** -->
**Unnormalized Data:**
<!-- Hebrew: למה קורה: אימון על נתונים גולמיים (למשל טמפרטורות 35.7, 55.9 מעלות). -->
Why it happens: Training on raw data (e.g., temperatures 35.7, 55.9 degrees).
<!-- Hebrew: תוצאה: גרדיאנטים עצומים עבור המשקולות לעומת ה-Bias, מה שתוקע את האימון. -->
Result: Huge gradients for weights compared to Bias, which stalls training.
<!-- Hebrew: איך להימנע: **תמיד** נרמל את הקלט לפני אימון: -->
How to avoid: **Always** normalize input before training:
```python
# Option 1: Simple scaling
t_normalized = t_input * 0.1

# Option 2: Z-score (recommended)
t_normalized = (t_input - t_input.mean()) / t_input.std()
```

<!-- Hebrew: ⚠️ **Using .item() inside training loop:** -->
**Using .item() inside training loop:**
<!-- Hebrew: למה קורה: `loss.item()` ממיר ל-Python scalar ושובר את ה-computation graph. -->
Why it happens: `loss.item()` converts to Python scalar and breaks computation graph.
<!-- Hebrew: תוצאה: לא נורא אם רק להדפסה, אבל בלבול נפוץ. -->
Result: Not terrible if only for printing, but common confusion.
<!-- Hebrew: איך להימנע: השתמש ב-`.item()` רק להדפסה/לוגינג, לא לחישובים נוספים. -->
How to avoid: Use `.item()` only for printing/logging, not for additional computations.

<!-- Hebrew: ⚠️ **Batch Size קטן מדי ב-Mini-Batch SGD:** -->
**Batch Size too small in Mini-Batch SGD:**
<!-- Hebrew: למה קורה: שימוש ב-batch_size=1 או קטן מאוד (2-4). -->
Why it happens: Using batch_size=1 or very small (2-4).
<!-- Hebrew: תוצאה: רעש קיצוני בגרדיאנטים, מאבד את יתרון היציבות של Mini-Batch. -->
Result: Extreme noise in gradients, loses stability advantage of Mini-Batch.
<!-- Hebrew: איך להימנע: התחל עם batch_size=32 והתאם לפי הזיכרון הזמין. אם חייבים batch קטן (מגבלת זיכרון), הוסף Momentum. -->
How to avoid: Start with batch_size=32 and adjust based on available memory. If small batch required (memory constraint), add Momentum.

<!-- Hebrew: ⚠️ **Inference Normalization Mismatch (קריטי!):** -->
**Inference Normalization Mismatch (Critical!):**
<!-- Hebrew: למה קורה: נרמול דאטה האימון עם `mean`/`std` אחד, ונרמול דאטה חדש עם סטטיסטיקות שלו. -->
Why it happens: Normalizing training data with one `mean`/`std`, and normalizing new data with its own statistics.
<!-- Hebrew: תוצאה: המודל מקבל קלט בסקאלה שונה ממה שהתאמן עליו - חיזויים שגויים לגמרי! -->
Result: Model receives input in different scale than what it trained on - completely wrong predictions!
<!-- Hebrew: איך להימנע: **תמיד** שמור את ה-`mean` וה-`std` מה-Training Set והשתמש בהם על כל קלט חדש: -->
How to avoid: **Always** save `mean` and `std` from Training Set and use them on all new input:
```python
# ❌ Wrong - computing new statistics
t_pred = model((t_new - t_new.mean()) / t_new.std())

# ✅ Correct - using training statistics
t_pred = model((t_new - train_mean) / train_std)
```

<!-- Hebrew: ⚠️ **StandardScaler fit_transform vs transform (קריטי!):** -->
**StandardScaler fit_transform vs transform (Critical!):**
<!-- Hebrew: למה קורה: שימוש ב-`fit_transform` גם על דאטה הטסט. -->
Why it happens: Using `fit_transform` also on test data.
<!-- Hebrew: תוצאה: דליפת מידע (data leakage) - הטסט משפיע על הנרמול! -->
Result: Data leakage - test affects normalization!
<!-- Hebrew: איך להימנע: **תמיד** `fit_transform` רק על train, `transform` על test: -->
How to avoid: **Always** `fit_transform` only on train, `transform` on test:
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# ✅ CORRECT Pattern - from Professor's notebook!
X_train = scaler.fit_transform(X_train)  # Fit AND transform on training
X_test = scaler.transform(X_test)        # ONLY transform on test!

# ❌ WRONG - data leakage!
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)    # NO! This fits new statistics!
```

## vs Alternatives
| This | Alternative | Prefer This When | Prefer Alt When |
|------|-------------|------------------|-----------------|
| **Data-Driven Model** | **Analytical Solver** | Relationships complex and unknown (Black Box) | Physics laws are known and simple |
| **Neural Network** | **Linear Regression** | Non-linear relationships, lots of data | Linear relationships, little data, interpretation important |
| **Gradient Descent** | **Closed-form Solution** | Complex models, large data | Simple linear regression (Normal Equation) |
| **Mini-Batch SGD** | **SGD (Batch=1)** | Almost always (efficiency and stability) | Extremely memory constrained |
| **SGD + Momentum** | **Mini-Batch SGD** | Graph "jumpy" or stuck | Model simple and converges easily |
| **Adam** | **SGD + Momentum** | Want "set and forget" | Fine control over LR, very large models |
| **ASGD** | **SGD** | Need high final accuracy (Generalization) | Simple and fast solution without history |

---

## Optimizer Selection & Normalization Impact

### Available PyTorch Optimizers

```python
import torch.optim
[opt for opt in dir(torch.optim) if opt[0].isupper()]
# Output:
# ['ASGD', 'Adadelta', 'Adafactor', 'Adagrad', 'Adam', 'AdamW',
#  'Adamax', 'LBFGS', 'NAdam', 'RAdam', 'RMSprop', 'Rprop',
#  'SGD', 'SparseAdam']
```

### Adam vs SGD - Quick Comparison

| Optimizer | Pros | Cons | Default LR |
|-----------|------|------|------------|
| **SGD** | Simple, well-understood | Requires careful LR tuning | 0.01 |
| **SGD+Momentum** | Smoother convergence | One more hyperparameter | 0.01, momentum=0.9 |
| **Adam** | Adaptive, "just works" | May not generalize as well | 0.001 |
| **AdamW** | Better generalization | Slightly more complex | 0.001 |

### Normalization Impact on Convergence (from notebooks!)

**Same problem, same optimizer (Adam), different normalization:**

```python
# Without normalization → ~15,000-20,000 epochs to converge
optimizer = torch.optim.Adam([params], lr=0.01)
training_loop(epochs=20000, t_u=t_u, ...)  # Raw data
# Loss at 5000: 30.34
# Loss at 15000: 2.93  # Finally converged!

# With 0.1*t_u → ~5,000 epochs
training_loop(epochs=5000, t_u=0.1*t_u, ...)
# Loss at 5000: 2.93  # Already converged!

# With z-score → ~5,000 epochs (recommended)
t_normalized = (t_u - t_u.mean()) / t_u.std()
training_loop(epochs=5000, t_u=t_normalized, ...)
# Loss at 5000: 3.03  # Converged!
```

<!-- Hebrew: **תובנה קריטית:** Adam "חכם" מספיק להתכנס גם בלי נרמול - אבל **3x-4x יותר איטי**! -->
**Critical insight:** Adam is "smart" enough to converge even without normalization - but **3x-4x slower**!

### Quick Optimizer Selection

```
What's your situation?
├── First try / Quick experiment → Adam (lr=0.001)
├── Training is unstable → SGD + Momentum (lr=0.01, momentum=0.9)
├── Need best generalization → AdamW with weight_decay
├── Memory constrained → SGD (less state to store)
└── Fine-tuning pretrained → Lower LR (1e-5 to 1e-4)
```

### Optimizer Setup Patterns

```python
import torch.optim as optim

# Pattern 1: Simple Adam (most common)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Pattern 2: AdamW with weight decay (regularization)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

# Pattern 3: SGD with momentum (classic)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Pattern 4: Different LR for different layers (fine-tuning)
optimizer = optim.Adam([
    {'params': model.backbone.parameters(), 'lr': 1e-5},   # Pretrained: low LR
    {'params': model.classifier.parameters(), 'lr': 1e-3}  # New layers: higher LR
])
```

---

## Real Example from Course
<!-- Hebrew: **Scenario:** מודל הכבידה (Gravity) - $h(t) = \frac{1}{2}gt^2$ -->
**Scenario:** Gravity model - $h(t) = \frac{1}{2}gt^2$
<!-- Hebrew: → **Approach:** הנחת פונקציה פיזיקלית וניסיון למצוא את $g$ מתוך מדידות. -->
→ **Approach:** Assuming physical function and trying to find $g$ from measurements.
→ **Result:**
<!-- Hebrew:   - אם $g$ אופטימלי (קו ירוק), העקומה עוברת דרך הנקודות. -->
  - If $g$ optimal (green line), curve passes through points.
<!-- Hebrew:   - אם $g$ שגוי (קו אדום/כחול), יש סטייה שיטתית. -->
  - If $g$ wrong (red/blue line), there's systematic deviation.
<!-- Hebrew: → **Lesson:** המודל הוא רק קירוב ("Imitates the process"), הדיוק תלוי בפרמטרים. תהליך האופטימיזציה מכייל את הפרמטרים להתאמה מיטבית לדאטה. -->
→ **Lesson:** Model is only approximation ("Imitates the process"), accuracy depends on parameters. Optimization process calibrates parameters for best fit to data.

<!-- Hebrew: **Scenario:** השוואת מסלולי התכנסות (Optimization Trajectories) -->
**Scenario:** Comparing convergence paths (Optimization Trajectories)
<!-- Hebrew: → **Approach:** הרצת SGD (אדום), Mini-Batch (ירוק) ו-Batch מלא (כחול) על אותה בעיה. -->
→ **Approach:** Running SGD (red), Mini-Batch (green) and Full Batch (blue) on same problem.
→ **Result:**
<!-- Hebrew:   - SGD (אדום): מזגזג בטירוף, לוקח הרבה צעדים. -->
  - SGD (red): Zigzags wildly, takes many steps.
<!-- Hebrew:   - Mini-Batch (ירוק): יציב יותר, עדיין רועש מעט. -->
  - Mini-Batch (green): More stable, still slightly noisy.
<!-- Hebrew:   - Full Batch (כחול): חלק לחלוטין, אך כל צעד יקר. -->
  - Full Batch (blue): Completely smooth, but each step expensive.
<!-- Hebrew: → **Lesson:** Mini-Batch הוא הפשרה הטובה ביותר – מתקדם מהר לכיוון המינימום בלי "ללכת לאיבוד". -->
→ **Lesson:** Mini-Batch is the best compromise - advances quickly toward minimum without "getting lost".

## Quick Checklist
<!-- Hebrew: □ הגדרת Model Architecture (Assumption) -->
- [ ] Defined Model Architecture (Assumption)
<!-- Hebrew: □ בחרת Loss Function מתאים (Criterion) -->
- [ ] Chose appropriate Loss Function (Criterion)
<!-- Hebrew: □ הגדרת Optimizer (Search Algorithm) -->
- [ ] Defined Optimizer (Search Algorithm)
<!-- Hebrew: □ הגדרת `requires_grad=True` לפרמטרים שצריכים להתעדכן -->
- [ ] Set `requires_grad=True` for parameters that need updating
<!-- Hebrew: □ נרמלת את הנתונים (Input Normalization) -->
- [ ] Normalized data (Input Normalization)
<!-- Hebrew: □ **שמרת** את ה-mean/std מה-Training לשימוש ב-Inference -->
- [ ] **Saved** mean/std from Training for use in Inference
<!-- Hebrew: □ פיצלת לـ Train/Val/Test -->
- [ ] Split to Train/Val/Test
<!-- Hebrew: □ הגדרת batch_size > 1 ב-DataLoader (לפחות 16-32) -->
- [ ] Set batch_size > 1 in DataLoader (at least 16-32)
<!-- Hebrew: □ הוספת `model.train()` ו-`model.eval()` במקומות הנכונים -->
- [ ] Added `model.train()` and `model.eval()` in correct places
<!-- Hebrew: □ זוכר `optimizer.zero_grad()` **לפני** backward -->
- [ ] Remember `optimizer.zero_grad()` **before** backward
<!-- Hebrew: □ סדר נכון: forward → loss → zero_grad → backward → step -->
- [ ] Correct order: forward → loss → zero_grad → backward → step
<!-- Hebrew: □ מעקב אחר Train Loss ו-Val Loss (Learning Curves) -->
- [ ] Tracking Train Loss and Val Loss (Learning Curves)
<!-- Hebrew: □ אם התכנסות איטית - הוסף Momentum (0.9) -->
- [ ] If slow convergence - add Momentum (0.9)
<!-- Hebrew: □ יישמת Early Stopping או שמירת מודל טוב ביותר -->
- [ ] Implemented Early Stopping or best model saving
<!-- Hebrew: □ בדקת Overfit vs Underfit ויזואלית -->
- [ ] Checked Overfit vs Underfit visually
<!-- Hebrew: □ הוספת רגולריזציה במידת הצורך -->
- [ ] Added regularization as needed

---

## Gradient Descent from First Principles (Course Notebooks)

### The Fundamental Intuition

**The gradient tells you which direction to move:**
- If $\frac{dC(x)}{dx} < 0$ → x is too small → **increase** x
- If $\frac{dC(x)}{dx} > 0$ → x is too large → **decrease** x

**Update rule:** $x_{new} = x_{old} - lr \cdot \frac{dC}{dx}$

The minus sign means: "go opposite to the gradient direction"

### Manual Gradient Computation (Finite Differences)

**Course pattern - computing gradients WITHOUT autograd:**

```python
def model(t_u, w, b):
    """Linear model: t_c = w * t_u + b"""
    return w * t_u + b

def loss_fnc(t_u, t_c, w, b):
    """MSE Loss"""
    return torch.mean((model(t_u, w, b) - t_c) ** 2)

# ============================================
# Numerical Gradient using Finite Differences
# ============================================
# Formula: dL/dw ≈ [L(w+Δ) - L(w-Δ)] / (2Δ)

delta = 0.001  # ⚠️ Small but not too small!

# Gradient w.r.t. w
dlw = (loss_fnc(t_u, t_c, w+delta, b) - loss_fnc(t_u, t_c, w-delta, b)) / (2*delta)

# Gradient w.r.t. b
dlb = (loss_fnc(t_u, t_c, w, b+delta) - loss_fnc(t_u, t_c, w, b-delta)) / (2*delta)

# Update parameters
w = w - lr * dlw
b = b - lr * dlb
```

**Why (f(x+Δ) - f(x-Δ)) / 2Δ and not (f(x+Δ) - f(x)) / Δ?**
- Two-sided difference is more accurate (second-order approximation)
- Cancels out even-order error terms
- Central difference formula from calculus

### Complete Manual Training Loop (Course Pattern)

```python
import torch

# Data
t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0])
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4])

# Initialize parameters
w, b = 1.0, 0.0

# Hyperparameters
delta = 0.001           # For numerical gradient
lr = 0.0003             # Learning rate (⚠️ very small!)
number_of_iterations = 100000  # ⚠️ Many iterations needed!

# Track loss over time
loss_over_t = torch.zeros(number_of_iterations, dtype=torch.float)

for i in range(number_of_iterations):
    # Record current loss
    loss_over_t[i] = loss_fnc(t_u, t_c, w, b)

    # Compute gradients using finite differences
    dlw = (loss_fnc(t_u, t_c, w+delta, b) - loss_fnc(t_u, t_c, w-delta, b)) / (2*delta)
    dlb = (loss_fnc(t_u, t_c, w, b+delta) - loss_fnc(t_u, t_c, w, b-delta)) / (2*delta)

    # Update parameters
    w = w - lr * dlw
    b = b - lr * dlb

print(f"Results: w={w:.3f}, b={b:.3f}")
print(f"Final loss: {loss_over_t[-1]:.4f}")
print(f"Mean error: {(model(t_u, w, b) - t_c).mean().abs():.4f}")
```

### Visualizing Convergence (Critical for Debugging!)

```python
import matplotlib.pyplot as plt

# 1. Loss over iterations (log scale for better visibility)
fig, ax = plt.subplots(figsize=(12, 9))
ax.semilogy(range(len(loss_over_t)), loss_over_t)
ax.set_ylabel('Loss (log scale)')
ax.set_xlabel('Iteration')
ax.set_title('Convergence')
ax.grid(True)
plt.show()

# 2. Rate of change (how fast are we improving?)
fig, ax = plt.subplots(figsize=(12, 9))
ax.semilogy(range(len(loss_over_t)-1), torch.abs(loss_over_t[1:] - loss_over_t[:-1]))
ax.set_ylabel('|Loss_t+1 - Loss_t|')
ax.set_xlabel('Iteration')
ax.set_title('Rate of Improvement')
plt.show()

# 3. Prediction vs actual
plt.figure(figsize=(12, 9))
plt.scatter(t_u, t_c, s=75, label='Actual')
plt.scatter(t_u, model(t_u, w, b), s=75, label='Predicted')
plt.xlabel('Input')
plt.ylabel('Output')
plt.legend()
plt.show()
```

### Learning Rate Effects (Demonstration)

```python
def cost_function(x, a=2, b=-5, c=0):
    """Quadratic: C(x) = ax² + bx + c"""
    return a * x**2 + b * x + c

def d_cost_function(x, a=2, b=-5, c=0):
    """Derivative: dC/dx = 2ax + b"""
    return 2 * a * x + b

def gradient_descent_demo(x0, lr, steps):
    """Track path of gradient descent"""
    xs = [x0]
    for _ in range(steps):
        x0 = x0 - lr * d_cost_function(x0)
        xs.append(x0)
    return xs

# Different learning rates - different behaviors!
xs_good = gradient_descent_demo(x0=-4, lr=0.4, steps=5)   # Converges nicely
xs_osc = gradient_descent_demo(x0=-1, lr=0.55, steps=5)   # Oscillates!
```

**Learning Rate Effects:**

| LR | Behavior | What Happens |
|----|----------|--------------|
| Too small (0.0001) | Very slow convergence | Need 100k+ iterations |
| Good (0.001-0.01) | Steady convergence | Sweet spot |
| Too large (0.5+) | Oscillation/Divergence | Bounces around minimum |

### Degrees of Freedom - Critical Questions!

**From the course notebook - questions you MUST answer:**

1. **Which parameters to update each iteration?**
   - All together? One at a time? Random subset?
   - Answer: Usually ALL together (standard GD)

2. **Should learning rates differ per parameter?**
   - Should there be separate $lr_w$ and $lr_b$?
   - Answer: Usually same LR, but Adam handles this adaptively

3. **What is the termination condition?**
   - Number of iterations? (Simple but arbitrary)
   - Time limit? (Practical for production)
   - Loss threshold? (If loss < epsilon, stop)
   - Convergence? (If |loss_t - loss_{t-1}| < epsilon, stop)

4. **How to compute gradients over data?**
   ```
   ├─ Online (SGD): Update after EVERY single sample
   │   → Noisy but fast updates
   │
   ├─ Batch (Full): Update after ALL samples
   │   → Smooth but slow, memory intensive
   │
   └─ Mini-Batch: Update after subset of samples
       → Best of both worlds (standard practice!)
   ```

### Hyperparameter Guidelines (from course)

| Parameter | Course Value | Typical Range | Notes |
|-----------|--------------|---------------|-------|
| delta | 0.001 | 1e-4 to 1e-2 | For numerical gradients only |
| lr | 0.0003 | 1e-4 to 1e-1 | Very problem-dependent! |
| iterations | 100,000 | 1K to 1M | Until convergence |
| batch_size | Full batch | 16-256 | Mini-batch recommended |

### When to Use Manual vs Autograd

| Manual Gradient | PyTorch Autograd |
|-----------------|------------------|
| Learning/understanding | Production code |
| Simple models (1-2 params) | Complex models |
| Debugging gradient issues | Standard training |
| Non-differentiable objectives | Differentiable losses |

```python
# Manual (educational)
dlw = (loss(w+delta) - loss(w-delta)) / (2*delta)
w = w - lr * dlw

# Autograd (production)
loss.backward()      # Computes all gradients automatically!
optimizer.step()     # Updates all parameters
```

### Course Takeaways for Model Building

<!-- Hebrew: 1. **נרמול קריטי!** Without normalization, need 100k iterations. With it, 5k is enough. -->
1. **Normalization is critical!** Without normalization, need 100k iterations. With it, 5k is enough.

<!-- Hebrew: 2. **Learning rate הוא ההיפרפרמטר הכי חשוב** - התחל קטן, הגדל בהדרגה. -->
2. **Learning rate is the most important hyperparameter** - start small, increase gradually.

<!-- Hebrew: 3. **תמיד צייר את ה-Loss** - אם לא יורד, משהו שבור. -->
3. **Always plot the Loss** - if it's not decreasing, something is broken.

<!-- Hebrew: 4. **Mini-batch עדיף על SGD וגם על Full Batch** - זה ה-default. -->
4. **Mini-batch is better than SGD and Full Batch** - this is the default.

---

## PyTorch Autograd - Deep Dive (Course Notebooks)

### How Autograd Works

**Key concept:** `backward()` computes derivatives with respect to ALL gradient-enabled components!

```python
# Example: y = a²·x + cos(b·x) + c·x
a = torch.tensor(-1., requires_grad=True)
b = torch.tensor(3., requires_grad=True)
c = torch.tensor(5., requires_grad=True)

def eq(x, a, b, c):
    return a**2 * x + torch.cos(b * x) + c * x

x = 0.76
y = eq(x, a, b, c)
y.backward()  # Computes ALL partial derivatives at point x!

print(a.grad)  # ∂y/∂a = 2·a·x = -1.52
print(b.grad)  # ∂y/∂b = -x·sin(b·x) = -0.5767
print(c.grad)  # ∂y/∂c = x = 0.76
```

### CRITICAL: Gradient Accumulation Bug

**Gradients ACCUMULATE by default!** This is the #1 bug for beginners:

```python
params = torch.tensor([1.0, 0.0], requires_grad=True)

# ❌ BUG: Gradients accumulate across iterations!
for i in range(10):
    loss = loss_fn(model(t_u, *params), t_c)
    loss.backward()
    print(params.grad)
# Output: tensor([4517, 82]) → tensor([9034, 165]) → tensor([13551, 247]) → ...
# Gradients DOUBLE each iteration!

# ✅ CORRECT: Zero gradients before each backward!
for i in range(10):
    params.grad.zero_()  # ← CRITICAL!
    loss = loss_fn(model(t_u, *params), t_c)
    loss.backward()
    print(params.grad)
# Output: tensor([4517, 82]) → tensor([4517, 82]) → tensor([4517, 82]) → ...
# Same gradient each time (correct!)
```

### Complete Autograd Training Loop Pattern

```python
def training_loop(n_epochs, learning_rate, params, t_u, t_c):
    for epoch in range(1, n_epochs + 1):

        t_p = model(t_u, *params)  # Forward pass
        loss = loss_fn(t_p, t_c)   # Compute loss
        loss.backward()            # Compute gradients

        # ⚠️ Update params WITHOUT adding to computation graph!
        with torch.no_grad():
            params -= learning_rate * params.grad

        # ⚠️ Zero gradients AFTER update, BEFORE next backward!
        params.grad.zero_()

        if epoch % 500 == 0:
            print(f'Epoch {epoch}, Loss {float(loss):.6f}')

    return params
```

**Why `with torch.no_grad()`?**
- Parameter updates are NOT part of the model
- Without it, PyTorch would track these operations for backprop
- Wastes memory and can cause bugs

---

## Analytical Gradient Computation (Chain Rule)

### The Math Behind Backpropagation

**Model:** $m = w \cdot t_u + b$

**Loss:** $L = \frac{1}{N} \sum (m - t_c)^2$

**Chain Rule:**
$$\nabla_{w,b} L = \left(\frac{\partial L}{\partial m} \cdot \frac{\partial m}{\partial w}, \frac{\partial L}{\partial m} \cdot \frac{\partial m}{\partial b}\right)$$

### Manual Gradient Implementation

```python
def model(t_u, w, b):
    return t_u * w + b

# ⚠️ Partial derivatives of model
def dmodel_dw(t_u, w, b):
    return t_u  # ∂m/∂w = t_u

def dmodel_db(t_u, w, b):
    return 1    # ∂m/∂b = 1

def loss_fn(t_p, t_c):
    return torch.mean(torch.square(t_p - t_c))

# ⚠️ Note the 1/N from the mean!
def dloss_dm(t_p, t_c):
    return (2 * (t_p - t_c)) / t_p.shape[0]  # ← Division by N!

# Chain rule: ∇L = ∂L/∂m · ∂m/∂param
def grad_fn(t_u, t_c, t_p, w, b):
    dloss = dloss_dm(t_p, t_c)
    dloss_dw = dloss * dmodel_dw(t_u, w, b)  # Element-wise
    dloss_db = dloss * dmodel_db(t_u, w, b)
    return torch.stack([dloss_dw.sum(), dloss_db.sum()])  # ← Sum over samples!
```

**Common mistakes:**
1. Forgetting to divide by N in loss derivative (the `mean`)
2. Forgetting to sum gradients over all samples

### Why Normalization Matters: Gradient Imbalance

**Without normalization:** $\nabla_w L >> \nabla_b L$

```python
# Example from course:
params.grad  # tensor([4517.2969, 82.6000])
             #         ↑           ↑
             #      grad_w      grad_b
             # Ratio: 54x difference!
```

**Problem:** Same learning rate can't work for both!
- LR good for w → too small for b (b barely moves)
- LR good for b → too big for w (w explodes)

**Solutions:**
1. Separate LR per parameter (complex)
2. **Normalize inputs!** (simple, recommended)
3. Use adaptive optimizers like Adam

---

## Parameter Translation After Normalization

**Critical:** When training with normalized data, model params are in normalized space!

```python
# Trained with z-score: t_u_norm = (t_u - mean) / std
params = training_loop(
    n_epochs=5000,
    learning_rate=1e-2,
    params=torch.tensor([1.0, 0.0], requires_grad=True),
    t_u=(t_u - t_u.mean()) / t_u.std(),  # Normalized!
    t_c=t_c
)
# params = tensor([9.0349, 10.5000])  # In normalized space!

# ⚠️ To use model on ORIGINAL data, translate params!
w_original = params[0] / t_u.std()
b_original = params[1] - params[0] * t_u.mean() / t_u.std()

# Or equivalently:
# w' = w / std
# b' = b - w * mean / std
```

**Derivation:**
```
y = w_norm · x_norm + b_norm
y = w_norm · (x - mean)/std + b_norm
y = (w_norm/std) · x + (b_norm - w_norm·mean/std)
y = w_orig · x + b_orig
```

---

## Convergence Comparison: Normalized vs Raw

**From course notebooks:**

| Normalization | LR | Epochs to Converge | Final Loss |
|---------------|-----|-------------------|------------|
| None | 1e-4 | 5000+ (didn't converge!) | ~30+ |
| 0.1 * t_u | 1e-2 | 5000 | 2.927 |
| z-score | 1e-2 | **500** | 2.927 |

**Key insight:** Z-score normalization converges **10x faster** than simple scaling!

```python
# Simple scaling
t_u_scaled = 0.1 * t_u

# Z-score (recommended!)
t_u_zscore = (t_u - t_u.mean()) / t_u.std()
```

---

## Training Progress Visualization

**Log everything for debugging:**

```python
def training_loop_with_logging(n_epochs, lr, params, t_u, t_c):
    log = []
    for epoch in range(1, n_epochs + 1):
        w, b = params
        t_p = model(t_u, w, b)
        loss = loss_fn(t_p, t_c)
        grad = grad_fn(t_u, t_c, t_p, w, b)
        params = params - lr * grad

        # Log: epoch, loss, w, b, grad_w, grad_b
        log.append(torch.tensor([epoch, loss, params[0], params[1], grad[0], grad[1]]))

    return params, torch.stack(log)

# Plot all 4 metrics!
def plot_progress(log):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0,0].plot(log[:,0], log[:,2]); axes[0,0].set_ylabel('w')
    axes[0,1].plot(log[:,0], log[:,3]); axes[0,1].set_ylabel('b')
    axes[1,0].plot(log[:,0], log[:,4]); axes[1,0].set_ylabel('∇w L')
    axes[1,1].plot(log[:,0], log[:,5]); axes[1,1].set_ylabel('∇b L')

    for ax in axes.flat:
        ax.set_xlabel('epoch')

    plt.tight_layout()
```

**What to look for:**
- Loss should decrease monotonically
- Parameters should stabilize
- Gradients should approach zero
- If gradients oscillate → LR too high
- If gradients barely change → LR too low or not converging

---

## Complete Enumeration (Grid Search Optimization)

<!-- Hebrew: לפני שלומדים Gradient Descent, חשוב להבין את הגישה הפשוטה ביותר - **Complete Enumeration**: -->
Before learning Gradient Descent, important to understand the simplest approach - **Complete Enumeration**:
<!-- Hebrew: חיפוש ממצה על כל הפרמטרים האפשריים. -->
Exhaustive search over all possible parameters.

### Loss Functions: MSE vs MAE (Visual Understanding)

```
Loss Function Comparison (from Course):

      MSE: (y - ŷ)²                    MAE: |y - ŷ|
           │                                │
       9 ─ │    *         *            3 ─ │  *           *
           │     *       *                  │   *       *
       4 ─ │      *     *              2 ─ │    *     *
           │       *   *                    │     *   *
       1 ─ │        * *                1 ─ │      * *
           │         *                      │       *
       0 ─ └─────────┼─────────        0 ─ └───────┼───────
                  error=0                       error=0

MSE: שגיאות גדולות נענשות יותר (ריבועי) / Large errors penalized more (quadratic)
MAE: כל שגיאה נענשת באותה מידה (לינארי) / All errors penalized equally (linear)
```

```python
import numpy as np
import matplotlib.pyplot as plt

def mse_loss(y_true, y_pred):
    return np.square(y_true - y_pred)

def mae_loss(y_true, y_pred):
    return np.abs(y_true - y_pred)

# Visualize
errors = np.linspace(-3, 3, 100)
plt.plot(errors, mse_loss(0, errors), label='MSE: $(y - ŷ)^2$')
plt.plot(errors, mae_loss(0, errors), label='MAE: $|y - ŷ|$')
plt.legend()
plt.xlabel('Error (y - ŷ)')
plt.ylabel('Loss value')
```

### Key Insight: When to Use MSE vs MAE

| Property | MSE | MAE |
|----------|-----|-----|
| **Large errors** | Heavily penalized (quadratic) | Equally penalized (linear) |
| **Outliers** | Very sensitive | More robust |
| **Derivative** | 2(y - ŷ) - proportional to error | ±1 - constant |
| **Gradient behavior** | Larger steps for large errors | Constant steps |
| **Use when** | Clean data, want to minimize big mistakes | Noisy data, outliers present |

**From Course:** "For MSE: many slightly wrong results is better than few wildly wrong results. MAE doesn't care whether there's a single wildly wrong prediction or many small errors."

### Complete Enumeration Implementation

```python
import torch

# Data: Temperature conversion (unknown scale → Celsius)
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4])
t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0])

# Model: t_c = w * t_u + b
def model(t_u, w, b):
    return w * t_u + b

# Loss: MSE
def loss_fn(t_p, t_c):
    return torch.mean((t_p - t_c)**2, dim=0)  # dim=0 for broadcasting!
```

### meshgrid Pattern for Parameter Space

```python
# Define parameter ranges to search
w_range = torch.linspace(0.01, 5, 50)    # 50 values for weight
b_range = torch.linspace(-100, 100, 101)  # 101 values for bias

# ⚠️ CRITICAL: meshgrid creates all (w, b) combinations!
w, b = torch.meshgrid(w_range, b_range, indexing='ij')
print(f"w shape: {w.shape}")  # [50, 101] - 5050 combinations!
print(f"b shape: {b.shape}")  # [50, 101]
```

### Broadcasting Pattern for Efficient Computation

```python
# ⚠️ KEY PATTERN: unsqueeze to enable broadcasting
# t_u shape: [11]
# w, b shape: [50, 101]
# Need t_u to broadcast across all (w, b) pairs

t_u_expanded = t_u.unsqueeze(-1).unsqueeze(-1)  # [11, 1, 1]
t_c_expanded = t_c.unsqueeze(-1).unsqueeze(-1)  # [11, 1, 1]

# Now model computes ALL predictions at once!
t_p = model(t_u_expanded, w, b)  # [11, 50, 101] - 11 predictions × 5050 param pairs
print(f"Predictions shape: {t_p.shape}")

# Loss for each (w, b) pair
loss_values = loss_fn(t_p, t_c_expanded)  # [50, 101]
print(f"Loss values shape: {loss_values.shape}")
```

### Finding the Optimal Parameters

```python
# Find minimum with argmin + flatten
min_idx = loss_values.argmin()  # Index in flattened tensor

# ⚠️ PATTERN: Use .flatten() to get values at that index
optimal_w = w.flatten()[min_idx]
optimal_b = b.flatten()[min_idx]
min_loss = loss_values.flatten()[min_idx]

print(f"Optimal w: {optimal_w:.4f}")
print(f"Optimal b: {optimal_b:.4f}")
print(f"Minimum loss: {min_loss:.4f}")

# Verify: actual formula is t_c = 5/9 × (t_f - 32) = 0.5556 × t_f - 17.78
```

### Visualization: Loss Surface (3D)

```python
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(projection='3d')

# ⚠️ Use .log() for better visualization when loss varies widely!
surf = ax.plot_surface(
    w.numpy(), b.numpy(),
    loss_values.log().numpy(),  # Log scale!
    cmap=cm.coolwarm,
    antialiased=False
)

ax.set_xlabel('weight, w')
ax.set_ylabel('bias, b')
ax.set_zlabel('log(loss)')
plt.colorbar(surf)
```

### Improving Precision: Finer Grid

```python
# Higher resolution grid for better precision
w_fine = torch.linspace(0.01, 5, 5000)     # 5000 values
b_fine = torch.linspace(-100, 100, 10001)  # 10001 values
w_grid, b_grid = torch.meshgrid(w_fine, b_fine, indexing='ij')

# Same computation...
t_p = model(t_u.unsqueeze(-1).unsqueeze(-1), w_grid, b_grid)
loss_values = loss_fn(t_p, t_c.unsqueeze(-1).unsqueeze(-1))

# Find optimal
print(f"w: {w_grid.flatten()[loss_values.argmin()]:.4f}")  # ≈ 0.5556
print(f"b: {b_grid.flatten()[loss_values.argmin()]:.4f}")  # ≈ -17.78
```

### scipy.optimize.fmin Alternative

<!-- Hebrew: כאשר grid search לא מספיק: -->
When grid search is not enough:

```python
import scipy.optimize
import numpy as np

t_c = np.array([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0])
t_u = np.array([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4])

def loss_function(params, t_u, t_c):
    w, b = params
    return np.mean(np.square(t_u * w + b - t_c))

# Initial guess
w0, b0 = 1.0, 0.0

# fmin: derivative-free optimization (Nelder-Mead)
result = scipy.optimize.fmin(
    func=loss_function,
    x0=(w0, b0),
    args=(t_u, t_c),
    maxiter=400,
    ftol=1e-9,
    xtol=1e-9
)
print(f"Optimal: w={result[0]:.4f}, b={result[1]:.4f}")
```

### Complete Enumeration Limitations

| Aspect | Complete Enumeration | Gradient Descent |
|--------|---------------------|------------------|
| **Parameters** | 1-3 feasible | Millions possible |
| **Precision** | Limited by grid | Continuous optimization |
| **Computation** | O(grid^params) exponential! | O(params) per step |
| **Memory** | Stores all losses | Only current state |
| **Use case** | Understanding, debugging | Real training |

**From Course:** "fmin (similar to full enumeration) uses function value only (not derivatives). It performs very badly for high-dimensions."

### Quick Reference: Broadcasting for Grid Search

```python
# Pattern: Make data broadcastable with parameter grid
data = torch.tensor([1, 2, 3])          # [3]
param_grid = torch.randn(10, 20)        # [10, 20]

# Step 1: Expand data dimensions
data_expanded = data.unsqueeze(-1).unsqueeze(-1)  # [3, 1, 1]

# Step 2: Operation broadcasts automatically
result = data_expanded * param_grid     # [3, 10, 20]

# Step 3: Reduce over data dimension
loss = result.mean(dim=0)               # [10, 20] - one loss per param pair
```


---

## See Also

**Prerequisites**
- [Regression Models](../../ml-fundamentals/reference/regression_models.md) - Linear regression fundamentals that gradient descent optimizes; understanding y = wx + b before neural networks
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Train/test splits, cross-validation, and metrics to evaluate model performance during training

**Related Concepts**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch-specific training loop patterns, learning rate schedulers, and hyperparameter tuning with Optuna
- [Optimization](./optimization.md) - Detailed coverage of optimizers (Adam, SGD, AdamW) and learning rate scheduling strategies

**Advanced Topics**
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization, gradient accumulation, and mixed precision training for large models
- [Debugging Tips](../../pytorch-mastery/reference/debugging_tips.md) - Debugging NaN losses, exploding gradients, and common training failures
