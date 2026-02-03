# Model Evaluation

Train/Test Split, Metrics, Cross-Validation, Overfitting, ו-Bias-Variance.

---

## Table of Contents

1. [Why Evaluate Models](#1-why-evaluate-models)
2. [Confusion Matrix](#2-confusion-matrix)
3. [Classification Metrics](#3-classification-metrics)
4. [ROC Curve and AUC](#4-roc-curve-and-auc)
5. [Regression Metrics](#5-regression-metrics)
6. [Cross-Validation](#6-cross-validation)
7. [Overfitting and Underfitting](#7-overfitting-and-underfitting)
8. [Bias-Variance Tradeoff](#8-bias-variance-tradeoff)
9. [Complete Evaluation Pipeline](#9-complete-evaluation-pipeline)
10. [Quick Reference](#quick-reference)

---

## Complete Classification Evaluation Pipeline (from Course)

**Pattern מלא מהמחברות - שלב אחרי שלב:**

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

# 1. Load data
cancer = load_breast_cancer()
X, y = cancer.data, cancer.target

# 2. Split FIRST (before any preprocessing!)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 3. Scale - fit_transform on train, transform on test!
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  # Fit + Transform
X_test = scaler.transform(X_test)        # Transform ONLY!

# 4. Train model (Keras example)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential([
    Dense(15, input_dim=X_train.shape[1], activation='relu'),
    Dense(10, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=100, batch_size=32, verbose=0)

# 5. Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f'Accuracy: {accuracy:.3f}')

# 6. Confusion Matrix
predictions = (model.predict(X_test) > 0.5).astype(int)  # Threshold!
cm = confusion_matrix(y_test, predictions)
print(f'Confusion Matrix:\n{cm}')

# 7. Full Classification Report
print(classification_report(y_test, predictions,
                            target_names=cancer.target_names,
                            digits=3))
```

---

## 1. Why Evaluate Models?

### The Problem

- Evaluation on **training data** provides no assessment of generalization
- We need a "lab test" before production
- Solution: **Hold out** data for testing

### Key Assumption

> The distribution of training set is identical to the distribution of test set (including future unseen examples).

### Train/Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42,    # Reproducibility
    stratify=y          # Maintain class proportions
)
```

**Typical Splits:**
- 80/20 (train/test)
- 70/30 (train/test)
- 60/20/20 (train/validation/test)

---

## 2. Confusion Matrix

### Binary Classification Matrix

```
                    PREDICTED
                 Positive    Negative
              ┌───────────┬───────────┐
    Positive  │    TP     │    FN     │  ← Actual Positives
ACTUAL        │  (Hit)    │  (Miss)   │
              ├───────────┼───────────┤
    Negative  │    FP     │    TN     │  ← Actual Negatives
              │ (False    │ (Correct  │
              │  Alarm)   │ Rejection)│
              └───────────┴───────────┘
```

### Error Types

| Error | Name | Description | Example |
|-------|------|-------------|---------|
| **Type I** | False Positive (FP) | See things that aren't there | Healthy → "Sick" |
| **Type II** | False Negative (FN) | Miss things that are there | Sick → "Healthy" |

### Scikit-learn Implementation

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)
# [[TN, FP],
#  [FN, TP]]

# Visualize
disp = ConfusionMatrixDisplay(cm, display_labels=['Negative', 'Positive'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.show()
```

### Multi-class Confusion Matrix

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns

# For multi-class
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    xticklabels=class_names,
    yticklabels=class_names,
    cmap='Blues'
)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Multi-class Confusion Matrix')
plt.show()
```

---

## 3. Classification Metrics

### Core Metrics Formulas

```
Accuracy  = (TP + TN) / (TP + TN + FP + FN)

Precision = TP / (TP + FP)   ← Of predicted positive, how many correct?

Recall    = TP / (TP + FN)   ← Of actual positive, how many found?
          = Sensitivity = True Positive Rate (TPR)

Specificity = TN / (TN + FP) ← Of actual negative, how many correct?
            = True Negative Rate (TNR)

F1 Score  = 2 × (Precision × Recall) / (Precision + Recall)
          = Harmonic mean of Precision and Recall
```

### Metric Interpretations

| Metric | Question Answered | When to Use |
|--------|-------------------|-------------|
| **Accuracy** | Overall correctness? | Balanced classes |
| **Precision** | When I predict positive, am I right? | Cost of FP is high (spam filter) |
| **Recall** | Did I find all positives? | Cost of FN is high (disease detection) |
| **F1 Score** | Balance precision/recall? | Imbalanced classes |
| **Specificity** | Did I correctly identify negatives? | Important to avoid FP |

### Why Accuracy Can Be Misleading

**Example: Fraud Detection (1% fraud rate)**

```
Classifier A: Always predicts "Not Fraud"
Accuracy: 99%  ← Looks great!
Recall: 0%     ← Catches zero fraud!

Classifier B: Catches 80% of fraud
Accuracy: 98%  ← Slightly lower
Recall: 80%    ← Actually useful!
```

**Rule:** For imbalanced data, use Precision, Recall, F1 instead of Accuracy.

### Precision-Recall Tradeoff

```
↑ Precision often → ↓ Recall
↑ Recall often → ↓ Precision

Easy to achieve 100% Precision: Only predict positive when very confident
Easy to achieve 100% Recall: Predict everything as positive

Hard: High Precision AND high Recall simultaneously
```

### Scikit-learn Implementation

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Individual metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='binary')
recall = recall_score(y_test, y_pred, average='binary')
f1 = f1_score(y_test, y_pred, average='binary')

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1 Score:  {f1:.3f}")

# Complete report
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
```

### Averaging Methods for Multi-class

| Method | Description | When to Use |
|--------|-------------|-------------|
| `'binary'` | For binary classification | 2 classes |
| `'micro'` | Global TP, FP, FN | Overall performance |
| `'macro'` | Unweighted mean per class | All classes equally important |
| `'weighted'` | Weighted by support | Account for class imbalance |

---

## 4. ROC Curve and AUC

### Concept

ROC (Receiver Operating Characteristic) shows how **True Positive Rate** changes with **False Positive Rate** at different classification thresholds.

```
TPR (Sensitivity) = TP / (TP + FN)  ← Y-axis
FPR (1 - Specificity) = FP / (FP + TN)  ← X-axis
```

### Interpretation

```
AUC = 1.0: Perfect classifier
AUC = 0.5: Random classifier (diagonal line)
AUC < 0.5: Worse than random

AUC > 0.9: Excellent
AUC > 0.8: Good
AUC > 0.7: Fair
AUC < 0.7: Poor
```

### Implementation

```python
from sklearn.metrics import roc_curve, roc_auc_score, RocCurveDisplay
import matplotlib.pyplot as plt

# Get prediction probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# Calculate AUC
auc = roc_auc_score(y_test, y_prob)
print(f"AUC: {auc:.3f}")

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)
plt.show()
```

### Comparing Multiple Models

```python
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier()
}

plt.figure(figsize=(10, 8))
for name, model in models.items():
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison')
plt.legend()
plt.show()
```

---

## 5. Regression Metrics

### Core Metrics

```
MAE  = (1/n) × Σ|yᵢ - ŷᵢ|           ← Mean Absolute Error

MSE  = (1/n) × Σ(yᵢ - ŷᵢ)²          ← Mean Squared Error

RMSE = √MSE                          ← Root Mean Squared Error

R²   = 1 - (SS_res / SS_tot)         ← Coefficient of Determination
     = 1 - Σ(yᵢ - ŷᵢ)² / Σ(yᵢ - ȳ)²

MAPE = (100/n) × Σ|yᵢ - ŷᵢ|/|yᵢ|    ← Mean Absolute Percentage Error
```

### Metric Comparison

| Metric | Range | Interpretation | Sensitivity |
|--------|-------|----------------|-------------|
| **MAE** | [0, ∞) | Average error magnitude | Linear |
| **MSE** | [0, ∞) | Average squared error | Penalizes large errors |
| **RMSE** | [0, ∞) | Same units as target | Penalizes large errors |
| **R²** | (-∞, 1] | Variance explained | Scale-independent |
| **MAPE** | [0, ∞) | Percentage error | Relative to target |

### Implementation

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

print(f"MAE:  {mae:.3f}")
print(f"MSE:  {mse:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R²:   {r2:.3f}")
print(f"MAPE: {mape:.3%}")
```

---

## 6. Cross-Validation

### Why Cross-Validation?

- Single train/test split may be lucky or unlucky
- Better estimate of model performance
- Uses all data for both training and testing

### K-Fold Cross-Validation

```
Fold 1: [TEST] [TRAIN] [TRAIN] [TRAIN] [TRAIN]  → Error₁
Fold 2: [TRAIN] [TEST] [TRAIN] [TRAIN] [TRAIN]  → Error₂
Fold 3: [TRAIN] [TRAIN] [TEST] [TRAIN] [TRAIN]  → Error₃
Fold 4: [TRAIN] [TRAIN] [TRAIN] [TEST] [TRAIN]  → Error₄
Fold 5: [TRAIN] [TRAIN] [TRAIN] [TRAIN] [TEST]  → Error₅

Final Error = (Error₁ + Error₂ + Error₃ + Error₄ + Error₅) / 5
```

### Implementation

```python
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

# Basic cross-validation
scores = cross_val_score(model, X, y, cv=5)
print(f"Accuracy: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")

# With different scoring
scores = cross_val_score(model, X, y, cv=5, scoring='f1')
print(f"F1: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")

# Multiple metrics
from sklearn.model_selection import cross_validate

cv_results = cross_validate(
    model, X, y, cv=5,
    scoring=['accuracy', 'precision', 'recall', 'f1']
)

for metric in ['accuracy', 'precision', 'recall', 'f1']:
    scores = cv_results[f'test_{metric}']
    print(f"{metric}: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
```

### Stratified K-Fold

For classification with imbalanced classes - maintains class proportions:

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for train_idx, test_idx in skf.split(X, y):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    # Train and evaluate...
```

### Time Series Split

⚠️ **Standard K-Fold breaks temporal dependencies!**

For time series data, use `TimeSeriesSplit`:

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)

for train_idx, test_idx in tscv.split(X):
    print(f"Train: {train_idx[0]}-{train_idx[-1]}, Test: {test_idx[0]}-{test_idx[-1]}")

# Visualization:
# Split 1: [TRAIN     ] [TEST]
# Split 2: [TRAIN          ] [TEST]
# Split 3: [TRAIN               ] [TEST]
# ...
```

---

## 7. Overfitting and Underfitting

### Definitions

| Concept | Training Error | Test Error | Description |
|---------|---------------|------------|-------------|
| **Underfitting** | High | High | Model too simple |
| **Good Fit** | Low | Low | Model generalizes well |
| **Overfitting** | Very Low | High | Model memorizes training data |

### Visual Understanding

```
Error
  │
  │  ╲                    Underfitting
  │   ╲    ___________    region
  │    ╲  /Test Error ╲
  │     ╲/             ╲_________
  │      ╲
  │       ╲___Training Error____
  │
  └──────────────────────────────────→ Model Complexity
       Simple              Complex

       ↑                    ↑
    Underfitting        Overfitting
```

### Detecting Overfitting

```python
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt

train_sizes, train_scores, test_scores = learning_curve(
    model, X, y, cv=5,
    train_sizes=np.linspace(0.1, 1.0, 10)
)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_scores.mean(axis=1), label='Training Score')
plt.plot(train_sizes, test_scores.mean(axis=1), label='Cross-validation Score')
plt.xlabel('Training Set Size')
plt.ylabel('Score')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

# Large gap between curves = Overfitting
# Both curves low = Underfitting
```

### Remedies for Overfitting

```python
# 1. Simpler model (fewer parameters)
model = DecisionTreeClassifier(max_depth=5)

# 2. Regularization
model = LogisticRegression(C=0.1)

# 3. Feature selection (fewer features)
from sklearn.feature_selection import SelectKBest
selector = SelectKBest(k=10)
X_selected = selector.fit_transform(X, y)

# 4. More training data
# 5. Cross-validation for hyperparameter tuning
# 6. Early stopping (for iterative algorithms)
```

---

## 8. Bias-Variance Tradeoff

### Definitions

**Bias:** Difference between average prediction and correct value
- High bias = Model makes strong assumptions, underfits

**Variance:** How much predictions change with different training data
- High variance = Model is sensitive to training data, overfits

### The Four Scenarios

```
                    Low Variance         High Variance
                ┌─────────────────┬─────────────────┐
                │                 │                 │
    Low Bias    │   ● ●           │    ●   ●       │
                │     ● ⊕         │  ●   ⊕   ●     │
                │   ●             │       ●        │
                │   IDEAL         │  OVERFITTING   │
                ├─────────────────┼─────────────────┤
                │                 │                 │
    High Bias   │   ● ● ●         │  ●      ●      │
                │       ⊕         │    ⊕           │
                │                 │    ●      ●    │
                │  UNDERFITTING   │     WORST      │
                └─────────────────┴─────────────────┘

                ⊕ = Target (true value)
                ● = Predictions
```

### Practical Implications

```python
# High Bias (Underfitting) → Need more complexity
- Use more features
- Use more complex model
- Reduce regularization
- Train longer

# High Variance (Overfitting) → Need less complexity
- Use fewer features
- Use simpler model
- Increase regularization
- Get more training data
- Use ensemble methods (bagging reduces variance)
```

---

## 9. Complete Evaluation Pipeline

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# 1. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Cross-validation for model selection
model = LogisticRegression()
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='f1')
print(f"CV F1: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")

# 4. Hyperparameter tuning
param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
grid_search = GridSearchCV(model, param_grid, cv=5, scoring='f1')
grid_search.fit(X_train_scaled, y_train)
print(f"Best params: {grid_search.best_params_}")

# 5. Final evaluation on test set
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test_scaled)
y_prob = best_model.predict_proba(X_test_scaled)[:, 1]

# 6. Report results
print("\n=== Final Test Results ===")
print(classification_report(y_test, y_pred))
print(f"\nAUC: {roc_auc_score(y_test, y_prob):.3f}")
```

---

## Quick Reference

### Scikit-learn Metrics Cheat Sheet

```python
from sklearn.metrics import (
    # Classification
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,

    # Regression
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    cross_val_predict,
    cross_validate,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    GridSearchCV
)
```

### Metric Selection Guide

```
Classification:
├── Balanced classes? → Accuracy
├── Imbalanced classes? → F1, Precision, Recall
├── Ranking/scoring? → AUC-ROC
├── Cost of FP high? → Precision
└── Cost of FN high? → Recall

Regression:
├── Same units as target? → RMSE, MAE
├── Penalize large errors? → MSE, RMSE
├── Percentage error? → MAPE
└── Variance explained? → R²
```

### Overfitting Detection

```
Training Score >> Test Score → Overfitting
Training Score ≈ Test Score (both low) → Underfitting
Training Score ≈ Test Score (both high) → Good fit
```

---

## See Also

**Related Concepts**
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - Loss functions (training objective) vs evaluation metrics (performance measurement); understand when to use each
- [RAG Evaluation](../../rag-retrieval/reference/rag_evaluation.md) - Specialized evaluation metrics for retrieval-augmented generation systems

**Prerequisites**
- [Regression Models](./regression_models.md) - Models evaluated with regression metrics (R², MSE, MAE)
- [Classification Basics](./classification_basics.md) - Models evaluated with classification metrics (accuracy, F1, AUC)

**Advanced Topics**
- [Debugging Tips](../../pytorch-mastery/reference/debugging_tips.md) - Diagnosing model issues using evaluation metrics and training curves
