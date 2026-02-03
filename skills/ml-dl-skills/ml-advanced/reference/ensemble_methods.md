# Ensemble Methods and Advanced Classification

Ensemble Learning, Random Forest, Boosting (XGBoost, CatBoost), KNN, and Distance Metrics.
<!-- Hebrew: Ensemble Learning, Random Forest, Boosting (XGBoost, CatBoost), KNN, ו-Distance Metrics. -->

---

## Table of Contents

1. [Why Ensemble Learning?](#1-why-ensemble-learning)
2. [Bagging (Bootstrap Aggregating)](#2-bagging-bootstrap-aggregating)
3. [Random Forest](#3-random-forest)
4. [Boosting](#4-boosting)
5. [AdaBoost (Adaptive Boosting)](#5-adaboost-adaptive-boosting)
6. [XGBoost (eXtreme Gradient Boosting)](#6-xgboost-extreme-gradient-boosting)
7. [CatBoost](#7-catboost)
8. [Stacking](#8-stacking)
9. [Distance Metrics](#9-distance-metrics)
10. [KNN (K-Nearest Neighbors)](#10-knn-k-nearest-neighbors)
11. [Model Comparison Pipeline](#11-model-comparison-pipeline)
12. [Practical Examples](#12-practical-examples)
13. [Quick Reference](#13-quick-reference)

---

## 1. Why Ensemble Learning?

### The Problem with Single Decision Trees

```
Fully developed decision tree:
├── Training error = 0 (always!)
├── High variance (sensitive to input changes)
└── Overfits the training data
```

### The "Shirt Shop" Intuition

Finding a shirt with multiple independent sources:

| Source | Success Rate |
|--------|-------------|
| Shop A | 50% |
| Shop B | 70% |
| Online | 90% |

**Combined probability:**
```
P(A or B) = 0.5 + (1-0.5) × 0.7 = 0.85
P(A or B or C) = 0.85 + (1-0.85) × 0.9 = 0.985
```

> Multiple weak learners → One strong learner

### Ensemble Methods Overview

| Method | Goal | How It Works | Solves |
|--------|------|--------------|--------|
| **Bagging** | Reduce variance | Parallel models, average/vote | Overfitting |
| **Boosting** | Reduce bias | Sequential models, learn from errors | Underfitting |
| **Stacking** | Optimal combination | Meta-model combines predictions | Both |

---

## 2. Bagging (Bootstrap Aggregating)

### Concept

**When to use:** Basic method tends to **overfit**

```
Original Dataset (N samples)
        ↓
┌───────┼───────┼───────┐
↓       ↓       ↓       ↓
Sample₁ Sample₂ Sample₃ ... (with replacement)
   ↓       ↓       ↓
Model₁  Model₂  Model₃  ... (train independently)
   ↓       ↓       ↓
└───────┴───────┴───────┘
        ↓
   Majority Vote (classification)
   or Average (regression)
```

### Key Properties

- Each bootstrap sample: same size as original, sampled **with replacement**
- Models run in **parallel** (independently)
- Reduces **variance** of predictions
- Different training sets → different models → averaging reduces overfitting

---

## 3. Random Forest

### Concept

Random Forest = Bagging + Random Feature Selection at each split

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,        # Number of trees
    max_depth=10,            # Max depth per tree
    min_samples_split=5,     # Min samples to split
    min_samples_leaf=2,      # Min samples in leaf
    max_features='sqrt',     # Features per split: sqrt(n_features)
    bootstrap=True,          # Use bootstrap sampling
    oob_score=True,          # Out-of-bag score
    n_jobs=-1,               # Parallel processing
    random_state=42
)

rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
```

### How It Works

1. **Create Multiple Datasets:** Bootstrap sampling (with replacement)
2. **Build Multiple Trees:** Each tree sees random subset of features at each split
3. **Combine Predictions:** Majority vote (classification) or average (regression)

### Feature Importance

```python
import pandas as pd
import matplotlib.pyplot as plt

# Get feature importances
importance_df = pd.DataFrame({
    'feature': X.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print(importance_df.head(10))

# Plot
plt.figure(figsize=(10, 6))
plt.barh(importance_df['feature'][:15], importance_df['importance'][:15])
plt.xlabel('Importance')
plt.title('Random Forest Feature Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
```

### Out-of-Bag (OOB) Score

```python
# Each tree trained on ~63% of data (bootstrap)
# OOB samples: the ~37% not used for that tree
# OOB score: validation without separate test set

rf = RandomForestClassifier(n_estimators=100, oob_score=True)
rf.fit(X_train, y_train)
print(f"OOB Score: {rf.oob_score_:.3f}")
```

### Advantages & Disadvantages

| Advantages | Disadvantages |
|------------|---------------|
| Works on classification & regression | Regression doesn't yield continuous values |
| Handles thousands of features | Black box - hard to interpret |
| Identifies important features | Relatively slow predictions |
| Parallelizable | Memory intensive |
| Robust to overfitting | |

### Research Finding

> Fernández-Delgado et al. (2014): Evaluated 179 classifiers on 121 UCI datasets.
> **Random Forest was the overall best classifier.**

---

## 4. Boosting

### Concept

**When to use:** Basic method tends to **underfit**

```
Original Dataset
      ↓
   Model₁ → Errors₁
      ↓
   Model₂ (focus on Errors₁) → Errors₂
      ↓
   Model₃ (focus on Errors₂) → Errors₃
      ↓
      ...
      ↓
Weighted Combination of All Models
```

### Key Properties

- Models run **sequentially** (not parallel)
- Each model focuses on **errors** of previous models
- Reduces **bias** (underfitting)
- Uses shallow trees (high bias, low variance)

### Bagging vs Boosting

| Aspect | Bagging (Random Forest) | Boosting (XGBoost) |
|--------|------------------------|-------------------|
| **Goal** | Reduce variance | Reduce bias |
| **Execution** | Parallel | Sequential |
| **Trees** | Deep (overfit individually) | Shallow (underfit individually) |
| **Weighting** | Equal weight | Weighted by performance |
| **Problem solved** | Overfitting | Underfitting |

---

## 5. AdaBoost (Adaptive Boosting)

### Algorithm

1. **Initialize:** Assign equal weight to each sample
2. **Train classifier** on weighted samples
3. **Calculate error:** Weighted sum of misclassified samples
4. **Update weights:** Increase weight of misclassified samples
5. **Calculate classifier weight:** Based on overall accuracy
6. **Repeat** until all correct or max classifiers reached

### Implementation

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# AdaBoost with Decision Tree stumps
ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),  # Weak learner
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)

ada.fit(X_train, y_train)
y_pred = ada.predict(X_test)

print(f"Training Accuracy: {ada.score(X_train, y_train):.3f}")
print(f"Test Accuracy: {ada.score(X_test, y_test):.3f}")
```

---

## 6. XGBoost (eXtreme Gradient Boosting)

### Concept

- **Gradient Boosting:** Each model predicts the **residual errors** of previous models
- **XGBoost:** Optimized, fast implementation with regularization

### Installation

```bash
pip install xgboost
```

### Implementation

```python
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report

# Create DMatrix (XGBoost's optimized data structure)
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# Parameters
params = {
    'objective': 'binary:logistic',  # or 'multi:softmax' for multiclass
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'eval_metric': 'logloss',
    'use_label_encoder': False,
    'random_state': 42
}

# Train with early stopping
evallist = [(dtrain, 'train'), (dtest, 'eval')]
model = xgb.train(
    params,
    dtrain,
    num_boost_round=100,
    evals=evallist,
    early_stopping_rounds=10,
    verbose_eval=10
)

# Predict
y_pred_proba = model.predict(dtest)
y_pred = (y_pred_proba > 0.5).astype(int)
```

### Sklearn API (Simpler)

```python
from xgboost import XGBClassifier

xgb_clf = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

xgb_clf.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=10,
    verbose=False
)

y_pred = xgb_clf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
```

### Key Parameters

| Parameter | Description | Typical Values |
|-----------|-------------|----------------|
| `n_estimators` | Number of trees | 100-1000 |
| `max_depth` | Tree depth | 3-10 |
| `learning_rate` | Step size shrinkage | 0.01-0.3 |
| `subsample` | Row sampling ratio | 0.5-1.0 |
| `colsample_bytree` | Column sampling ratio | 0.5-1.0 |
| `reg_alpha` | L1 regularization | 0-1 |
| `reg_lambda` | L2 regularization | 0-1 |

---

## 7. CatBoost

### Why CatBoost?

- **Native categorical support:** No need for manual encoding
- **Ordered boosting:** Reduces target leakage
- **Symmetric trees:** Fast inference
- **Strong defaults:** Works well out-of-the-box
- **Handles missing values** natively

### Installation

```bash
pip install catboost
```

### Implementation

```python
from catboost import CatBoostClassifier

# Identify categorical columns
cat_features = ['category_col1', 'category_col2']  # Column names or indices

cat_clf = CatBoostClassifier(
    iterations=100,
    depth=6,
    learning_rate=0.1,
    cat_features=cat_features,  # Categorical columns
    verbose=10,
    random_state=42
)

cat_clf.fit(
    X_train, y_train,
    eval_set=(X_test, y_test),
    early_stopping_rounds=10
)

y_pred = cat_clf.predict(X_test)
```

### When to Use CatBoost

| Use CatBoost | Use XGBoost/LightGBM |
|--------------|---------------------|
| Many categorical features | Mostly numeric features |
| High-cardinality categories (IDs, codes) | Low-cardinality categories |
| Want minimal tuning | Fine-tuning performance |
| Fast inference needed | |

---

## 8. Stacking

### Concept

**Level 0:** Train diverse base models
**Level 1:** Train meta-model on base model predictions

```
           Training Data
                ↓
    ┌───────────┼───────────┐
    ↓           ↓           ↓
  Model₁     Model₂     Model₃    (Base models)
    ↓           ↓           ↓
  Pred₁      Pred₂      Pred₃
    └───────────┼───────────┘
                ↓
         [Pred₁, Pred₂, Pred₃]  (New features)
                ↓
           Meta-Model
                ↓
         Final Prediction
```

### Implementation

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

# Define base models
base_models = [
    ('dt', DecisionTreeClassifier(max_depth=5)),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('rf', RandomForestClassifier(n_estimators=50))
]

# Define meta-model
meta_model = LogisticRegression()

# Create stacking classifier
stacking_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5,  # Cross-validation for base model predictions
    stack_method='auto'  # 'predict_proba' if available
)

stacking_clf.fit(X_train, y_train)
y_pred = stacking_clf.predict(X_test)
```

### Key Idea

> Stacking **learns how to combine models** optimally, rather than just averaging or voting.

---

## 9. Distance Metrics

### Common Metrics

| Metric | Formula | Properties |
|--------|---------|------------|
| **Euclidean (L2)** | √Σ(xᵢ-yᵢ)² | Invariant to rotation |
| **Manhattan (L1)** | Σ\|xᵢ-yᵢ\| | Robust to outliers |
| **Minkowski** | (Σ\|xᵢ-yᵢ\|^p)^(1/p) | Generalization |
| **Chebyshev (L∞)** | max(\|xᵢ-yᵢ\|) | Maximum difference |
| **Cosine Similarity** | (Σxᵢyᵢ)/(‖x‖‖y‖) | Direction, not magnitude |

### Minkowski Family

| p | Name | Use Case |
|---|------|----------|
| 1 | Manhattan (L1) | Robust to outliers |
| 2 | Euclidean (L2) | General purpose |
| ∞ | Chebyshev | Maximum coordinate difference |

### Implementation

```python
from scipy.spatial.distance import euclidean, cityblock, cosine
import numpy as np

x = np.array([1, 2, 3])
y = np.array([4, 5, 6])

# Euclidean distance
print(f"Euclidean: {euclidean(x, y):.3f}")

# Manhattan distance
print(f"Manhattan: {cityblock(x, y):.3f}")

# Cosine distance (1 - similarity)
print(f"Cosine distance: {cosine(x, y):.3f}")

# Using sklearn
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity
dist_matrix = euclidean_distances(X)
sim_matrix = cosine_similarity(X)
```

---

## 10. KNN (K-Nearest Neighbors)

### Concept

Classify based on the **k closest training examples** in feature space.

```
New Point (?)
     ↓
Find K nearest neighbors
     ↓
Majority vote → Predicted class
```

### Algorithm

1. Calculate distance from new point to all training points
2. Select k closest points
3. Vote: Most common class among k neighbors

### Implementation

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# IMPORTANT: Scale features first!
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train KNN
knn = KNeighborsClassifier(
    n_neighbors=5,
    weights='uniform',    # or 'distance'
    metric='euclidean',   # or 'manhattan', 'minkowski'
    n_jobs=-1
)

knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)
```

### Choosing K

```python
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

# Test different k values
k_values = range(1, 31)
cv_scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring='accuracy')
    cv_scores.append(scores.mean())

# Plot
plt.figure(figsize=(10, 6))
plt.plot(k_values, cv_scores, 'b-o')
plt.xlabel('K')
plt.ylabel('Cross-Validation Accuracy')
plt.title('KNN: Choosing Optimal K')
plt.grid(True)
plt.show()

optimal_k = k_values[cv_scores.index(max(cv_scores))]
print(f"Optimal K: {optimal_k}")
```

### K Selection Guidelines

```
K too small → Sensitive to noise
K too large → Includes points from other classes

Rules of thumb:
├── Start with k = √n (n = training samples)
├── Use odd k for binary classification (avoid ties)
└── Cross-validate to find optimal k
```

### Why Normalize?

```python
# Without normalization:
# Distance dominated by features with large values

# Example:
# Michael: Age=30, Income=105,000, Children=4
# Andrea:  Age=35, Income=200,000, Children=1

# Distance = √[(30-35)² + (105000-200000)² + (4-1)²]
#          = √[25 + 9,025,000,000 + 9]
#          ≈ 95,000  # Dominated by Income!

# Solution: Always scale features before KNN
```

### Handling Categorical Features

| Approach | Description |
|----------|-------------|
| **One-Hot Encoding** | Binary vectors (low cardinality) |
| **Ordinal Encoding** | Integer mapping (ordered categories) |
| **Hamming Distance** | Count of differing categorical values |
| **Gower Distance** | Mixed numeric + categorical |

### KNN Pros and Cons

| Strengths | Weaknesses |
|-----------|------------|
| Simple to implement | Slow prediction (compare to all training data) |
| Easy to explain | Needs lots of memory |
| Robust to noisy data (with larger k) | Distance function design critical |
| Good for recommendations | Curse of dimensionality |

---

## 11. Model Comparison Pipeline

```python
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    StackingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import pandas as pd

# Define models
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss'),
    'CatBoost': CatBoostClassifier(iterations=100, random_state=42, verbose=0),
    'KNN': KNeighborsClassifier(n_neighbors=5)
}

# Compare with cross-validation
results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    results[name] = {
        'mean': scores.mean(),
        'std': scores.std()
    }
    print(f"{name:20s}: {scores.mean():.3f} (+/- {scores.std()*2:.3f})")

# Results DataFrame
results_df = pd.DataFrame(results).T
results_df.columns = ['Mean Accuracy', 'Std']
print(results_df.sort_values('Mean Accuracy', ascending=False))
```

---

## 12. Practical Examples

### Random Forest vs Decision Tree (California Housing)

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

# Load data
housing = fetch_california_housing()
X_train, X_test, y_train, y_test = train_test_split(
    housing.data, housing.target, test_size=0.35, random_state=42
)

# Train Decision Tree
dt = DecisionTreeRegressor()
dt.fit(X_train, y_train)

# Train Random Forest
rf = RandomForestRegressor(n_estimators=100, n_jobs=-1)
rf.fit(X_train, y_train)

# Compare scores
print("=== Test Set ===")
print(f"Random Forest R²: {rf.score(X_test, y_test):.3f}")
print(f"Decision Tree R²: {dt.score(X_test, y_test):.3f}")

print("\n=== Training Set (Overfitting Check) ===")
print(f"Random Forest R²: {rf.score(X_train, y_train):.3f}")
print(f"Decision Tree R²: {dt.score(X_train, y_train):.3f}")  # Usually 1.00!

# Visualization
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_test, rf.predict(X_test), alpha=0.5, label=f'RF (R²={rf.score(X_test, y_test):.2f})')
ax.scatter(y_test, dt.predict(X_test), alpha=0.5, label=f'DT (R²={dt.score(X_test, y_test):.2f})')
ax.plot([0, 5], [0, 5], 'k--')
ax.set_xlabel('Actual')
ax.set_ylabel('Predicted')
ax.legend()
plt.show()
```

### Feature Importance with TreeInterpreter

```python
# pip install treeinterpreter
from treeinterpreter import treeinterpreter
import numpy as np

# Get predictions decomposed by feature contributions
instances = X_test[:5]
prediction, biases, contributions = treeinterpreter.predict(rf, instances)

for i in range(len(instances)):
    print(f"\nInstance {i}:")
    print(f"  Bias (training mean): {biases[i]:.3f}")
    print(f"  Prediction: {prediction[i][0]:.3f}")
    print("  Feature contributions:")

    # Sort by absolute contribution
    sort_order = np.argsort(np.abs(contributions[i]))[::-1]
    for j in sort_order[:5]:  # Top 5
        print(f"    {housing.feature_names[j]}: {contributions[i][j]:+.3f}")
```

### XGBoost vs Random Forest

```python
import xgboost as xgb
from sklearn.metrics import r2_score

# Train XGBoost
xg_reg = xgb.XGBRegressor(verbosity=0)
xg_reg.fit(X_train, y_train)

# Compare
preds_xgb = xg_reg.predict(X_test)
preds_rf = rf.predict(X_test)

print(f"Random Forest R²: {rf.score(X_test, y_test):.3f}")
print(f"XGBoost R²: {r2_score(y_test, preds_xgb):.3f}")

# XGBoost built-in feature importance plot
from xgboost import plot_importance
plot_importance(xg_reg)
plt.show()
```

### CatBoost Example

```python
from catboost import CatBoostClassifier, Pool
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score, classification_report

# Load data
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Create CatBoost Pools
train_pool = Pool(X_train, y_train)
valid_pool = Pool(X_valid, y_valid)

# Train model
cbc = CatBoostClassifier(
    loss_function="Logloss",
    eval_metric="AUC",
    iterations=2000,
    learning_rate=0.03,
    depth=6,
    random_seed=42,
    verbose=200,
    use_best_model=True
)

cbc.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=100)

# Evaluate
proba = cbc.predict_proba(valid_pool)[:, 1]
pred = (proba >= 0.5).astype(int)
print(f"AUC: {roc_auc_score(y_valid, proba):.3f}")
print(classification_report(y_valid, pred))
```

### Stacking Ensemble Example

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Define base learners
base_learners = [
    ('dt', DecisionTreeClassifier(max_depth=9)),
    ('rf', RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1)),
    ('knn', make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=12))),
    ('ada', AdaBoostClassifier(n_estimators=50))
]

# Meta-model
meta_model = LogisticRegression(max_iter=500)

# Stacking
stacking = StackingClassifier(
    estimators=base_learners,
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1
)

stacking.fit(X_train, y_train)

# Compare all models
print("=== Model Comparison ===")
for name, model in base_learners:
    model.fit(X_train, y_train)
    print(f"{name}: {model.score(X_test, y_test):.3f}")
print(f"Stacking: {stacking.score(X_test, y_test):.3f}")
```

### Distance Metrics Comparison

```python
from sklearn.metrics.pairwise import (
    euclidean_distances,
    manhattan_distances,
    cosine_similarity,
    cosine_distances
)
import numpy as np

X = np.array([[1, 2, 3, 4]])
Y = np.array([[4, 3, 2, 1]])
Z = np.array([[1, 2, 2, 1]])

print("Distance Metrics Comparison")
print("=" * 50)
print(f"{'Metric':<25} {'X vs Y':<12} {'X vs Z':<12}")
print("-" * 50)
print(f"{'Euclidean':<25} {euclidean_distances(X, Y)[0,0]:<12.3f} {euclidean_distances(X, Z)[0,0]:<12.3f}")
print(f"{'Manhattan':<25} {manhattan_distances(X, Y)[0,0]:<12.3f} {manhattan_distances(X, Z)[0,0]:<12.3f}")
print(f"{'Cosine Similarity':<25} {cosine_similarity(X, Y)[0,0]:<12.3f} {cosine_similarity(X, Z)[0,0]:<12.3f}")
print(f"{'Cosine Distance':<25} {cosine_distances(X, Y)[0,0]:<12.3f} {cosine_distances(X, Z)[0,0]:<12.3f}")
```

### KNN with Iris Dataset

```python
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

# Load data
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Train KNN
knn = KNeighborsClassifier(n_neighbors=10, weights='uniform')
knn.fit(X_train, y_train)

# Evaluate
predictions = knn.predict(X_test)
print(f"Accuracy: {knn.score(X_test, y_test):.3f}")

# Per-class accuracy
for idx, class_name in enumerate(iris.target_names):
    mask = y_test == idx
    correct = sum((predictions == y_test) & mask)
    total = sum(mask)
    print(f"  {class_name}: {correct}/{total} correct")

# Visualize in 2D using PCA
pca = PCA(n_components=2)
X_train_2d = pca.fit_transform(X_train)
X_test_2d = pca.transform(X_test)

# Train KNN on 2D
knn_2d = KNeighborsClassifier(n_neighbors=10)
knn_2d.fit(X_train_2d, y_train)

# Create decision boundary
x_min, x_max = X_test_2d[:, 0].min() - 0.5, X_test_2d[:, 0].max() + 0.5
y_min, y_max = X_test_2d[:, 1].min() - 0.5, X_test_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(10, 8))
plt.contourf(xx, yy, Z, cmap=plt.cm.copper, alpha=0.4)
plt.scatter(X_test_2d[:, 0], X_test_2d[:, 1], c=y_test, cmap=plt.cm.prism)
plt.title('KNN Decision Boundaries (Iris - 2D PCA)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()
```

### Hamming vs Gower Distance

```python
import pandas as pd
from sklearn.metrics import pairwise_distances
# pip install gower
import gower

# Mixed data example
data = pd.DataFrame({
    "Age": [20, 40, 80],
    "Color": ["Red", "Blue", "Blue"],
    "Married": ["Yes", "Yes", "No"]
})
print("Data:")
print(data)

# Hamming Distance (categorical only, one-hot encoded)
X_cat = pd.get_dummies(data[["Color", "Married"]])
hamming = pairwise_distances(X_cat, metric="hamming")
print("\nHamming Distance Matrix (categorical):")
print(hamming)
# Interpretation:
# Row0 vs Row1: 2/4 different = 0.5
# Row0 vs Row2: 4/4 different = 1.0

# Gower Distance (mixed numeric + categorical)
gower_dist = gower.gower_matrix(data)
print("\nGower Distance Matrix (mixed):")
print(gower_dist)
# Gower normalizes numeric features and averages all distances
```

### MNIST Digit Classification with KNN

```python
from sklearn.datasets import fetch_openml
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import numpy as np

# Load MNIST (may take a moment)
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist.data / 255.0, mnist.target.astype(int)

# Use subset for speed
X_train, X_test, y_train, y_test = train_test_split(
    X[:10000], y[:10000], test_size=0.2, random_state=42
)

# Train KNN
knn = KNeighborsClassifier(n_neighbors=10, weights='uniform', n_jobs=-1)
knn.fit(X_train, y_train)

score = knn.score(X_test, y_test)
print(f"MNIST KNN Accuracy: {score:.3f}")

# Visualize some predictions
n_samples = 10
samples_idx = np.random.choice(len(X_test), n_samples, replace=False)
predictions = knn.predict(X_test[samples_idx])

fig, axes = plt.subplots(1, n_samples, figsize=(15, 2))
for i, (ax, idx) in enumerate(zip(axes, samples_idx)):
    ax.imshow(X_test[idx].reshape(28, 28), cmap='gray')
    ax.axis('off')
    color = 'green' if predictions[i] == y_test[idx] else 'red'
    ax.set_title(f"{predictions[i]}", color=color)
plt.suptitle('KNN MNIST Predictions (green=correct, red=wrong)')
plt.show()
```

### Income Prediction: Model Comparison

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np

# Assume X_train, X_test, y_train, y_test loaded from income data

models = {
    'Decision Tree': DecisionTreeClassifier(max_depth=9),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1),
    'KNN': KNeighborsClassifier(n_neighbors=12, n_jobs=-1),
    'AdaBoost': AdaBoostClassifier(n_estimators=50),
    'Logistic Regression': LogisticRegression(max_iter=1000)
}

print("=" * 50)
print(f"{'Model':<25} {'Train':<10} {'Test':<10}")
print("=" * 50)

for name, model in models.items():
    model.fit(X_train, y_train)
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"{name:<25} {train_score:<10.3f} {test_score:<10.3f}")

# Feature importance (Random Forest)
rf = models['Random Forest']
feature_rank = np.argsort(rf.feature_importances_)[::-1]
print("\nTop 10 Features (Random Forest):")
for i, idx in enumerate(feature_rank[:10]):
    print(f"  {i+1}. {feature_names[idx]}: {rf.feature_importances_[idx]:.3f}")
```

---

## 13. Quick Reference

### When to Use Each Method

```
Overfitting? (High variance)
├── Random Forest (Bagging)
└── More regularization

Underfitting? (High bias)
├── XGBoost/CatBoost (Boosting)
└── More complex model

Many categorical features?
└── CatBoost

Need interpretability?
├── Single Decision Tree (limited)
└── Feature importance from RF/XGBoost

Large dataset?
├── XGBoost/LightGBM (fast)
└── Random Forest (parallelizable)

Small dataset?
└── KNN (no training needed)
```

### Scikit-learn Imports

```python
# Ensemble methods
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
    BaggingClassifier
)

# KNN
from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor
)

# External libraries
from xgboost import XGBClassifier, XGBRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
# from lightgbm import LGBMClassifier, LGBMRegressor
```

### Key Hyperparameters

```
Random Forest:
├── n_estimators (100-500)
├── max_depth (5-20)
└── max_features ('sqrt', 'log2')

XGBoost:
├── n_estimators (100-1000)
├── max_depth (3-10)
├── learning_rate (0.01-0.3)
└── subsample, colsample_bytree (0.5-1.0)

KNN:
├── n_neighbors (odd number, try 3-21)
├── weights ('uniform', 'distance')
└── metric ('euclidean', 'manhattan')
```

### Ensemble Decision Tree

```
Problem Type?
├── Classification
│   ├── Tabular data
│   │   ├── Many categoricals → CatBoost
│   │   ├── Need speed → XGBoost/LightGBM
│   │   └── General → Random Forest
│   └── Want simplicity → KNN
└── Regression
    ├── Same logic as classification
    └── Use Regressor variants
```

---

## See Also

**Prerequisites**
- [Regression Models](../../ml-fundamentals/reference/regression_models.md) - Linear/logistic regression fundamentals that boosting methods extend; LASSO feature selection complements tree-based importance
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Cross-validation, train/test splits, and metrics (R², accuracy, AUC) used to evaluate ensemble performance

**Related Concepts**
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - How gradient boosting optimizes MSE, log loss, and custom objectives
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Feature importance from Random Forest/XGBoost complements manual feature engineering

**Advanced Topics**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Hyperparameter tuning with Optuna applies to XGBoost/CatBoost; early stopping patterns
- [Clustering Algorithms](./clustering_algorithms.md) - KNN distance metrics (Euclidean, Manhattan) shared between KNN classification and clustering
