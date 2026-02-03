# Classification Models

Decision Trees, Impurity Measures, ו-Tree-based Methods.

---

## Table of Contents

1. [Classification Overview](#1-classification-overview)
2. [Decision Trees](#2-decision-trees)
3. [Tree Induction (Training)](#3-tree-induction-training)
4. [Impurity Measures](#4-impurity-measures)
5. [Information Gain](#5-information-gain)
6. [Stopping Criteria](#6-stopping-criteria)
7. [Scikit-learn Implementation](#7-scikit-learn-implementation)
8. [Decision Trees: Pros and Cons](#8-decision-trees-pros-and-cons)
9. [Preventing Overfitting](#9-preventing-overfitting)
10. [Model Tuning](#10-model-tuning-hyperparameter-optimization)
11. [K-Nearest Neighbors](#11-k-nearest-neighbors-knn)
12. [Distance Metrics](#12-distance-metrics)
13. [Complete Classification Pipeline](#13-complete-classification-pipeline)
14. [Quick Reference](#quick-reference)

---

## 1. Classification Overview

### What is Classification?

Given a collection of records where each record has:
- **Attributes** (features)
- **Class label** (target category)

**Goal**: Find a model that predicts the class based on attribute values.

### Classification vs Regression

| Aspect | Classification | Regression |
|--------|---------------|------------|
| **Target** | Categorical (discrete) | Numeric (continuous) |
| **Output** | Class label | Numeric value |
| **Example** | Spam/Not spam | House price |

### Applications

- Medical diagnosis (symptoms → illness)
- Credit scoring (attributes → risk level)
- Fraud detection (transaction → fraud/legitimate)
- Face recognition
- Character/speech recognition
- Web advertising (click prediction)

---

## 2. Decision Trees

### Concept

- Sequence of branching (Boolean) tests
- Set of rules: IF conditions THEN class
- Not all attributes used in every path
- Can handle non-linear relationships

### Structure

```
           [Root Node]
          /           \
    [Internal]      [Internal]
    /    \          /    \
[Leaf] [Leaf]   [Leaf] [Leaf]
```

- **Root node**: First split
- **Internal nodes**: Decision points (tests)
- **Leaf nodes**: Class predictions
- **Branches**: Test outcomes

### Decision Tree Process

```
1. INDUCTION (Training)
   Training Data → Build Tree (fit)

2. DEDUCTION (Prediction)
   New Data → Apply Tree → Predict Class
```

### Uses of Decision Trees

1. **Prediction**: Classify future cases
2. **Knowledge extraction**: Interpretable rules
3. **Compression**: Simpler than raw data
4. **Outlier detection**: Find exceptions

---

## 3. Tree Induction (Training)

### Hunt's Algorithm

Build tree recursively by partitioning records into purer subsets:

```
function BuildTree(D, attributes):
    if all records in D have same class:
        return Leaf(class)

    if attributes is empty:
        return Leaf(majority class in D)

    best_attr = SelectBestAttribute(D, attributes)
    tree = Node(best_attr)

    for each value v of best_attr:
        D_v = records in D where best_attr = v
        if D_v is empty:
            tree.add_child(Leaf(majority class in D))
        else:
            tree.add_child(BuildTree(D_v, attributes - best_attr))

    return tree
```

### Attribute Types for Splitting

| Type | Description | Split Options |
|------|-------------|---------------|
| **Nominal** | Categories (no order) | Multi-way or Binary |
| **Ordinal** | Ordered categories | Multi-way or Binary (preserve order) |
| **Continuous** | Numeric values | Binary: A < v or A ≥ v |

### Splitting Continuous Attributes

1. **Sort** values
2. **Consider** each midpoint as potential split
3. **Evaluate** each split using impurity measure
4. **Choose** split with best impurity reduction

---

## 4. Impurity Measures

### Goal

Find splits that create **homogeneous** (pure) child nodes.

### Entropy

```
Entropy(t) = -Σ p(j|t) × log₂(p(j|t))
```

- **Maximum** (log₂(nc)): Equal distribution → impure
- **Minimum** (0): All same class → pure

**Example (binary):**
```python
import numpy as np

def entropy(p):
    """Entropy for binary classification"""
    if p == 0 or p == 1:
        return 0
    return -p * np.log2(p) - (1-p) * np.log2(1-p)

# Examples
entropy(0.5)   # 1.0 (maximum impurity)
entropy(0.75)  # 0.81
entropy(1.0)   # 0.0 (pure)
```

### Gini Impurity

```
Gini(t) = 1 - Σ [p(j|t)]²
```

- **Maximum** (1 - 1/nc): Equal distribution
- **Minimum** (0): All same class

**Example:**
```python
def gini(p):
    """Gini impurity for binary classification"""
    return 1 - p**2 - (1-p)**2

# Or equivalently: 2 * p * (1 - p)
gini(0.5)   # 0.5 (maximum)
gini(0.75)  # 0.375
gini(1.0)   # 0.0 (pure)
```

### Classification Error

```
Error(t) = 1 - max[p(j|t)]
```

- Simple but less sensitive to changes in probability

### Comparison

| Measure | Formula | Best For |
|---------|---------|----------|
| **Entropy** | -Σ p log(p) | Information-theoretic |
| **Gini** | 1 - Σ p² | Default in scikit-learn |
| **Error** | 1 - max(p) | Simple cases |

---

## 5. Information Gain

### Concept

Measures **reduction in entropy** from a split:

```
IG(split) = Entropy(parent) - Σ (nᵢ/N) × Entropy(childᵢ)
```

- Choose split that **maximizes** Information Gain
- Equivalent to minimizing weighted child entropy

### Example Calculation

```
Parent: 53% class A, 47% class B
Entropy(parent) = -0.53×log₂(0.53) - 0.47×log₂(0.47) = 0.99

Split on "Balance >= 50K":
  Left (Balance < 50K):  92% A, 8% B  → Entropy = 0.39
  Right (Balance >= 50K): 24% A, 76% B → Entropy = 0.79

  Proportions: 43% left, 57% right

IG = 0.99 - (0.43 × 0.39 + 0.57 × 0.79) = 0.37
```

### Gini Gain (Alternative)

```
GiniGain = Gini(parent) - Σ (nᵢ/N) × Gini(childᵢ)
```

---

## 6. Stopping Criteria

### When to Stop Splitting?

1. **All records same class** - Perfect purity
2. **All records same attributes** - Can't split further
3. **Max depth reached** (`max_depth`)
4. **Too few samples** (`min_samples_split`, `min_samples_leaf`)
5. **Insufficient gain** (`min_impurity_decrease`)

### Scikit-learn Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `max_depth` | Maximum tree depth | None |
| `min_samples_split` | Min samples to split node | 2 |
| `min_samples_leaf` | Min samples in leaf | 1 |
| `min_impurity_decrease` | Min impurity decrease | 0.0 |
| `max_features` | Features to consider | None (all) |

---

## 7. Scikit-learn Implementation

### Decision Tree Classifier

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Prepare data
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop(columns=['target'])
y = df_encoded['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train
clf = DecisionTreeClassifier(
    criterion='gini',        # or 'entropy'
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)
clf.fit(X_train, y_train)

# Predict
y_pred = clf.predict(X_test)

# Evaluate
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(classification_report(y_test, y_pred))
```

### Decision Tree Regressor

```python
from sklearn.tree import DecisionTreeRegressor

reg = DecisionTreeRegressor(
    max_depth=5,
    min_samples_split=10
)
reg.fit(X_train, y_train)
y_pred = reg.predict(X_test)
```

### Visualize Tree

```python
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(20, 10))
plot_tree(
    clf,
    feature_names=X.columns,
    class_names=['No', 'Yes'],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.tight_layout()
plt.show()
```

### Export Tree Rules

```python
from sklearn.tree import export_text

rules = export_text(clf, feature_names=list(X.columns))
print(rules)
```

### Feature Importance

```python
importances = pd.DataFrame({
    'feature': X.columns,
    'importance': clf.feature_importances_
}).sort_values('importance', ascending=False)

print(importances)

# Plot
importances.plot(x='feature', y='importance', kind='barh')
plt.title('Feature Importance')
plt.show()
```

---

## 8. Decision Trees: Pros and Cons

### Advantages

| Advantage | Description |
|-----------|-------------|
| **Fast** | Inexpensive to build and predict |
| **Interpretable** | Easy to understand rules |
| **Flexible** | Handles numeric, categorical, ordinal |
| **Non-parametric** | No assumptions about distribution |
| **Handles non-linearity** | Can model complex boundaries |

### Disadvantages

| Disadvantage | Description |
|--------------|-------------|
| **Unstable** | Small data changes → different tree |
| **Overfitting** | Tends to overfit without pruning |
| **Greedy** | Locally optimal, not globally |
| **Bias** | Prefers features with many levels |
| **Boundaries** | Only axis-parallel splits |

### When to Use

| Use Decision Tree | Use Logistic Regression |
|-------------------|------------------------|
| High non-linearity | Linear relationships |
| Need interpretability | Probability estimates |
| Mixed data types | Fewer features |
| Feature importance | Statistical inference |

---

## 9. Preventing Overfitting

### Pre-pruning (Early Stopping)

```python
clf = DecisionTreeClassifier(
    max_depth=5,              # Limit depth
    min_samples_split=20,     # Min samples to split
    min_samples_leaf=10,      # Min samples in leaf
    min_impurity_decrease=0.01  # Min gain required
)
```

### Post-pruning (Cost Complexity)

```python
# Find optimal alpha using cross-validation
from sklearn.model_selection import cross_val_score

# Get cost complexity pruning path
path = clf.cost_complexity_pruning_path(X_train, y_train)
alphas = path.ccp_alphas

# Test each alpha
scores = []
for alpha in alphas:
    clf_temp = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42)
    score = cross_val_score(clf_temp, X_train, y_train, cv=5)
    scores.append(score.mean())

# Use best alpha
best_alpha = alphas[np.argmax(scores)]
clf_pruned = DecisionTreeClassifier(ccp_alpha=best_alpha)
clf_pruned.fit(X_train, y_train)
```

### Cross-Validation for Hyperparameters

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 5, 10],
    'criterion': ['gini', 'entropy']
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy'
)
grid_search.fit(X_train, y_train)

print(f"Best params: {grid_search.best_params_}")
print(f"Best score: {grid_search.best_score_:.3f}")

best_clf = grid_search.best_estimator_
```

---

## 10. Model Tuning (Hyperparameter Optimization)

### Parameters vs Hyperparameters

| Aspect | Parameters | Hyperparameters |
|--------|------------|-----------------|
| **When set** | During training | Before training |
| **How learned** | Optimization (gradient descent) | Manual or search |
| **Examples** | Weights, coefficients | Learning rate, max_depth |
| **Adjusted by** | Algorithm | Data scientist |

### Grid Search

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# Define parameter grid
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

# Create classifier
rf = RandomForestClassifier(random_state=42)

# Perform grid search with cross-validation
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,          # Use all CPU cores
    verbose=1
)

grid_search.fit(X_train, y_train)

print("Best Hyperparameters:", grid_search.best_params_)
print("Best CV Score:", grid_search.best_score_)

# Use best model
best_model = grid_search.best_estimator_
```

### Randomized Search (Faster Alternative)

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

# Define distributions
param_distributions = {
    'n_estimators': randint(100, 500),
    'max_depth': [None, 5, 10, 15, 20],
    'min_samples_split': randint(2, 20),
    'min_samples_leaf': randint(1, 10),
    'max_features': ['sqrt', 'log2', None]
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_distributions,
    n_iter=50,          # Number of random combinations
    cv=5,
    scoring='accuracy',
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)
print(f"Best Hyperparameters: {random_search.best_params_}")
```

### Scoring Metrics for GridSearchCV

| Problem | Metric | GridSearchCV scoring |
|---------|--------|---------------------|
| Classification | Accuracy | `'accuracy'` |
| Classification | F1 | `'f1'` or `'f1_weighted'` |
| Classification | ROC AUC | `'roc_auc'` |
| Regression | MSE | `'neg_mean_squared_error'` |
| Regression | R² | `'r2'` |

---

## 11. K-Nearest Neighbors (KNN)

### Concept

Classify based on majority vote of k nearest neighbors:

```python
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.datasets import load_iris

# Load data
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# KNN Classifier
knn = KNeighborsClassifier(n_neighbors=5, weights='uniform', n_jobs=-1)
knn.fit(X_train, y_train)

print(f'KNN Score: {knn.score(X_test, y_test):.3f}')
print(f'Predictions: {knn.predict(X_test[:5])}')
print(f'Probabilities:\n{knn.predict_proba(X_test[:5])}')
```

### Find Nearest Neighbors

```python
from sklearn.neighbors import NearestNeighbors

# Fit nearest neighbors model
nbrs = NearestNeighbors(n_neighbors=3, algorithm='ball_tree')
nbrs.fit(X_train)

# Get neighbors and distances
distances, indices = nbrs.kneighbors(X_test[:3])
print('Neighbor indices:', indices)
print('Distances:', distances)

# Connectivity graph (sparse matrix)
graph = nbrs.kneighbors_graph(X_train)
print('Connections:\n', graph.toarray()[:5])
```

### KNN Parameters

| Parameter | Options | Effect |
|-----------|---------|--------|
| `n_neighbors` | int | More neighbors = smoother boundary |
| `weights` | 'uniform', 'distance' | Weight by distance |
| `algorithm` | 'auto', 'ball_tree', 'kd_tree', 'brute' | Search algorithm |
| `metric` | 'euclidean', 'manhattan', 'cosine' | Distance metric |

---

## 12. Distance Metrics

### Common Distance Metrics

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

# Euclidean: sqrt(sum((x-y)²))
print(f'Euclidean X-Y: {euclidean_distances(X, Y)[0,0]:.3f}')
print(f'Euclidean X-Z: {euclidean_distances(X, Z)[0,0]:.3f}')

# Manhattan: sum(|x-y|)
print(f'Manhattan X-Y: {manhattan_distances(X, Y)[0,0]:.3f}')

# Cosine Similarity: dot(x,y) / (||x|| * ||y||)
print(f'Cosine Similarity X-Y: {cosine_similarity(X, Y)[0,0]:.3f}')

# Cosine Distance: 1 - cosine_similarity
print(f'Cosine Distance X-Y: {cosine_distances(X, Y)[0,0]:.3f}')
```

### Handling Categorical Features

**Hamming Distance** - counts mismatches:

```python
from sklearn.metrics import pairwise_distances
import pandas as pd

data = pd.DataFrame({
    "Age": [20, 40, 80],
    "Color": ["Red", "Blue", "Blue"],
    "Married": ["Yes", "Yes", "No"]
})

# One-hot encode categoricals
X_cat = pd.get_dummies(data[["Color", "Married"]])
hamming = pairwise_distances(X_cat, metric="hamming")
print("Hamming Distance Matrix:")
print(hamming)
```

**Gower Distance** - handles mixed data:

```python
# pip install gower
import gower

# Gower handles numeric + categorical automatically
gower_dist = gower.gower_matrix(data)
print("Gower Distance Matrix:")
print(gower_dist)
```

### Distance Metrics Summary

| Metric | Formula | Use Case |
|--------|---------|----------|
| **Euclidean** | √Σ(xᵢ-yᵢ)² | Default, continuous data |
| **Manhattan** | Σ\|xᵢ-yᵢ\| | Grid-like paths, robust to outliers |
| **Cosine** | 1 - (x·y)/(‖x‖‖y‖) | Text, high-dimensional sparse |
| **Hamming** | #mismatches / #features | Binary/categorical only |
| **Gower** | avg(normalized differences) | Mixed numeric + categorical |

---

## 13. Complete Classification Pipeline

### Multi-Model Comparison

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

# Models to compare
models = {
    'Decision Tree': DecisionTreeClassifier(max_depth=9, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10,
                                            min_samples_leaf=5, n_jobs=-1, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=12, n_jobs=-1),
    'AdaBoost': AdaBoostClassifier(n_estimators=50, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

# Train and evaluate
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    results[name] = {'train': train_score, 'test': test_score}
    print(f'{name}: Train={train_score:.3f}, Test={test_score:.3f}')
```

### Classification Report

```python
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Best model predictions
best_model = models['Random Forest']
y_pred = best_model.predict(X_test)

# Detailed report
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
```

---

## Quick Reference

### Impurity Formulas

```
Entropy:  H(t) = -Σ pⱼ log₂(pⱼ)
Gini:     G(t) = 1 - Σ pⱼ²
Error:    E(t) = 1 - max(pⱼ)

Information Gain = H(parent) - Σ(nᵢ/N)H(childᵢ)
```

### Scikit-learn Cheat Sheet

```python
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    plot_tree,
    export_text
)

# Classification
clf = DecisionTreeClassifier(criterion='gini', max_depth=5)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)

# Feature importance
clf.feature_importances_

# Visualization
plot_tree(clf, filled=True)
export_text(clf, feature_names=list(X.columns))
```

### Decision Tree vs Logistic Regression

```
Linear relationship?
├── Yes → Logistic Regression
└── No (non-linear) → Decision Tree

Need interpretable rules?
├── Yes → Decision Tree
└── No → Either works

Want probability calibration?
├── Yes → Logistic Regression
└── No → Either works
```

---

## See Also

**Related Concepts**
- [Clustering Algorithms](../../ml-advanced/reference/clustering_algorithms.md) - Unsupervised counterpart to classification; groups data without labels
- [Classification with Neural Networks](../../deep-learning-core/reference/classification_nn.md) - Extends classification to deep learning with multi-layer perceptrons

**Prerequisites**
- [Model Evaluation](./model_evaluation.md) - Confusion matrix, precision, recall, F1-score for evaluating classifiers

**Advanced Topics**
- [Ensemble Methods](../../ml-advanced/reference/ensemble_methods.md) - Random Forest and boosting combine multiple decision trees for better classification
