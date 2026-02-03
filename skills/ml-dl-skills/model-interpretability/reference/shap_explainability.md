# SHAP Explainability Reference

> Complete guide to SHAP (SHapley Additive exPlanations) for model interpretability.

## Table of Contents
1. [Shapley Value Theory](#shapley-value-theory)
2. [SHAP Explainers](#shap-explainers)
3. [Visualization Types](#visualization-types)
4. [Interaction Values](#interaction-values)
5. [Multi-Class SHAP](#multi-class-shap)
6. [Practical Tips](#practical-tips)

---

## Shapley Value Theory

### Game Theory Origin

```
Shapley Values (Lloyd Shapley, 1953 - Nobel Prize 2012):

Problem: How to fairly distribute a payout among players in a cooperative game?

Solution: Each player's contribution = average marginal contribution
          across ALL possible coalitions of players.

ML Analogy:
  Players    = Features
  Game       = Model prediction
  Payout     = Prediction value (deviation from expected value)
  Coalition  = Subset of features

Formula:
  phi_i = SUM over S (subset not containing i):
    |S|!(|F|-|S|-1)! / |F|! * [f(S union {i}) - f(S)]

Where:
  phi_i = Shapley value for feature i
  S     = subset of features (without i)
  F     = set of all features
  f(S)  = model prediction using only features in S
```

### Why Shapley Values for ML?

```
Key Properties (SHAP inherits these guarantees):

1. Efficiency:    sum of all SHAP values = f(x) - E[f(x)]
                  (they fully explain the prediction)

2. Symmetry:      if two features contribute equally, they get equal values

3. Dummy:         a feature that never contributes gets value = 0

4. Additivity:    SHAP of combined models = sum of individual SHAPs

These are the ONLY values satisfying all four properties simultaneously.
```

### SHAP Value Intuition

```python
import shap
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Train a model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Create SHAP explainer
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

# For a single prediction:
# base_value + sum(shap_values) = model_prediction
# E[f(x)]   + contributions    = f(x)

# Verify the efficiency property
sample_idx = 0
base = shap_values.base_values[sample_idx]
contributions = shap_values.values[sample_idx].sum()
prediction = model.predict_proba(X_test[sample_idx:sample_idx+1])[0, 1]
print(f"Base: {base:.4f} + SHAP sum: {contributions:.4f} = {base + contributions:.4f}")
print(f"Model prediction: {prediction:.4f}")
# These should match (within floating point tolerance)
```

---

## SHAP Explainers

### TreeExplainer (Fastest for Tree Models)

```python
# Exact Shapley values in polynomial time for tree-based models
# Supports: XGBoost, LightGBM, CatBoost, sklearn trees/forests

import xgboost as xgb

model = xgb.XGBClassifier(n_estimators=200, max_depth=6)
model.fit(X_train, y_train)

# TreeExplainer - uses the tree structure directly
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# For binary classification: shap_values is array of shape (n_samples, n_features)
# For multi-class: list of arrays, one per class

# Feature interactions (pairwise)
shap_interaction = explainer.shap_interaction_values(X_test)
# Shape: (n_samples, n_features, n_features)

# Speed benchmark:
# TreeExplainer:  ~1 second for 1000 samples
# KernelExplainer: ~10 minutes for 1000 samples
```

### DeepExplainer (Neural Networks)

```python
import torch
import shap

# For PyTorch models
background = X_train[:100]  # Background dataset (representative subset)
explainer = shap.DeepExplainer(model, torch.tensor(background).float())
shap_values = explainer.shap_values(torch.tensor(X_test[:50]).float())

# For Keras/TensorFlow models
import tensorflow as tf
explainer = shap.DeepExplainer(keras_model, background)
shap_values = explainer.shap_values(X_test[:50])

# DeepExplainer uses DeepLIFT algorithm internally
# Approximation - not exact Shapley values, but fast and effective
# Best for: fully connected networks, CNNs
```

### KernelExplainer (Model-Agnostic)

```python
# Works with ANY model - treats it as a black box
# Uses a weighted linear regression to estimate SHAP values

# Use a representative background (kmeans summary for speed)
background = shap.kmeans(X_train, 50)  # Summarize to 50 clusters

explainer = shap.KernelExplainer(model.predict_proba, background)
shap_values = explainer.shap_values(X_test[:20], nsamples=500)
# nsamples controls accuracy vs speed tradeoff

# IMPORTANT: KernelExplainer is SLOW
# Use only when no specialized explainer is available
# Tip: Reduce background size and nsamples for exploration,
#       increase for final results
```

### GradientExplainer (Gradient-Based)

```python
# Combines SHAP with Integrated Gradients
# Faster than DeepExplainer for large networks

background = X_train[:200]
explainer = shap.GradientExplainer(model, torch.tensor(background).float())
shap_values = explainer.shap_values(torch.tensor(X_test[:50]).float())

# Best for: large neural networks where DeepExplainer is too slow
# Uses expected gradients (extension of integrated gradients)
```

### Choosing the Right Explainer

```
Decision Tree:

Is your model tree-based? (XGBoost, LightGBM, RF, etc.)
├── YES --> TreeExplainer (exact, fast)
└── NO
    ├── Is it a neural network?
    │   ├── Small/medium network --> DeepExplainer
    │   └── Large network --> GradientExplainer
    └── Other model type --> KernelExplainer (slow but universal)

Performance Comparison (1000 samples, 20 features):
  TreeExplainer:     ~0.5 seconds
  DeepExplainer:     ~5 seconds
  GradientExplainer: ~10 seconds
  KernelExplainer:   ~600 seconds (10 minutes)
```

---

## Visualization Types

### Summary Plot (Global Feature Importance)

```python
# Beeswarm plot - shows distribution of SHAP values per feature
shap.summary_plot(shap_values, X_test, feature_names=feature_names)

# Bar plot - mean absolute SHAP value per feature
shap.summary_plot(shap_values, X_test, plot_type="bar",
                  feature_names=feature_names)

# Using the new API:
shap.plots.beeswarm(shap_values)
shap.plots.bar(shap_values)
```

### Waterfall Plot (Single Prediction Explanation)

```python
# Explains one prediction: how each feature pushes from base to output
shap.plots.waterfall(shap_values[0])

# Shows:
# - Base value (expected model output)
# - Each feature's positive/negative contribution
# - Final prediction value
# Great for explaining individual decisions to stakeholders
```

### Force Plot (Single or Multiple Predictions)

```python
# Single prediction - interactive horizontal bar
shap.force_plot(explainer.expected_value, shap_values[0],
                X_test.iloc[0], feature_names=feature_names)

# Multiple predictions - stacked interactive visualization
shap.force_plot(explainer.expected_value, shap_values[:100],
                X_test.iloc[:100], feature_names=feature_names)

# Note: force_plot requires JavaScript; use matplotlib=True for static
shap.force_plot(explainer.expected_value, shap_values[0],
                X_test.iloc[0], matplotlib=True)
```

### Dependence Plot (Feature Effect)

```python
# Shows how a single feature affects predictions
# Automatically colors by the feature it interacts with most
shap.dependence_plot("feature_name", shap_values, X_test,
                     feature_names=feature_names)

# Specify interaction feature manually
shap.dependence_plot("age", shap_values, X_test,
                     interaction_index="income",
                     feature_names=feature_names)

# New API
shap.plots.scatter(shap_values[:, "age"], color=shap_values[:, "income"])
```

### Bar Plot (Aggregated Importance)

```python
# Global feature importance (mean |SHAP|)
shap.plots.bar(shap_values)

# Top N features
shap.plots.bar(shap_values, max_display=10)

# Grouped bar plot for multi-output
shap.plots.bar(shap_values, max_display=15)
```

### Heatmap (Patterns Across Samples)

```python
# Shows SHAP values for many samples, ordered by similarity
shap.plots.heatmap(shap_values[:100])

# Useful for discovering clusters of explanation patterns
```

---

## Interaction Values

### Computing Feature Interactions

```python
# TreeExplainer supports exact interaction values
explainer = shap.TreeExplainer(model)
interaction_values = explainer.shap_interaction_values(X_test)
# Shape: (n_samples, n_features, n_features)

# Main effects on diagonal: interaction_values[:, i, i]
# Interaction effects off-diagonal: interaction_values[:, i, j]

# Visualize interactions
shap.summary_plot(interaction_values, X_test,
                  feature_names=feature_names)

# Top interactions
import pandas as pd
n_features = len(feature_names)
interaction_matrix = np.abs(interaction_values).mean(axis=0)
np.fill_diagonal(interaction_matrix, 0)  # Remove main effects

# Find strongest interactions
pairs = []
for i in range(n_features):
    for j in range(i+1, n_features):
        pairs.append((feature_names[i], feature_names[j],
                      interaction_matrix[i, j]))
pairs.sort(key=lambda x: x[2], reverse=True)
print("Top 5 feature interactions:")
for f1, f2, strength in pairs[:5]:
    print(f"  {f1} x {f2}: {strength:.4f}")
```

---

## Multi-Class SHAP

### Handling Multiple Classes

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)  # y has 3 classes: 0, 1, 2

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
# Returns list of 3 arrays, one per class

# Summary plot for class 1
shap.summary_plot(shap_values[1], X_test,
                  feature_names=feature_names,
                  title="SHAP values for Class 1")

# Bar plot comparing all classes
shap.summary_plot(shap_values, X_test, plot_type="bar",
                  feature_names=feature_names,
                  class_names=["Class 0", "Class 1", "Class 2"])

# Waterfall for specific class and sample
# Using new API with multi-output Explanation object
explainer_new = shap.Explainer(model, X_train)
sv = explainer_new(X_test)
# sv.values has shape (n_samples, n_features, n_classes)
shap.plots.waterfall(sv[0, :, 1])  # Sample 0, Class 1
```

---

## Practical Tips

### Handling Large Datasets

```python
# Problem: SHAP is slow on large datasets
# Solution 1: Subsample for explanation
sample_idx = np.random.choice(len(X_test), size=500, replace=False)
shap_values = explainer(X_test[sample_idx])

# Solution 2: Use background summarization
background = shap.kmeans(X_train, 100)  # Compress to 100 centroids
explainer = shap.KernelExplainer(model.predict, background)

# Solution 3: For TreeExplainer - use approximate mode
explainer = shap.TreeExplainer(model, X_train,
                                feature_perturbation="interventional",
                                model_output="probability")

# Solution 4: Parallelize (for KernelExplainer)
# Split X_test into chunks and run in parallel processes
```

### Common Pitfalls and Solutions

```
Pitfall 1: Correlated Features
  Problem:  SHAP distributes importance among correlated features
  Solution: Group correlated features or use domain knowledge to merge

Pitfall 2: Background Data Choice
  Problem:  KernelExplainer results depend on background data
  Solution: Use representative sample; try shap.kmeans() or shap.sample()

Pitfall 3: Probability vs Log-Odds
  Problem:  TreeExplainer defaults to log-odds for classifiers
  Solution: Set model_output="probability" for interpretable scale

Pitfall 4: Categorical Features
  Problem:  One-hot encoded features split importance
  Solution: Use native categorical support (LightGBM/CatBoost)
            or aggregate SHAP values for related dummies

Pitfall 5: Slow KernelExplainer
  Problem:  Takes hours on moderate datasets
  Solution: Reduce nsamples (start with 100, increase gradually)
            Use kmeans background (50-100 centroids)
            Switch to TreeExplainer if possible
```

### Production SHAP Pipeline

```python
import shap
import joblib
import pandas as pd

class SHAPExplainer:
    """Production-ready SHAP explanation pipeline."""

    def __init__(self, model, X_background, feature_names):
        self.model = model
        self.feature_names = feature_names

        # Choose explainer based on model type
        model_type = type(model).__name__
        if model_type in ['XGBClassifier', 'LGBMClassifier',
                          'RandomForestClassifier', 'GradientBoostingClassifier']:
            self.explainer = shap.TreeExplainer(model)
        else:
            background = shap.kmeans(X_background, 50)
            self.explainer = shap.KernelExplainer(model.predict_proba, background)

    def explain_single(self, x):
        """Explain a single prediction."""
        sv = self.explainer.shap_values(x.values.reshape(1, -1))
        return dict(zip(self.feature_names, sv[0]))

    def explain_batch(self, X, top_k=5):
        """Return top-k features for each prediction."""
        sv = self.explainer.shap_values(X)
        results = []
        for i in range(len(X)):
            feature_importance = dict(zip(self.feature_names, sv[i]))
            sorted_features = sorted(feature_importance.items(),
                                     key=lambda x: abs(x[1]), reverse=True)
            results.append(sorted_features[:top_k])
        return results

    def global_importance(self, X, top_k=10):
        """Return global feature importance ranking."""
        sv = self.explainer.shap_values(X)
        mean_abs = np.abs(sv).mean(axis=0)
        ranking = sorted(zip(self.feature_names, mean_abs),
                         key=lambda x: x[1], reverse=True)
        return ranking[:top_k]
```

---

## Cross-References

- **Feature Importance Methods** --> `feature_importance.md` for MDI, Permutation, PDP
- **Model Debugging** --> `model_debugging.md` for systematic error analysis
- **Visualization Tools** --> `visualization_tools.md` for Grad-CAM, attention maps
