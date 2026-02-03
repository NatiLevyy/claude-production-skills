# Feature Importance Methods Reference

> Complete guide to understanding, computing, and comparing feature importance methods.

## Table of Contents
1. [MDI - Mean Decrease in Impurity](#mdi---mean-decrease-in-impurity)
2. [Permutation Importance](#permutation-importance)
3. [Drop Column Importance](#drop-column-importance)
4. [Partial Dependence Plots](#partial-dependence-plots)
5. [Individual Conditional Expectation](#individual-conditional-expectation)
6. [Comparing Methods](#comparing-methods)
7. [Feature Selection Using Importance](#feature-selection-using-importance)

---

## MDI - Mean Decrease in Impurity

### How MDI Works

```
MDI (Gini Importance / Impurity-Based Importance):

For each feature, sum the weighted impurity decrease across
all nodes in all trees where that feature is used for splitting.

  Importance(feature_j) = SUM over all trees T:
    SUM over all nodes using feature_j:
      (n_samples_at_node / n_total) * delta_impurity

Where delta_impurity = impurity_parent - weighted_avg(impurity_children)

For classification: impurity = Gini index or entropy
For regression:     impurity = variance (MSE)
```

### MDI Implementation

```python
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np

# Train model
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# MDI importance (built-in)
mdi_importance = rf.feature_importances_

# Display sorted importance
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': mdi_importance
}).sort_values('importance', ascending=False)

print(importance_df.head(10))

# Visualize
import matplotlib.pyplot as plt

top_n = 15
top_features = importance_df.head(top_n)
plt.figure(figsize=(10, 6))
plt.barh(range(top_n), top_features['importance'].values[::-1])
plt.yticks(range(top_n), top_features['feature'].values[::-1])
plt.xlabel('Mean Decrease in Impurity')
plt.title('Feature Importance (MDI)')
plt.tight_layout()
plt.show()
```

### Known Biases of MDI

```
CRITICAL: MDI has well-documented biases!

Bias 1: High-cardinality features get inflated importance
  - A random ID column will appear "important"
  - Features with more unique values get more split opportunities
  - Example: zip_code > age > gender (by cardinality, not true importance)

Bias 2: Correlated features split importance unpredictably
  - Two correlated features each get ~half the importance
  - Neither appears as important as it truly is
  - Removing one makes the other jump in importance

Bias 3: MDI is computed on training data
  - Can reflect overfitting patterns, not true signal
  - Noisy features used in deep splits may appear important

Bias 4: Numerically unstable across random seeds
  - Different random_state gives different orderings
  - Especially for mid-tier features

Rule of Thumb: Use MDI for quick exploration only.
               Always validate with permutation importance.
```

---

## Permutation Importance

### Theory

```
Permutation Importance (Breiman, 2001):

Algorithm:
1. Compute baseline score on validation set: score_base
2. For each feature j:
   a. Randomly shuffle feature j in validation set
   b. Compute score on shuffled data: score_permuted
   c. importance_j = score_base - score_permuted
3. Repeat K times (typically K=5-10) for stability

Intuition: If a feature is important, shuffling it destroys
the relationship with the target, causing a big drop in performance.

Advantages over MDI:
- Computed on validation/test data (not training)
- Model-agnostic (works with ANY model)
- No bias toward high-cardinality features
- Directly tied to predictive performance
```

### Implementation

```python
from sklearn.inspection import permutation_importance

# Compute permutation importance on VALIDATION set (not training!)
perm_result = permutation_importance(
    rf, X_val, y_val,
    n_repeats=10,           # Number of shuffles per feature
    random_state=42,
    scoring='accuracy',     # Or 'roc_auc', 'f1', 'neg_mean_squared_error'
    n_jobs=-1               # Parallelize across features
)

# Results contain mean, std, and individual trial importances
perm_df = pd.DataFrame({
    'feature': feature_names,
    'importance_mean': perm_result.importances_mean,
    'importance_std': perm_result.importances_std
}).sort_values('importance_mean', ascending=False)

print(perm_df.head(10))

# Visualize with error bars
top_n = 15
top = perm_df.head(top_n)
plt.figure(figsize=(10, 6))
plt.barh(range(top_n), top['importance_mean'].values[::-1],
         xerr=top['importance_std'].values[::-1], capsize=3)
plt.yticks(range(top_n), top['feature'].values[::-1])
plt.xlabel('Mean Accuracy Decrease')
plt.title('Permutation Importance (Validation Set)')
plt.tight_layout()
plt.show()
```

### Custom Permutation Importance

```python
def custom_permutation_importance(model, X, y, metric_fn, n_repeats=10):
    """
    Custom implementation with full control.

    Parameters:
        model: fitted model with .predict() or .predict_proba()
        X: validation features (DataFrame or array)
        y: validation target
        metric_fn: callable(y_true, y_pred) -> score (higher is better)
        n_repeats: number of shuffle repetitions
    """
    baseline_score = metric_fn(y, model.predict(X))
    importances = np.zeros((n_repeats, X.shape[1]))

    for r in range(n_repeats):
        for col_idx in range(X.shape[1]):
            X_permuted = X.copy()
            if isinstance(X_permuted, pd.DataFrame):
                X_permuted.iloc[:, col_idx] = np.random.permutation(
                    X_permuted.iloc[:, col_idx].values
                )
            else:
                X_permuted[:, col_idx] = np.random.permutation(
                    X_permuted[:, col_idx]
                )
            permuted_score = metric_fn(y, model.predict(X_permuted))
            importances[r, col_idx] = baseline_score - permuted_score

    return {
        'importances_mean': importances.mean(axis=0),
        'importances_std': importances.std(axis=0),
        'importances': importances
    }
```

---

## Drop Column Importance

### Theory and Implementation

```
Drop Column Importance (most reliable, most expensive):

Algorithm:
1. Train model on ALL features, evaluate: score_full
2. For each feature j:
   a. Train a NEW model WITHOUT feature j
   b. Evaluate: score_without_j
   c. importance_j = score_full - score_without_j

Advantages:
- Most accurate measure of true feature importance
- Accounts for feature interactions properly
- Not affected by correlation artifacts

Disadvantages:
- Requires retraining the model N times (one per feature)
- Extremely expensive for large datasets or slow models
- Result depends on specific train/test split
```

```python
from sklearn.model_selection import cross_val_score

def drop_column_importance(model_class, model_params, X, y, feature_names,
                           cv=5, scoring='accuracy'):
    """
    Compute drop-column importance via cross-validation.
    """
    # Baseline: all features
    model_full = model_class(**model_params)
    baseline_scores = cross_val_score(model_full, X, y, cv=cv, scoring=scoring)
    baseline = baseline_scores.mean()

    importances = {}
    for i, fname in enumerate(feature_names):
        # Drop one feature
        X_dropped = np.delete(X, i, axis=1) if isinstance(X, np.ndarray) \
                    else X.drop(columns=[fname])

        model_dropped = model_class(**model_params)
        dropped_scores = cross_val_score(model_dropped, X_dropped, y,
                                         cv=cv, scoring=scoring)
        importances[fname] = baseline - dropped_scores.mean()

    return pd.Series(importances).sort_values(ascending=False)

# Usage
from sklearn.ensemble import RandomForestClassifier
imp = drop_column_importance(
    RandomForestClassifier,
    {'n_estimators': 100, 'random_state': 42},
    X_train, y_train, feature_names
)
print(imp.head(10))
```

---

## Partial Dependence Plots

### Theory

```
Partial Dependence Plot (PDP):

Shows the MARGINAL effect of a feature on the predicted outcome,
averaging out the effects of all other features.

PD(x_s) = (1/N) * SUM over all samples i:
    f(x_s, x_C^(i))

Where:
  x_s = feature(s) of interest (set to specific values)
  x_C = all other features (kept at their observed values)
  N   = number of samples

Interpretation:
  - Shows the average prediction as the feature changes
  - Assumes features are independent (can be misleading with correlation)
  - Flat line = feature has no effect on prediction
  - Steep slope = strong effect
```

### Implementation

```python
from sklearn.inspection import PartialDependenceDisplay

# Single feature PDP
fig, ax = plt.subplots(figsize=(8, 5))
PartialDependenceDisplay.from_estimator(
    rf, X_train, features=['age'],
    feature_names=feature_names, ax=ax,
    kind='average'  # 'average' for PDP, 'individual' for ICE, 'both'
)
plt.title('Partial Dependence of Age')
plt.tight_layout()
plt.show()

# Multiple features
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
PartialDependenceDisplay.from_estimator(
    rf, X_train,
    features=['age', 'income', 'credit_score',
              ('age', 'income')],  # 2D interaction PDP
    feature_names=feature_names,
    ax=axes.ravel()[:4],
    kind='average'
)
plt.suptitle('Partial Dependence Plots')
plt.tight_layout()
plt.show()

# 2D PDP for feature interaction
fig, ax = plt.subplots(figsize=(8, 6))
PartialDependenceDisplay.from_estimator(
    rf, X_train,
    features=[('age', 'income')],
    feature_names=feature_names,
    ax=ax,
    kind='average'
)
plt.title('2D Partial Dependence: Age vs Income')
plt.show()
```

---

## Individual Conditional Expectation

### ICE Plots

```
ICE (Individual Conditional Expectation):

Unlike PDP which shows the AVERAGE effect,
ICE shows the effect for EACH INDIVIDUAL sample.

ICE_i(x_s) = f(x_s, x_C^(i))

PDP = average of all ICE curves

Why ICE > PDP:
  - Reveals heterogeneous effects (different subgroups react differently)
  - PDP can hide interaction effects by averaging
  - ICE shows if the effect is consistent or varies across samples
```

```python
# ICE plot
fig, ax = plt.subplots(figsize=(10, 6))
PartialDependenceDisplay.from_estimator(
    rf, X_train, features=['age'],
    feature_names=feature_names, ax=ax,
    kind='both',           # Shows both ICE lines and PDP
    ice_lines_kw={'color': 'steelblue', 'alpha': 0.1, 'linewidth': 0.5},
    pd_line_kw={'color': 'red', 'linewidth': 3}
)
plt.title('ICE Plot with PDP Overlay for Age')
plt.tight_layout()
plt.show()

# Centered ICE (c-ICE) - easier to see interactions
# Centers all curves at the first observed value
fig, ax = plt.subplots(figsize=(10, 6))
PartialDependenceDisplay.from_estimator(
    rf, X_train, features=['age'],
    feature_names=feature_names, ax=ax,
    kind='both',
    centered=True   # Centers ICE curves at x_min
)
plt.title('Centered ICE Plot for Age')
plt.show()
```

---

## Comparing Methods

### When to Trust Which Method

```
Method Comparison Table:

Method          | Speed    | Bias Issues      | Model Agnostic | Best For
----------------|----------|------------------|----------------|------------------
MDI             | Fast     | High-cardinality | No (trees)     | Quick exploration
Permutation     | Medium   | Correlated feats | Yes            | Standard analysis
Drop Column     | Slow     | Most reliable    | Yes            | Final validation
SHAP            | Varies   | Correlated feats | Yes            | Per-sample explain
PDP             | Medium   | Assumes indep.   | Yes            | Effect direction
ICE             | Medium   | None major       | Yes            | Heterogeneous fx

Decision Guide:
1. Quick look at feature ranking? --> MDI (but don't trust blindly)
2. Reliable importance ranking?   --> Permutation importance
3. Need per-prediction explanations? --> SHAP values
4. Need to understand HOW a feature affects predictions? --> PDP/ICE
5. Feature selection for modeling? --> Permutation + Drop Column
6. Need highest confidence?       --> Drop Column (if budget allows)
```

### Side-by-Side Comparison

```python
def compare_importance_methods(model, X_train, X_val, y_val, feature_names):
    """Compare MDI, Permutation, and SHAP importance side by side."""
    results = pd.DataFrame({'feature': feature_names})

    # 1. MDI
    results['mdi'] = model.feature_importances_

    # 2. Permutation Importance
    perm = permutation_importance(model, X_val, y_val,
                                  n_repeats=10, random_state=42)
    results['permutation'] = perm.importances_mean

    # 3. SHAP
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_val)
    if isinstance(sv, list):
        sv = sv[1]  # Binary classification, class 1
    results['shap'] = np.abs(sv).mean(axis=0)

    # Normalize all to [0, 1] for comparison
    for col in ['mdi', 'permutation', 'shap']:
        max_val = results[col].max()
        if max_val > 0:
            results[col + '_norm'] = results[col] / max_val

    # Rank correlation between methods
    from scipy.stats import spearmanr
    print("Spearman Rank Correlations:")
    for m1, m2 in [('mdi', 'permutation'), ('mdi', 'shap'),
                    ('permutation', 'shap')]:
        corr, pval = spearmanr(results[m1], results[m2])
        print(f"  {m1} vs {m2}: rho={corr:.3f} (p={pval:.4f})")

    return results.sort_values('permutation', ascending=False)
```

---

## Feature Selection Using Importance

### Importance-Based Feature Selection Pipeline

```python
from sklearn.model_selection import cross_val_score

def importance_based_selection(model_class, model_params, X, y,
                               feature_names, threshold='median',
                               method='permutation', cv=5):
    """
    Select features based on importance, validated by CV performance.
    """
    # Step 1: Fit model and compute importance
    model = model_class(**model_params)
    model.fit(X, y)

    if method == 'permutation':
        perm = permutation_importance(model, X, y, n_repeats=10,
                                      random_state=42)
        importances = perm.importances_mean
    elif method == 'mdi':
        importances = model.feature_importances_
    else:
        raise ValueError(f"Unknown method: {method}")

    # Step 2: Determine threshold
    if threshold == 'median':
        thresh_val = np.median(importances)
    elif threshold == 'mean':
        thresh_val = np.mean(importances)
    elif isinstance(threshold, float):
        thresh_val = threshold
    else:
        thresh_val = 0.0

    # Step 3: Select features above threshold
    selected_mask = importances > thresh_val
    selected_features = [f for f, s in zip(feature_names, selected_mask) if s]

    # Step 4: Validate with cross-validation
    X_selected = X[:, selected_mask] if isinstance(X, np.ndarray) \
                 else X[selected_features]
    model_selected = model_class(**model_params)
    scores_selected = cross_val_score(model_selected, X_selected, y, cv=cv)

    model_full = model_class(**model_params)
    scores_full = cross_val_score(model_full, X, y, cv=cv)

    print(f"Full model ({len(feature_names)} features): "
          f"{scores_full.mean():.4f} +/- {scores_full.std():.4f}")
    print(f"Selected ({len(selected_features)} features):  "
          f"{scores_selected.mean():.4f} +/- {scores_selected.std():.4f}")

    return selected_features, importances
```

### Recursive Feature Elimination

```python
from sklearn.feature_selection import RFECV

# Recursive Feature Elimination with Cross-Validation
rfecv = RFECV(
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    step=1,              # Remove 1 feature per iteration
    cv=5,
    scoring='accuracy',
    min_features_to_select=3,
    n_jobs=-1
)
rfecv.fit(X_train, y_train)

# Results
print(f"Optimal number of features: {rfecv.n_features_}")
print(f"Selected features: {[f for f, s in zip(feature_names, rfecv.support_) if s]}")

# Plot CV score vs number of features
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(rfecv.cv_results_['mean_test_score']) + 1),
         rfecv.cv_results_['mean_test_score'])
plt.fill_between(range(1, len(rfecv.cv_results_['mean_test_score']) + 1),
                 rfecv.cv_results_['mean_test_score'] - rfecv.cv_results_['std_test_score'],
                 rfecv.cv_results_['mean_test_score'] + rfecv.cv_results_['std_test_score'],
                 alpha=0.2)
plt.xlabel('Number of Features')
plt.ylabel('Cross-Validation Accuracy')
plt.title('RFECV - Optimal Feature Count')
plt.tight_layout()
plt.show()
```

---

## Cross-References

- **SHAP Explainability** --> `shap_explainability.md` for per-sample feature attribution
- **Model Debugging** --> `model_debugging.md` for diagnosing feature-related issues
- **Visualization Tools** --> `visualization_tools.md` for advanced plotting techniques
