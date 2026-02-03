# Model Debugging Reference

> Systematic guide to diagnosing and fixing ML model issues.

## Table of Contents
1. [Error Analysis Pipeline](#error-analysis-pipeline)
2. [High-Confidence Errors](#high-confidence-errors)
3. [Confusion Matrix Deep Dive](#confusion-matrix-deep-dive)
4. [Learning Curve Analysis](#learning-curve-analysis)
5. [Data Leakage Detection](#data-leakage-detection)
6. [Feature Drift Detection](#feature-drift-detection)
7. [Model Confidence Calibration](#model-confidence-calibration)
8. [Slice-Based Evaluation](#slice-based-evaluation)
9. [Debugging Neural Network Training](#debugging-neural-network-training)

---

## Error Analysis Pipeline

### Systematic Debugging Framework

```
Model Debugging Flowchart:

Model underperforming?
├── Step 1: Error Analysis
│   ├── Which samples are misclassified?
│   ├── Are errors systematic or random?
│   └── Are there high-confidence errors?
│
├── Step 2: Bias vs Variance Diagnosis
│   ├── Learning curves (train vs val)
│   ├── High bias --> underfitting
│   └── High variance --> overfitting
│
├── Step 3: Data Quality Check
│   ├── Label noise / mislabeled samples?
│   ├── Data leakage?
│   └── Feature drift / distribution shift?
│
├── Step 4: Feature Analysis
│   ├── Feature importance consistency
│   ├── Missing value patterns
│   └── Correlation issues
│
└── Step 5: Model-Specific Debugging
    ├── Trees: depth, leaf size, n_estimators
    ├── Neural nets: gradient flow, dead neurons
    └── Linear models: multicollinearity, scale
```

### Automated Error Analysis

```python
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

def error_analysis(model, X_test, y_test, feature_names, class_names=None):
    """
    Comprehensive error analysis for classification models.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

    # Basic error report
    print("=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Identify misclassified samples
    errors_mask = y_pred != y_test
    error_indices = np.where(errors_mask)[0]
    n_errors = errors_mask.sum()
    print(f"\nTotal errors: {n_errors} / {len(y_test)} "
          f"({100 * n_errors / len(y_test):.1f}%)")

    # Analyze error patterns
    if isinstance(X_test, pd.DataFrame):
        error_df = X_test.iloc[error_indices].copy()
    else:
        error_df = pd.DataFrame(X_test[error_indices], columns=feature_names)

    error_df['true_label'] = y_test[error_indices] if isinstance(y_test, np.ndarray) \
                             else y_test.iloc[error_indices].values
    error_df['predicted'] = y_pred[error_indices]

    if y_proba is not None:
        error_df['confidence'] = y_proba[error_indices].max(axis=1)

    # Feature statistics: errors vs correct
    print("\n" + "=" * 60)
    print("FEATURE COMPARISON: Errors vs Correct Predictions")
    print("=" * 60)
    correct_mask = ~errors_mask
    for feat in feature_names[:10]:  # Top 10 features
        col_idx = list(feature_names).index(feat)
        if isinstance(X_test, pd.DataFrame):
            err_vals = X_test.iloc[error_indices][feat]
            cor_vals = X_test.iloc[np.where(correct_mask)[0]][feat]
        else:
            err_vals = X_test[error_indices, col_idx]
            cor_vals = X_test[np.where(correct_mask)[0], col_idx]
        print(f"  {feat}: errors mean={np.mean(err_vals):.3f}, "
              f"correct mean={np.mean(cor_vals):.3f}")

    return error_df
```

---

## High-Confidence Errors

### Finding and Analyzing Confident Mistakes

```python
def high_confidence_errors(model, X_test, y_test, threshold=0.9,
                           feature_names=None):
    """
    Find predictions where the model is confident but WRONG.
    These are the most informative errors for debugging.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    confidences = y_proba.max(axis=1)

    # High confidence AND wrong
    errors = y_pred != y_test
    high_conf_errors = errors & (confidences >= threshold)
    hce_indices = np.where(high_conf_errors)[0]

    print(f"High-confidence errors (conf >= {threshold}): "
          f"{len(hce_indices)} / {errors.sum()} total errors")

    if len(hce_indices) == 0:
        print("No high-confidence errors found.")
        return None

    # Analyze these critical errors
    results = []
    for idx in hce_indices:
        results.append({
            'index': idx,
            'true_label': y_test[idx] if isinstance(y_test, np.ndarray)
                          else y_test.iloc[idx],
            'predicted': y_pred[idx],
            'confidence': confidences[idx],
            'proba_distribution': y_proba[idx].tolist()
        })

    hce_df = pd.DataFrame(results).sort_values('confidence', ascending=False)

    # Common patterns in high-confidence errors
    print("\nMost common misclassification pairs:")
    pairs = hce_df.groupby(['true_label', 'predicted']).size()
    print(pairs.sort_values(ascending=False).head(10))

    return hce_df

# Usage
hce = high_confidence_errors(model, X_test, y_test, threshold=0.95)

# These samples often indicate:
# 1. Mislabeled training data
# 2. Distribution shift between train and test
# 3. Missing features that would disambiguate
# 4. Genuine edge cases needing special handling
```

---

## Confusion Matrix Deep Dive

### Beyond Basic Confusion Matrix

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def confusion_matrix_analysis(y_true, y_pred, class_names):
    """
    Deep dive into confusion matrix patterns.
    """
    cm = confusion_matrix(y_true, y_pred)
    n_classes = len(class_names)

    # Normalized confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # Raw counts
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=axes[0])
    axes[0].set_title('Raw Counts')

    # Normalized by true label (recall per class)
    cm_recall = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(cm_recall, display_labels=class_names).plot(
        ax=axes[1], values_format='.2f')
    axes[1].set_title('Normalized by True (Recall)')

    # Normalized by predicted label (precision per class)
    cm_precision = cm.astype(float) / cm.sum(axis=0, keepdims=True)
    ConfusionMatrixDisplay(cm_precision, display_labels=class_names).plot(
        ax=axes[2], values_format='.2f')
    axes[2].set_title('Normalized by Predicted (Precision)')

    plt.tight_layout()
    plt.show()

    # Find most confused pairs
    print("\nMost Confused Class Pairs:")
    confusion_pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append({
                    'true': class_names[i],
                    'predicted': class_names[j],
                    'count': cm[i, j],
                    'rate': cm_recall[i, j]
                })

    pairs_df = pd.DataFrame(confusion_pairs).sort_values('count', ascending=False)
    print(pairs_df.head(10).to_string(index=False))

    return cm, pairs_df
```

---

## Learning Curve Analysis

### Bias vs Variance Diagnosis

```
Learning Curve Interpretation:

High Bias (Underfitting):
  Training score:   low and flat
  Validation score: low and converges to training
  Gap: small
  Fix: more complex model, more features, less regularization

  Score
  |    _____________________ Training
  |   /
  |  / _____________________ Validation
  | //
  |/
  └─────────────────────── Samples

High Variance (Overfitting):
  Training score:   high
  Validation score: low, slowly improving
  Gap: large
  Fix: more data, simpler model, more regularization, dropout

  Score
  | ________________________ Training
  |
  |          ____________--- Validation (slowly rising)
  |        /     BIG GAP
  |      /
  └─────────────────────── Samples
```

```python
from sklearn.model_selection import learning_curve

def plot_learning_curves(model, X, y, cv=5, scoring='accuracy',
                         train_sizes=np.linspace(0.1, 1.0, 10)):
    """
    Plot learning curves to diagnose bias vs variance.
    """
    train_sizes_abs, train_scores, val_scores = learning_curve(
        model, X, y,
        train_sizes=train_sizes,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        shuffle=True,
        random_state=42
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes_abs, train_mean, 'o-', color='blue',
             label='Training score')
    plt.fill_between(train_sizes_abs,
                     train_mean - train_std, train_mean + train_std,
                     alpha=0.15, color='blue')

    plt.plot(train_sizes_abs, val_mean, 'o-', color='red',
             label='Validation score')
    plt.fill_between(train_sizes_abs,
                     val_mean - val_std, val_mean + val_std,
                     alpha=0.15, color='red')

    # Annotate the gap
    gap = train_mean[-1] - val_mean[-1]
    plt.annotate(f'Gap: {gap:.3f}',
                 xy=(train_sizes_abs[-1], (train_mean[-1] + val_mean[-1]) / 2),
                 fontsize=12, color='green')

    plt.xlabel('Training Set Size')
    plt.ylabel(scoring.replace('_', ' ').title())
    plt.title('Learning Curves')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Diagnosis
    print(f"Final training score:   {train_mean[-1]:.4f}")
    print(f"Final validation score: {val_mean[-1]:.4f}")
    print(f"Gap:                    {gap:.4f}")
    if gap > 0.1:
        print("Diagnosis: HIGH VARIANCE (overfitting)")
        print("  --> Try: more data, regularization, simpler model")
    elif val_mean[-1] < 0.7:
        print("Diagnosis: HIGH BIAS (underfitting)")
        print("  --> Try: more features, complex model, less regularization")
    else:
        print("Diagnosis: Good fit")
```

---

## Data Leakage Detection

### Common Leakage Patterns

```
Data Leakage Types:

1. Target Leakage
   Feature directly derived from target variable
   Example: "was_fraud_reported" used to predict fraud
   Symptom: Near-perfect training AND validation scores

2. Train-Test Contamination
   Information from test set leaks into training
   Example: Fitting scaler on full dataset before split
   Symptom: Validation much better than production

3. Temporal Leakage
   Using future information to predict the past
   Example: Using next-month revenue to predict this-month churn
   Symptom: Unrealistic performance that degrades in production

4. Group Leakage
   Related samples in both train and test
   Example: Multiple rows from same patient in both sets
   Symptom: Good CV, poor generalization to new groups
```

```python
def detect_data_leakage(model, X_train, X_test, y_train, y_test,
                        feature_names):
    """
    Automated checks for common data leakage patterns.
    """
    results = {}

    # Check 1: Suspiciously high performance
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)

    results['train_score'] = train_score
    results['test_score'] = test_score

    if train_score > 0.99 and test_score > 0.95:
        print("[WARNING] Both train and test scores suspiciously high!")
        print("  Possible target leakage.")

    # Check 2: Feature-target correlation (look for leaky features)
    print("\nFeature-Target Correlations (potential leakage):")
    if isinstance(X_train, pd.DataFrame):
        combined = X_train.copy()
        combined['target'] = y_train
        correlations = combined.corr()['target'].drop('target').abs()
        correlations = correlations.sort_values(ascending=False)

        for feat, corr in correlations.head(10).items():
            flag = " <-- SUSPICIOUS" if corr > 0.9 else ""
            print(f"  {feat}: {corr:.4f}{flag}")

    # Check 3: Single-feature model performance
    print("\nSingle-Feature Model Scores:")
    from sklearn.tree import DecisionTreeClassifier
    for i, feat in enumerate(feature_names):
        if isinstance(X_train, pd.DataFrame):
            X_single = X_train[[feat]].values
            X_single_test = X_test[[feat]].values
        else:
            X_single = X_train[:, i:i+1]
            X_single_test = X_test[:, i:i+1]

        dt = DecisionTreeClassifier(max_depth=3, random_state=42)
        dt.fit(X_single, y_train)
        single_score = dt.score(X_single_test, y_test)

        if single_score > 0.9:
            print(f"  [LEAKAGE?] {feat}: {single_score:.4f}")

    # Check 4: Duplicate rows between train and test
    if isinstance(X_train, pd.DataFrame):
        train_str = X_train.astype(str).apply(lambda x: '|'.join(x), axis=1)
        test_str = X_test.astype(str).apply(lambda x: '|'.join(x), axis=1)
        overlap = set(train_str.values) & set(test_str.values)
        if overlap:
            print(f"\n[WARNING] {len(overlap)} duplicate rows found in "
                  f"train and test sets!")

    return results
```

---

## Feature Drift Detection

### Detecting Distribution Shift

```python
from scipy import stats

def detect_feature_drift(X_reference, X_current, feature_names,
                         alpha=0.05):
    """
    Detect feature distribution changes between reference and current data.
    Uses Kolmogorov-Smirnov test for continuous features.
    """
    drift_report = []

    for i, feat in enumerate(feature_names):
        if isinstance(X_reference, pd.DataFrame):
            ref_vals = X_reference[feat].dropna().values
            cur_vals = X_current[feat].dropna().values
        else:
            ref_vals = X_reference[:, i]
            cur_vals = X_current[:, i]

        # KS test for distribution difference
        ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)

        # Population Stability Index (PSI)
        psi = compute_psi(ref_vals, cur_vals, buckets=10)

        drift_report.append({
            'feature': feat,
            'ks_statistic': ks_stat,
            'p_value': p_value,
            'psi': psi,
            'ref_mean': np.mean(ref_vals),
            'cur_mean': np.mean(cur_vals),
            'drift_detected': p_value < alpha
        })

    report_df = pd.DataFrame(drift_report).sort_values('psi', ascending=False)

    # Print summary
    n_drifted = report_df['drift_detected'].sum()
    print(f"Features with detected drift: {n_drifted} / {len(feature_names)}")
    print(f"\nTop drifted features (PSI > 0.1 = moderate, > 0.25 = severe):")
    print(report_df[report_df['psi'] > 0.1][['feature', 'psi', 'ks_statistic',
                                               'ref_mean', 'cur_mean']]
          .to_string(index=False))

    return report_df


def compute_psi(reference, current, buckets=10):
    """
    Population Stability Index (PSI).
    PSI < 0.1:  no significant shift
    PSI 0.1-0.25: moderate shift (investigate)
    PSI > 0.25: significant shift (retrain)
    """
    breakpoints = np.percentile(reference, np.linspace(0, 100, buckets + 1))
    breakpoints = np.unique(breakpoints)

    ref_counts = np.histogram(reference, bins=breakpoints)[0]
    cur_counts = np.histogram(current, bins=breakpoints)[0]

    # Avoid division by zero
    ref_pct = (ref_counts + 1) / (len(reference) + buckets)
    cur_pct = (cur_counts + 1) / (len(current) + buckets)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return psi
```

---

## Model Confidence Calibration

### Checking and Fixing Calibration

```
Calibration: Does predicted probability match actual probability?

If model says P(positive) = 0.8 for 100 samples,
roughly 80 of them should actually be positive.

Overconfident: predicts 0.9, actual rate is 0.6 (common in deep learning)
Underconfident: predicts 0.6, actual rate is 0.9 (rare)
```

```python
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

def calibration_analysis(model, X_test, y_test, n_bins=10):
    """Analyze and visualize model calibration."""
    y_proba = model.predict_proba(X_test)[:, 1]

    # Compute calibration curve
    fraction_positive, mean_predicted = calibration_curve(
        y_test, y_proba, n_bins=n_bins, strategy='uniform'
    )

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Reliability diagram
    axes[0].plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    axes[0].plot(mean_predicted, fraction_positive, 's-',
                 label='Model', color='blue')
    axes[0].set_xlabel('Mean Predicted Probability')
    axes[0].set_ylabel('Fraction of Positives')
    axes[0].set_title('Calibration Curve (Reliability Diagram)')
    axes[0].legend()

    # Prediction histogram
    axes[1].hist(y_proba, bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Predicted Probability')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Prediction Distribution')

    plt.tight_layout()
    plt.show()

    # Brier score (lower = better, 0 = perfect)
    from sklearn.metrics import brier_score_loss
    brier = brier_score_loss(y_test, y_proba)
    print(f"Brier Score: {brier:.4f}")

    # Expected Calibration Error (ECE)
    bin_counts = np.histogram(y_proba, bins=n_bins, range=(0, 1))[0]
    ece = np.sum(np.abs(fraction_positive - mean_predicted) *
                 (bin_counts[:len(fraction_positive)] / len(y_proba)))
    print(f"Expected Calibration Error: {ece:.4f}")

    return brier, ece

# Fix calibration with Platt scaling or isotonic regression
calibrated_model = CalibratedClassifierCV(
    model, method='isotonic', cv=5  # or method='sigmoid' (Platt)
)
calibrated_model.fit(X_train, y_train)
```

---

## Slice-Based Evaluation

### Evaluating Performance on Subgroups

```python
def slice_evaluation(model, X_test, y_test, feature_names,
                     slice_features, metric='accuracy'):
    """
    Evaluate model performance on data slices (subgroups).
    Critical for fairness and finding hidden failure modes.
    """
    from sklearn.metrics import accuracy_score, f1_score

    metric_fn = accuracy_score if metric == 'accuracy' else \
                lambda y, p: f1_score(y, p, average='macro')

    y_pred = model.predict(X_test)
    overall = metric_fn(y_test, y_pred)
    print(f"Overall {metric}: {overall:.4f}\n")

    for feat in slice_features:
        print(f"--- Slicing by: {feat} ---")
        if isinstance(X_test, pd.DataFrame):
            values = X_test[feat]
        else:
            col_idx = list(feature_names).index(feat)
            values = X_test[:, col_idx]

        # For continuous features, bin into quantiles
        if len(np.unique(values)) > 10:
            bins = pd.qcut(values, q=4, duplicates='drop')
            unique_vals = bins.unique()
            group_col = bins
        else:
            unique_vals = np.unique(values)
            group_col = values

        for val in sorted(unique_vals, key=str):
            mask = group_col == val
            if mask.sum() < 10:
                continue
            y_true_slice = y_test[mask] if isinstance(y_test, np.ndarray) \
                           else y_test.iloc[mask]
            y_pred_slice = y_pred[mask]
            score = metric_fn(y_true_slice, y_pred_slice)
            delta = score - overall
            flag = " *** UNDERPERFORMING ***" if delta < -0.05 else ""
            print(f"  {val}: {metric}={score:.4f} "
                  f"(delta={delta:+.4f}, n={mask.sum()}){flag}")
        print()
```

---

## Debugging Neural Network Training

### Gradient Flow Analysis

```python
import torch

def check_gradient_flow(named_parameters):
    """
    Check for vanishing or exploding gradients.
    Call after loss.backward(), before optimizer.step().
    """
    grad_stats = []
    for name, param in named_parameters:
        if param.grad is not None:
            grad = param.grad.data
            grad_stats.append({
                'layer': name,
                'mean': grad.abs().mean().item(),
                'max': grad.abs().max().item(),
                'std': grad.std().item(),
                'zero_pct': (grad == 0).float().mean().item() * 100
            })

    df = pd.DataFrame(grad_stats)
    print("Gradient Flow Report:")
    print(df.to_string(index=False))

    # Warnings
    for _, row in df.iterrows():
        if row['mean'] < 1e-7:
            print(f"  [VANISHING] {row['layer']}: mean grad = {row['mean']:.2e}")
        if row['max'] > 1000:
            print(f"  [EXPLODING] {row['layer']}: max grad = {row['max']:.2e}")
        if row['zero_pct'] > 50:
            print(f"  [DEAD NEURONS] {row['layer']}: {row['zero_pct']:.0f}% zero gradients")

    return df


# Usage in training loop
for epoch in range(num_epochs):
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()

        # Check gradients periodically
        if epoch % 10 == 0:
            check_gradient_flow(model.named_parameters())

        optimizer.step()
```

### Dead Neuron Detection

```python
def detect_dead_neurons(model, dataloader, device='cpu'):
    """
    Detect neurons that never activate (always output 0 or negative).
    Common with ReLU activation.
    """
    activation_counts = {}

    def hook_fn(name):
        def hook(module, input, output):
            active = (output > 0).float().mean(dim=0)  # Per-neuron activation rate
            if name not in activation_counts:
                activation_counts[name] = []
            activation_counts[name].append(active.detach().cpu())
        return hook

    # Register hooks on ReLU layers
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.ReLU, torch.nn.LeakyReLU)):
            hooks.append(module.register_forward_hook(hook_fn(name)))

    # Run data through model
    model.eval()
    with torch.no_grad():
        for batch_x, _ in dataloader:
            model(batch_x.to(device))

    # Remove hooks
    for h in hooks:
        h.remove()

    # Analyze
    print("Dead Neuron Report:")
    for name, activations in activation_counts.items():
        avg_activation = torch.stack(activations).mean(dim=0)
        n_dead = (avg_activation < 0.01).sum().item()
        n_total = avg_activation.numel()
        pct_dead = 100 * n_dead / n_total
        if pct_dead > 0:
            print(f"  {name}: {n_dead}/{n_total} dead "
                  f"({pct_dead:.1f}%)")
            if pct_dead > 20:
                print(f"    --> Consider: lower learning rate, "
                      f"LeakyReLU, or better initialization")
```

### Training Diagnostics Dashboard

```python
class TrainingMonitor:
    """Track and visualize training metrics for debugging."""

    def __init__(self):
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'learning_rate': [], 'grad_norm': []
        }

    def log(self, **kwargs):
        for key, value in kwargs.items():
            if key in self.history:
                self.history[key].append(value)

    def plot(self):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Loss curves
        axes[0, 0].plot(self.history['train_loss'], label='Train')
        axes[0, 0].plot(self.history['val_loss'], label='Validation')
        axes[0, 0].set_title('Loss')
        axes[0, 0].legend()
        axes[0, 0].set_yscale('log')

        # Accuracy curves
        axes[0, 1].plot(self.history['train_acc'], label='Train')
        axes[0, 1].plot(self.history['val_acc'], label='Validation')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].legend()

        # Learning rate
        axes[1, 0].plot(self.history['learning_rate'])
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_yscale('log')

        # Gradient norms
        axes[1, 1].plot(self.history['grad_norm'])
        axes[1, 1].set_title('Gradient Norm')
        axes[1, 1].axhline(y=1.0, color='r', linestyle='--', alpha=0.5)

        for ax in axes.flat:
            ax.set_xlabel('Epoch')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        # Diagnose issues
        if len(self.history['val_loss']) > 10:
            recent_val = self.history['val_loss'][-10:]
            if recent_val[-1] > recent_val[0]:
                print("[WARNING] Validation loss is INCREASING -- overfitting")
            if all(abs(recent_val[i] - recent_val[i-1]) < 1e-5
                   for i in range(1, len(recent_val))):
                print("[WARNING] Validation loss is FLAT -- learning rate too low?")
```

---

## Cross-References

- **SHAP Explainability** --> `shap_explainability.md` for feature attribution analysis
- **Feature Importance** --> `feature_importance.md` for importance-based debugging
- **Visualization Tools** --> `visualization_tools.md` for Grad-CAM and attention maps
