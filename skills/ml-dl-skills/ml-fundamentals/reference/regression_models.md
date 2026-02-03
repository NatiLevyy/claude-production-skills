# Regression Models

מודלים לחיזוי ערכים רציפים (Regression) ומודלים לסיווג (Logistic Regression).

---

## Table of Contents

1. [Line Fitting - NumPy Polyfit](#1-line-fitting---numpy-polyfit)
2. [Linear Regression - Scikit-Learn](#2-linear-regression---scikit-learn)
3. [OLS - Statsmodels](#3-ols---statsmodels)
4. [Polynomial Regression](#4-polynomial-regression)
5. [Multiple Linear Regression](#5-multiple-linear-regression)
6. [Model Comparison](#6-model-comparison)
7. [Gradient Descent Regressor](#7-gradient-descent-regressor)
8. [Regularization](#8-regularization)
9. [Logistic Regression (Classification)](#9-logistic-regression-classification)
10. [Data Preprocessing Patterns](#data-preprocessing-patterns-for-regression-analysis)
11. [Quick Reference](#quick-reference)

---

## 1. Line Fitting - NumPy Polyfit

**הדרך הפשוטה ביותר להתאים קו/פולינום לנתונים:**

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate noisy linear data
a, b = 20, 10  # y = a + b*x
x = np.linspace(-100, 100, 1000)
y = a + b*x + np.random.uniform(-1000, 1000, size=x.shape)

# Fit polynomial (degree=1 for line)
coeffs = np.polyfit(x, y, deg=1)  # Returns [b, a]
print(f"Coefficients: a={coeffs[1]:.2f}, b={coeffs[0]:.2f}")

# Create polynomial function for prediction
poly_func = np.poly1d(coeffs)
y_pred = poly_func(x)

# Plot
plt.scatter(x, y, s=4, label='data')
plt.plot(x, y_pred, 'g-', linewidth=3, label=f'fit: b={coeffs[0]:.2f}')
plt.legend()
plt.show()
```

**פולינום מדרגה גבוהה יותר:**

```python
# Quadratic: y = a + b*x + c*x²
coeffs = np.polyfit(x, y, deg=2)  # Returns [c, b, a]
y_pred = np.polyval(coeffs, x)
```

---

## 2. Linear Regression - Scikit-Learn

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Reshape for sklearn (needs 2D input)
X = x.reshape(-1, 1)
y = y.reshape(-1, 1)

# Fit model
model = LinearRegression()
model.fit(X, y)

# Predict
y_pred = model.predict(X)

# Evaluate
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)

print(f"R² = {r2:.3f}")
print(f"MSE = {mse:.2f}")
print(f"y = {model.intercept_[0]:.2f} + {model.coef_[0,0]:.2f} * x")
```

---

## 3. OLS - Statsmodels

**יתרון:** מספק סטטיסטיקות מלאות (p-values, confidence intervals, R²)

```python
import statsmodels.api as sm

# IMPORTANT: OLS requires adding constant column manually!
X_with_const = sm.add_constant(x)  # Adds column of 1s

# Fit OLS
model = sm.OLS(y, X_with_const)
results = model.fit()

# Full statistical summary
print(results.summary())

# Access specific values
print(f"R² = {results.rsquared:.3f}")
print(f"Coefficients: {results.params}")
print(f"P-values: {results.pvalues}")
```

---

## 4. Polynomial Regression

**המודל:** $y = b_0 + b_1 x + b_2 x^2 + ... + b_n x^n$

### Method 1: Manual Feature Engineering

```python
import pandas as pd
import statsmodels.api as sm

# Create polynomial features manually
data = pd.DataFrame({'x': x, 'y': y})
data['x2'] = data['x'] ** 2
data['x3'] = data['x'] ** 3
data['intercept'] = 1

# Fit with statsmodels
model = sm.OLS(data['y'], data[['intercept', 'x', 'x2', 'x3']])
results = model.fit()
print(results.summary())
```

### Method 2: Statsmodels Formula API

```python
import statsmodels.formula.api as smf

def square(x): return x * x
def cube(x): return x * x * x

# Formula syntax - cleaner!
model = smf.ols(formula='price ~ carat + square(carat) + cube(carat)', data=data)
results = model.fit()
print(results.summary())
```

### Method 3: Sklearn PolynomialFeatures

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

# Create pipeline
model = make_pipeline(
    PolynomialFeatures(degree=3, include_bias=False),
    LinearRegression()
)
model.fit(X, y)
y_pred = model.predict(X)
```

---

## 5. Multiple Linear Regression

**עם משתנים קטגוריאליים:**

```python
import statsmodels.formula.api as smf

# C() wraps categorical variables
formula = '''price ~
    carat + square(carat) + cube(carat) +
    C(cut) + C(color) + C(clarity) +
    depth + table + x + y + z
'''

model = smf.ols(formula=formula, data=data)
results = model.fit()
print(results.summary())
```

**Sklearn עם One-Hot Encoding:**

```python
from sklearn.linear_model import LinearRegression

# One-hot encode categorical columns
data_encoded = pd.get_dummies(data, drop_first=True)

y = data_encoded['price']
X = data_encoded.drop(columns=['price'])

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)
```

---

## 6. Model Comparison

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Compare two models
errors_model1 = y_true - y_pred1
errors_model2 = y_true - y_pred2

# Mean Squared Error
mse1 = mean_squared_error(y_true, y_pred1)
mse2 = mean_squared_error(y_true, y_pred2)

# Mean Absolute Error
mae1 = mean_absolute_error(y_true, y_pred1)
mae2 = mean_absolute_error(y_true, y_pred2)

# R² Score
r2_1 = r2_score(y_true, y_pred1)
r2_2 = r2_score(y_true, y_pred2)

print(f"Model 1: MSE={mse1:.2f}, MAE={mae1:.2f}, R²={r2_1:.3f}")
print(f"Model 2: MSE={mse2:.2f}, MAE={mae2:.2f}, R²={r2_2:.3f}")

# Plot error distribution
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
errors_model1.hist(bins=30, alpha=0.5, label='Model 1')
errors_model2.hist(bins=30, alpha=0.5, label='Model 2')
plt.xlabel('Prediction Error')
plt.legend()
plt.show()
```

**Prediction vs True Plot:**

```python
plt.figure(figsize=(10, 10))
plt.scatter(y_true, y_pred, s=1, alpha=0.5, label='predictions')
plt.plot([y_true.min(), y_true.max()],
         [y_true.min(), y_true.max()],
         'r--', label='perfect prediction')
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.legend()
plt.show()
```

---

## 7. Gradient Descent Regressor

```python
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# SGD requires scaled features!
model = make_pipeline(
    StandardScaler(),
    SGDRegressor(
        loss="squared_error",
        learning_rate="invscaling",
        eta0=0.01,
        max_iter=1000,
        random_state=42
    )
)
model.fit(X, y)
```

---

## 8. Regularization

### Why Regularization?

- **Overfitting**: High-degree polynomials fit noise, not signal
- **Solution**: Add penalty term to loss function
- **Trade-off**: Bias vs Variance

### Ridge Regression (L2)

**Loss:** $MSE + \alpha \sum w_i^2$

- Shrinks coefficients toward zero
- Keeps all features (non-zero)
- Good for correlated features

```python
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

# ALWAYS scale features with Ridge!
model = make_pipeline(
    PolynomialFeatures(degree=8, include_bias=False),
    StandardScaler(),
    Ridge(alpha=1.5, random_state=42)
)
model.fit(X, y)

# Tuning tips:
# - Curves too wiggly? Increase alpha
# - Curves too flat? Decrease alpha
# - Use np.logspace(-4, 4, 50) for grid search
```

### Lasso Regression (L1)

**Loss:** $MSE + \alpha \sum |w_i|$

- Shrinks coefficients toward zero
- **Sets some coefficients exactly to zero** (feature selection!)
- Good when you suspect many irrelevant features

```python
from sklearn.linear_model import Lasso

model = make_pipeline(
    PolynomialFeatures(degree=8, include_bias=False),
    StandardScaler(),
    Lasso(alpha=0.01, max_iter=10000, random_state=42)
)
model.fit(X, y)

# Check which features were kept
lasso = model.named_steps['lasso']
n_features_kept = np.count_nonzero(lasso.coef_)
print(f"Features kept: {n_features_kept}")
```

### ElasticNet (L1 + L2)

**Loss:** $MSE + \alpha \cdot l1\_ratio \sum |w_i| + \alpha \cdot (1-l1\_ratio) \sum w_i^2$

- Combines Ridge and Lasso
- `l1_ratio=1.0` → Pure Lasso
- `l1_ratio=0.0` → Pure Ridge

```python
from sklearn.linear_model import ElasticNet

model = make_pipeline(
    PolynomialFeatures(degree=8, include_bias=False),
    StandardScaler(),
    ElasticNet(
        alpha=0.03,       # Overall regularization strength
        l1_ratio=0.6,     # Balance between L1 and L2
        max_iter=10000,
        random_state=42
    )
)
model.fit(X, y)
```

### Regularization Comparison

| Method | L1 | L2 | Feature Selection | When to Use |
|--------|----|----|-------------------|-------------|
| **Ridge** | ✗ | ✓ | No | Correlated features |
| **Lasso** | ✓ | ✗ | Yes | Many irrelevant features |
| **ElasticNet** | ✓ | ✓ | Yes | Groups of correlated features |

### Cross-Validation for Alpha

```python
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV

# Automatic alpha selection
ridge_cv = RidgeCV(alphas=np.logspace(-4, 4, 50))
ridge_cv.fit(X, y)
print(f"Best alpha: {ridge_cv.alpha_}")

lasso_cv = LassoCV(alphas=np.logspace(-4, 1, 50), cv=5)
lasso_cv.fit(X, y)
print(f"Best alpha: {lasso_cv.alpha_}")
```

### LASSO for Feature Selection: Two-Step Pattern

**בעיה נפוצה:** יש לך הרבה features מאוד correlated (collinear). OLS רגיל נכשל!

**פתרון: Two-Step Pattern**
1. **Step 1:** Run LASSO → בוחר subset של features (מאפס את השאר)
2. **Step 2:** Run OLS על ה-subset → מקבל p-values ו-confidence intervals

**למה?** LASSO לא יכול לחשב p-values! צריך OLS בשביל זה.

```python
import statsmodels.api as sm
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split

# Step 0: Log transform for skewed data with zeros
X_log = np.log(X + 1)  # +1 למנוע log(0)

# Step 1: LASSO for feature selection
X_train, X_test, y_train, y_test = train_test_split(
    sm.add_constant(X_log), y, test_size=0.3
)

lasso_model = LassoCV(cv=5)
lasso_model.fit(X_train, y_train)

# Check which features survived
nonzero_mask = lasso_model.coef_[1:] != 0  # Skip intercept
selected_features = X.columns[nonzero_mask]
print(f"{len(selected_features)} out of {len(X.columns)} features selected")

# Step 2: OLS on selected features for p-values
X_subset = X_log[selected_features]
X_train, X_test, y_train, y_test = train_test_split(
    sm.add_constant(X_subset), y, test_size=0.3
)

ols_model = sm.OLS(y_train, X_train)
ols_results = ols_model.fit()

# Now we have p-values!
print(ols_results.summary())
```

### Decision Tree: When to Use Regularization

```
Are features highly correlated (collinear)?
├── No → Use regular OLS/LinearRegression
└── Yes → Use Regularization
    │
    ├── Want to keep all features? → Ridge (L2)
    │
    └── Want feature selection? → LASSO (L1)
        │
        └── Need p-values? → Two-Step Pattern:
            1. LASSO → select features
            2. OLS on subset → get p-values
```

---

## 9. Logistic Regression (Classification)

**מתי להשתמש:** כשה-target הוא בינארי (0/1) או קטגוריאלי.

### Statsmodels - Full Statistics

```python
import statsmodels.formula.api as smf

formula = '''target ~
    feature1 + feature2 +
    C(categorical_var1) + C(categorical_var2)
'''

model = smf.logit(formula=formula, data=data)
results = model.fit()
print(results.summary())

# Access parameters
print(results.params)
```

### Sklearn - Simple & Fast

```python
from sklearn.linear_model import LogisticRegression

# Prepare data
y = data['target']
X = data.drop('target', axis=1)
X = pd.get_dummies(X)  # One-hot encode categoricals

# Fit
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Evaluate
accuracy = model.score(X, y)
print(f"Accuracy: {accuracy:.3f}")

# Predict
y_pred = model.predict(X)
y_proba = model.predict_proba(X)  # Probabilities
```

---

## Data Preprocessing Patterns for Regression Analysis

### Pivot Tables for Feature Matrices

כאשר יש לך דאטה ארוך (long format) וצריך להמיר למטריצת features:

```python
import pandas as pd

# Convert to wide format (feature matrix)
X = all_data.pivot(
    columns='NewsDomain',      # Each domain becomes a column
    index='FIPSCode',          # Each county becomes a row
    values='FractionOfDomainViews'  # Values to fill
).copy()

# ⚠️ CRITICAL: Handle NaN values!
X[X.isna()] = 0  # Or use X.fillna(0)

# Extract target variable with groupby
y = all_data[['FIPSCode', 'democrats_rate']].groupby('FIPSCode').first()
```

### Pearson Correlation Analysis

לפני regression - בדוק correlation לכל feature:

```python
from scipy.stats import pearsonr

def compute_correlations(df, feature_col, target_col, group_col):
    """Compute Pearson correlation for each group."""
    def p_value_stats(x):
        res = pearsonr(x[feature_col].values, x[target_col].values)
        return pd.Series({
            'Correlation': res[0],
            'p-value': res[1]
        })

    results = df.groupby(group_col)[[feature_col, target_col]].apply(p_value_stats)
    return results.sort_values('Correlation', ascending=False)
```

### Log Transform for Skewed Data

```python
import numpy as np

# ⚠️ CRITICAL: +1 to prevent log(0)!
X_log = np.log(X + 1)

# Why log transform?
# - Reduces impact of outliers
# - Makes multiplicative relationships additive
# - Normalizes right-skewed distributions
```

---

## Quick Reference

### Sklearn Models

| Model | Import | Key Parameters |
|-------|--------|----------------|
| `LinearRegression` | `sklearn.linear_model` | - |
| `Ridge` | `sklearn.linear_model` | `alpha` |
| `Lasso` | `sklearn.linear_model` | `alpha`, `max_iter` |
| `ElasticNet` | `sklearn.linear_model` | `alpha`, `l1_ratio` |
| `SGDRegressor` | `sklearn.linear_model` | `loss`, `learning_rate`, `eta0` |
| `LogisticRegression` | `sklearn.linear_model` | `C` (inverse of alpha), `max_iter` |

### Statsmodels

| Model | Import | Notes |
|-------|--------|-------|
| `OLS` | `statsmodels.api` | Add constant manually |
| `ols` | `statsmodels.formula.api` | Formula syntax |
| `logit` | `statsmodels.formula.api` | Logistic regression |

### Metrics

```python
from sklearn.metrics import (
    r2_score,              # R² (higher is better)
    mean_squared_error,    # MSE (lower is better)
    mean_absolute_error,   # MAE (lower is better)
    accuracy_score,        # Classification accuracy
)
```

---

## See Also

**Related Concepts**
- [Ensemble Methods](../../ml-advanced/reference/ensemble_methods.md) - Gradient boosting extends regression with ensembles of weak learners; Random Forest uses bagging for regression trees
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - Deep dive into MSE, MAE, and custom loss functions used in neural network regression

**Prerequisites**
- [Model Evaluation](./model_evaluation.md) - Metrics like R², MSE, MAE used to evaluate regression models

**Advanced Topics**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Implementing regression models in PyTorch with proper training loops
