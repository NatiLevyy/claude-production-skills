# Feature Engineering

Data Imputation, Categorical Encoding, Transformations, Outliers, ו-Pipelines.

---

## Table of Contents

1. [Why Feature Engineering Matters](#1-why-feature-engineering-matters)
2. [Data Imputation (Missing Values)](#2-data-imputation-missing-values)
3. [Categorical Encoding](#3-categorical-encoding)
4. [Transformations & Scaling](#4-transformations--scaling)
5. [Handling Outliers](#5-handling-outliers)
6. [Feature Creation & Manipulation](#6-feature-creation--manipulation)
7. [Feature Selection](#7-feature-selection)
8. [Preprocessing Pipelines](#8-preprocessing-pipelines)
9. [Complete Feature Engineering Workflow](#9-complete-feature-engineering-workflow)
10. [Quick Reference](#quick-reference)

---

## 1. Why Feature Engineering Matters

### Definition

Feature Engineering is the process of transforming raw data into meaningful inputs that improve a machine learning model's performance.

### Key Principles

```
Raw Data → Feature Engineering → ML Model → Predictions

"Good features often matter more than the algorithm"
```

### Why It Matters

| Benefit | Description |
|---------|-------------|
| **Better Learning** | Models learn patterns more easily |
| **Reduced Noise** | Clean data = better signal |
| **Less Bias** | Proper encoding prevents bias |
| **Better Generalization** | Features that capture true patterns |

---

## 2. Data Imputation (Missing Values)

### Options for Missing Data

| Approach | When to Use | Drawback |
|----------|-------------|----------|
| **Remove rows** | Few missing, random | Lose data |
| **Remove columns** | >50% missing in column | Lose information |
| **Impute values** | Preserve data | May introduce bias |

### Numerical Imputation

```python
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# Method 1: Pandas fillna
df['column'].fillna(df['column'].mean(), inplace=True)    # Mean
df['column'].fillna(df['column'].median(), inplace=True)  # Median
df['column'].fillna(df['column'].mode()[0], inplace=True) # Mode

# Method 2: Sklearn SimpleImputer
imputer = SimpleImputer(strategy='mean')  # 'mean', 'median', 'most_frequent', 'constant'
df[['col1', 'col2']] = imputer.fit_transform(df[['col1', 'col2']])
```

### When to Use Each Strategy

| Strategy | Best For |
|----------|----------|
| **Mean** | Normally distributed data |
| **Median** | Skewed data, outliers present |
| **Mode** | Categorical or discrete values |
| **Constant** | When you know a sensible default |

### Advanced: Track Imputation

```python
# Add indicator column to track where imputation occurred
df['column_was_missing'] = df['column'].isna().astype(int)
df['column'].fillna(df['column'].median(), inplace=True)

# Or use SimpleImputer with indicator
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='median', add_indicator=True)
result = imputer.fit_transform(df[['column']])
# Returns: [imputed_values, missing_indicator]
```

### Categorical Imputation

```python
# Most frequent value
df['category'].fillna(df['category'].mode()[0], inplace=True)

# Or explicit "Unknown" category
df['category'].fillna('Unknown', inplace=True)

# Sklearn
imputer = SimpleImputer(strategy='most_frequent')
df[['category']] = imputer.fit_transform(df[['category']])
```

---

## 3. Categorical Encoding

### Problem

Machine learning models require numeric input. Categorical (string) variables must be encoded.

### Encoding Types Overview

| Type | Method | Example |
|------|--------|---------|
| **Binary** | 0/1 | Gender: Male→1, Female→0 |
| **Ordinal** | Integer labels | Size: S→0, M→1, L→2 |
| **Nominal** | One-Hot Encoding | Color: Red→[1,0,0], Blue→[0,1,0] |

### Binary Encoding

```python
# Simple mapping
df['is_male'] = (df['gender'] == 'Male').astype(int)

# Or with map
df['gender_encoded'] = df['gender'].map({'Male': 1, 'Female': 0})
```

### Ordinal Encoding (Ordered Categories)

```python
from sklearn.preprocessing import OrdinalEncoder

# Define order explicitly
size_order = ['Small', 'Medium', 'Large', 'XLarge']
encoder = OrdinalEncoder(categories=[size_order])
df['size_encoded'] = encoder.fit_transform(df[['size']])

# Manual mapping
size_map = {'Small': 0, 'Medium': 1, 'Large': 2, 'XLarge': 3}
df['size_encoded'] = df['size'].map(size_map)
```

### One-Hot Encoding (Nominal Categories)

```python
# Method 1: Pandas get_dummies
encoded = pd.get_dummies(df['color'])
df = pd.concat([df, encoded], axis=1)

# With prefix for clarity
encoded = pd.get_dummies(df['color'], prefix='color')
# Creates: color_Red, color_Blue, color_Green

# Multiple columns at once
df_encoded = pd.get_dummies(df, columns=['color', 'size'])
```

### Dummy Variable Encoding (Avoid Multicollinearity)

```python
# Drop first category to avoid redundancy (dummy variable trap)
encoded = pd.get_dummies(df['color'], drop_first=True)

# If 3 colors: Red, Blue, Green
# Creates only: Blue, Green (Red is implicit when both are 0)
```

### Label Encoding (For Tree-based Models)

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['category_encoded'] = le.fit_transform(df['category'])

# Get mapping
print(dict(zip(le.classes_, range(len(le.classes_)))))
```

### When to Use Each

| Method | Best For | Avoid When |
|--------|----------|------------|
| **One-Hot** | Linear models, NN | High cardinality |
| **Dummy (drop_first)** | Linear regression | - |
| **Label Encoding** | Tree-based models | Linear models |
| **Ordinal** | Ordered categories | Unordered categories |

### High Cardinality Handling

```python
# For categories with many unique values (e.g., zip codes)

# Option 1: Keep only top N categories
top_categories = df['category'].value_counts().head(10).index
df['category_grouped'] = df['category'].apply(
    lambda x: x if x in top_categories else 'Other'
)

# Option 2: Target encoding (mean of target per category)
# Use with cross-validation to avoid leakage
category_means = df.groupby('category')['target'].mean()
df['category_encoded'] = df['category'].map(category_means)
```

---

## 4. Transformations & Scaling

### Why Transform?

- Many algorithms assume normally distributed features
- Reduce skewness
- Handle different scales

### Common Transformations

| Transform | Formula | Use Case |
|-----------|---------|----------|
| **Log** | log(x) or log(x+1) | Right-skewed, positive |
| **Square Root** | √x | Right-skewed, count data |
| **Inverse** | 1/x | Certain distributions |
| **Exponential** | eˣ | Left-skewed |
| **Box-Cox** | (xᵏ-1)/λ | Auto-find best λ |

### Log Transformation

```python
import numpy as np

# For positive values only
df['price_log'] = np.log(df['price'])

# For values that may be 0 (log1p = log(1+x))
df['price_log'] = np.log1p(df['price'])

# Reverse transformation
df['price_original'] = np.expm1(df['price_log'])  # exp(x) - 1
```

### Scaling Methods

| Method | Formula | Range | Use Case |
|--------|---------|-------|----------|
| **StandardScaler** | (x-μ)/σ | ~[-3, 3] | Gaussian distribution |
| **MinMaxScaler** | (x-min)/(max-min) | [0, 1] | Bounded features |
| **RobustScaler** | (x-median)/IQR | varies | Outliers present |
| **MaxAbsScaler** | x/max(\|x\|) | [-1, 1] | Sparse data |

### Implementation

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# Standard Scaling (Z-score)
scaler = StandardScaler()
df[['feature1', 'feature2']] = scaler.fit_transform(df[['feature1', 'feature2']])

# Min-Max Scaling
scaler = MinMaxScaler()
df[['feature1', 'feature2']] = scaler.fit_transform(df[['feature1', 'feature2']])

# Robust Scaling (resistant to outliers)
scaler = RobustScaler()
df[['feature1', 'feature2']] = scaler.fit_transform(df[['feature1', 'feature2']])
```

### When to Use Each Scaler

```
StandardScaler:
├── Linear models (Logistic Regression, SVM)
├── Neural Networks
└── PCA, clustering

MinMaxScaler:
├── Image data (pixels)
├── Features with known bounds
└── When you need [0,1] range

RobustScaler:
├── Data with outliers
└── When median is better than mean

No Scaling Needed:
├── Tree-based models (Decision Trees, Random Forest, XGBoost)
└── These models are scale-invariant!
```

---

## 5. Handling Outliers

### Identifying Outliers

```python
import numpy as np

# Method 1: Standard Deviation
def find_outliers_std(df, column, n_std=3):
    mean = df[column].mean()
    std = df[column].std()
    upper = mean + n_std * std
    lower = mean - n_std * std
    return df[(df[column] < lower) | (df[column] > upper)]

# Method 2: IQR (Interquartile Range)
def find_outliers_iqr(df, column, k=1.5):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - k * IQR
    upper = Q3 + k * IQR
    return df[(df[column] < lower) | (df[column] > upper)]

# Method 3: Z-score
from scipy import stats
z_scores = np.abs(stats.zscore(df['column']))
outliers = df[z_scores > 3]
```

### Handling Strategies

| Strategy | Code | When to Use |
|----------|------|-------------|
| **Remove** | Drop rows | Clear errors |
| **Cap/Clip** | Winsorize | Preserve data |
| **Transform** | Log, sqrt | Reduce impact |
| **Treat as missing** | Impute | Keep data size |

### Implementation

```python
# 1. Removal
factor = 3
mean = df['price'].mean()
std = df['price'].std()
upper_lim = mean + std * factor
lower_lim = mean - std * factor

df_clean = df[(df['price'] >= lower_lim) & (df['price'] <= upper_lim)]

# 2. Capping (Winsorization)
df['price_capped'] = df['price'].clip(lower=lower_lim, upper=upper_lim)

# 3. Using percentiles
lower_bound = df['price'].quantile(0.01)
upper_bound = df['price'].quantile(0.99)
df['price_capped'] = df['price'].clip(lower=lower_bound, upper=upper_bound)
```

---

## 6. Feature Creation & Manipulation

### Discretization (Binning)

```python
# Equal-width bins
df['age_group'] = pd.cut(df['age'], bins=5, labels=['Very Young', 'Young', 'Middle', 'Senior', 'Elder'])

# Custom bins
bins = [0, 18, 35, 50, 65, 100]
labels = ['Child', 'Young Adult', 'Adult', 'Middle Age', 'Senior']
df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)

# Equal-frequency bins (quantiles)
df['income_quartile'] = pd.qcut(df['income'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
```

### Feature Splitting

```python
# Split datetime
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['day_of_week'] = df['date'].dt.dayofweek
df['is_weekend'] = df['date'].dt.dayofweek >= 5

# Split text/strings
df['domain'] = df['email'].str.split('@').str[1]
df['first_name'] = df['full_name'].str.split(' ').str[0]
```

### Creating New Features

```python
# Arithmetic combinations
df['price_per_unit'] = df['total_price'] / df['quantity']
df['price_per_sqft'] = df['price'] / df['sqft']
df['bmi'] = df['weight'] / (df['height'] ** 2)

# Ratios
df['income_to_debt_ratio'] = df['income'] / df['debt']

# Binary indicators
df['is_expensive'] = (df['price'] > df['price'].median()).astype(int)
df['has_discount'] = (df['discount'] > 0).astype(int)

# Location-based features
df['location_count'] = df.groupby('location')['product'].transform('count')
df['location_ratio'] = df['location_count'] / len(df)
```

### Interaction Features

```python
# Polynomial features
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
poly_features = poly.fit_transform(df[['feature1', 'feature2']])
# Creates: feature1, feature2, feature1², feature2², feature1*feature2

# Interaction only
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
poly_features = poly.fit_transform(df[['feature1', 'feature2']])
# Creates: feature1, feature2, feature1*feature2
```

---

## 7. Feature Selection

### Why Select Features?

- Reduce overfitting
- Improve model performance
- Faster training
- Better interpretability

### Methods

| Method | Type | Description |
|--------|------|-------------|
| **Variance Threshold** | Filter | Remove low-variance features |
| **Correlation** | Filter | Remove highly correlated |
| **SelectKBest** | Filter | Top K by statistical test |
| **RFE** | Wrapper | Recursive elimination |
| **Feature Importance** | Embedded | From tree models |

### Implementation

```python
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    RFE
)

# 1. Remove low-variance features
selector = VarianceThreshold(threshold=0.01)
X_selected = selector.fit_transform(X)

# 2. Remove highly correlated features
corr_matrix = df.corr().abs()
upper_tri = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)
to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.95)]
df_reduced = df.drop(columns=to_drop)

# 3. SelectKBest (for classification)
selector = SelectKBest(score_func=f_classif, k=10)
X_selected = selector.fit_transform(X, y)
selected_features = X.columns[selector.get_support()]

# 4. Recursive Feature Elimination
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
rfe = RFE(model, n_features_to_select=10)
X_selected = rfe.fit_transform(X, y)
selected_features = X.columns[rfe.support_]

# 5. Feature importance from tree model
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier()
rf.fit(X, y)
importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)
```

---

## 8. Preprocessing Pipelines

### Why Pipelines?

- **Prevent data leakage**: Fit only on training data
- **Reproducibility**: Bundle all steps together
- **Clean code**: No repeated transformations
- **Easy deployment**: One object = full workflow

### Basic Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Create pipeline
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])

# Fit and predict
pipe.fit(X_train, y_train)
predictions = pipe.predict(X_test)
score = pipe.score(X_test, y_test)
```

### Column Transformer (Different Processing per Column Type)

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Define column types
numeric_features = ['age', 'income', 'score']
categorical_features = ['gender', 'city', 'category']

# Create preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features)
    ]
)

# Full pipeline
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])

# Use it
full_pipeline.fit(X_train, y_train)
predictions = full_pipeline.predict(X_test)
```

### Pipeline with GridSearch

```python
from sklearn.model_selection import GridSearchCV

# Create pipeline
pipe = Pipeline([
    ('imputer', SimpleImputer()),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])

# Define parameter grid (use step_name__parameter)
param_grid = {
    'imputer__strategy': ['mean', 'median'],
    'model__C': [0.1, 1, 10],
    'model__solver': ['lbfgs', 'liblinear']
}

# Grid search
grid = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)

print(f"Best params: {grid.best_params_}")
print(f"Best score: {grid.best_score_:.3f}")
```

### Save and Load Pipeline

```python
import joblib

# Save entire pipeline
joblib.dump(full_pipeline, 'model_pipeline.pkl')

# Load and use
loaded_pipeline = joblib.load('model_pipeline.pkl')
predictions = loaded_pipeline.predict(new_data)
```

---

## 9. Complete Feature Engineering Workflow

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 1. Load data
df = pd.read_csv('data.csv')

# 2. Initial exploration
print(df.info())
print(df.describe())
print(df.isnull().sum())

# 3. Define feature types
numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = df.select_dtypes(include=['object']).columns.tolist()

# Remove target from features
target = 'target_column'
numeric_features = [f for f in numeric_features if f != target]

# 4. Split data FIRST (before any preprocessing)
X = df.drop(columns=[target])
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Create preprocessing pipeline
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# 6. Full pipeline with model
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('feature_selection', SelectKBest(f_classif, k=20)),
    ('classifier', LogisticRegression(max_iter=1000))
])

# 7. Fit and evaluate
full_pipeline.fit(X_train, y_train)
y_pred = full_pipeline.predict(X_test)

print(classification_report(y_test, y_pred))
```

---

## Quick Reference

### Imputation Cheat Sheet

```python
# Numeric
df['col'].fillna(df['col'].mean(), inplace=True)   # Mean
df['col'].fillna(df['col'].median(), inplace=True) # Median

# Categorical
df['col'].fillna(df['col'].mode()[0], inplace=True)  # Mode
df['col'].fillna('Unknown', inplace=True)            # Constant

# Sklearn
SimpleImputer(strategy='mean')      # mean, median, most_frequent, constant
```

### Encoding Cheat Sheet

```python
# One-Hot (nominal categories)
pd.get_dummies(df['col'], prefix='col')

# Dummy (avoid multicollinearity)
pd.get_dummies(df['col'], drop_first=True)

# Label Encoding (for trees)
LabelEncoder().fit_transform(df['col'])

# Ordinal (ordered categories)
OrdinalEncoder(categories=[['S', 'M', 'L']])
```

### Scaling Cheat Sheet

```python
StandardScaler()   # Z-score: (x-μ)/σ → for linear models, NN
MinMaxScaler()     # [0,1] range → for bounded features
RobustScaler()     # Uses median/IQR → for outliers
# Trees don't need scaling!
```

### Pipeline Pattern

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Basic
pipe = Pipeline([
    ('step1', Transformer1()),
    ('step2', Transformer2()),
    ('model', Model())
])

# Column-specific
preprocessor = ColumnTransformer([
    ('numeric', numeric_pipeline, numeric_cols),
    ('categorical', categorical_pipeline, cat_cols)
])
```

### Feature Engineering Decision Tree

```
Missing Values?
├── Few → Remove rows
├── Many in column → Remove column
└── Moderate → Impute (mean/median/mode)

Categorical Data?
├── Binary → 0/1
├── Ordered → Ordinal encoding
├── Unordered + Linear model → One-Hot
└── Unordered + Tree model → Label encoding

Skewed Distribution?
├── Right-skewed → Log transform
└── Outliers → RobustScaler or Cap

High Cardinality?
├── Top N categories + "Other"
└── Target encoding (careful of leakage!)
```

---

## See Also

**Related Concepts**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Feature engineering for text data: tokenization, stemming, stopwords removal
- [Regularization](../../deep-learning-core/reference/regularization.md) - Regularization as implicit feature selection; L1 (LASSO) drives coefficients to zero

**Prerequisites**
- [Regression Models](./regression_models.md) - How engineered features feed into regression models

**Advanced Topics**
- [Dimensionality Reduction](../../ml-advanced/reference/dimensionality_reduction.md) - PCA and t-SNE for reducing feature space while preserving information
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Data loading and preparation before feature engineering
