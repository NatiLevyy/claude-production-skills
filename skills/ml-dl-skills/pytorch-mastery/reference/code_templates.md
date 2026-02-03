# ML/DL Code Templates
<!-- Source: code_templates.md - Hebrew University Course Material -->

## Table of Contents

1. [Standard EDA Pipeline](#1-standard-eda-pipeline)
2. [Preprocessing Template](#2-preprocessing-template)
3. [Model Training + Cross-Validation](#3-model-training--cross-validation)
4. [Simple Neural Network (PyTorch)](#4-simple-neural-network-pytorch)
5. [CNN for Images (Transfer Learning)](#5-cnn-for-images-transfer-learning)
6. [LSTM for Time Series](#6-lstm-for-time-series)
7. [XGBoost Quick Start](#7-xgboost-quick-start)
8. [Clustering with K-Means](#8-clustering-with-k-means)

---

## 1. Standard EDA Pipeline

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('data.csv')

# Basic info
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Distributions
df.hist(figsize=(15, 10), bins=50)
plt.tight_layout()
plt.show()

# Correlation matrix
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()

# Boxplots for outliers
for col in df.select_dtypes(include=[np.number]).columns:
    plt.figure()
    df.boxplot(column=col)
    plt.show()
```

---

## 2. Preprocessing Template

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Train/test split
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # stratify for classification
)

# Encoding categorical variables
le = LabelEncoder()
for col in X_train.select_dtypes(include=['object']).columns:
    X_train[col] = le.fit_transform(X_train[col])
    X_test[col] = le.transform(X_test[col])

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## 3. Model Training + Cross-Validation

```python
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Model with CV
model = RandomForestClassifier(random_state=42)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='f1_macro')
print(f'CV F1 Score: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})')

# Hyperparameter tuning
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}
grid_search = GridSearchCV(model, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

# Best model
best_model = grid_search.best_estimator_
print(f'Best params: {grid_search.best_params_}')

# Evaluation
y_pred = best_model.predict(X_test_scaled)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

---

## 4. Simple Neural Network (PyTorch)

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class SimpleNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Prepare data
X_train_tensor = torch.FloatTensor(X_train_scaled)
y_train_tensor = torch.LongTensor(y_train.values)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Model
model = SimpleNN(input_dim=X_train.shape[1], hidden_dim=64, output_dim=len(np.unique(y)))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(50):
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f'Epoch {epoch+1}, Loss: {loss.item():.4f}')
```

---

## 5. CNN for Images (Transfer Learning)

```python
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# Data transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load data
train_dataset = ImageFolder('path/to/train', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Load pretrained model
model = models.resnet18(pretrained=True)

# Freeze base layers (transfer learning)
for param in model.parameters():
    param.requires_grad = False

# Replace final layer
num_classes = len(train_dataset.classes)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Train only the final layer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)
```

---

## 6. LSTM for Time Series

```python
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])  # Last timestep
        return out

# Usage
model = LSTMModel(input_dim=1, hidden_dim=50, num_layers=2, output_dim=1)
```

---

## 7. XGBoost Quick Start

```python
import xgboost as xgb
from sklearn.metrics import mean_squared_error

# For regression
model = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# Feature importance
import matplotlib.pyplot as plt
xgb.plot_importance(model, max_num_features=10)
plt.show()
```

---

## 8. Clustering with K-Means

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Elbow method
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Plot
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.show()

# Best k
best_k = K_range[np.argmax(silhouette_scores)]
print(f'Best k: {best_k}')
```

---

## See Also

**Prerequisites**
- [Training Patterns](./training_patterns.md) - Detailed training loop patterns that these templates implement
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Data preprocessing and feature selection before model training

**Related Concepts**
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Evaluation metrics and cross-validation strategies used in the templates
- [Ensemble Methods](../../ml-advanced/reference/ensemble_methods.md) - Theory behind XGBoost and Random Forest models in the templates
- [Clustering Algorithms](../../ml-advanced/reference/clustering_algorithms.md) - K-Means and silhouette score theory for the clustering template

**Advanced Topics**
- [MNIST Patterns](../../cnn-vision/reference/mnist_patterns.md) - Specialized CNN training patterns for image classification
- [Transfer Learning](../../cnn-vision/reference/transfer_learning.md) - Detailed coverage of the transfer learning template with ResNet
- [LSTM GRU](../../sequence-models/reference/lstm_gru.md) - In-depth LSTM/GRU patterns for time series and sequence modeling
