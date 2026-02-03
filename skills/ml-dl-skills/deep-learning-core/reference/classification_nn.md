# Classification Neural Networks Reference

> Complete guide to building classification models with neural networks.

## Table of Contents
1. [Classification Fundamentals](#classification-fundamentals)
2. [Binary Classification](#binary-classification)
3. [Multi-class Classification](#multi-class-classification)
4. [Multi-label Classification](#multi-label-classification)
5. [Complete Pipeline](#complete-pipeline)
6. [Common Patterns](#common-patterns)

---

## Classification Fundamentals

### Classification Types

```
Binary Classification:
- 2 classes: positive/negative, yes/no
- Output: single probability (sigmoid)
- Examples: spam detection, disease diagnosis

Multi-class Classification:
- N classes, exactly 1 label per sample
- Output: probability distribution (softmax)
- Examples: digit recognition, image classification

Multi-label Classification:
- N classes, 0 or more labels per sample
- Output: independent probabilities (sigmoid per class)
- Examples: image tagging, document topics
```

### Output Activations

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Binary: Sigmoid → [0, 1]
logit = torch.tensor([2.0])
prob = torch.sigmoid(logit)  # 0.88

# Multi-class: Softmax → [0, 1], sum = 1
logits = torch.tensor([2.0, 1.0, 0.5])
probs = F.softmax(logits, dim=0)  # [0.59, 0.24, 0.17]

# Multi-label: Sigmoid per class → independent [0, 1]
logits = torch.tensor([2.0, -1.0, 0.5])
probs = torch.sigmoid(logits)  # [0.88, 0.27, 0.62]
```

---

## Binary Classification

### Model Architecture

```python
class BinaryClassifier(nn.Module):
    """
    Binary classification model

    Output: Single logit (use BCEWithLogitsLoss)
    """
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)  # Single output
        )

    def forward(self, x):
        return self.layers(x)  # Return logit, not probability

    def predict_proba(self, x):
        with torch.no_grad():
            logits = self.forward(x)
            return torch.sigmoid(logits)

    def predict(self, x, threshold=0.5):
        probs = self.predict_proba(x)
        return (probs >= threshold).int()
```

### Training Binary Classifier

```python
# Setup
model = BinaryClassifier(input_dim=20)
criterion = nn.BCEWithLogitsLoss()  # Includes sigmoid
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(num_epochs):
    model.train()
    for X_batch, y_batch in train_loader:
        # y_batch should be float: [0.0, 1.0, 1.0, 0.0, ...]
        y_batch = y_batch.float().unsqueeze(1)  # Shape: (batch, 1)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()
    with torch.no_grad():
        val_preds = model.predict(X_val)
        accuracy = (val_preds.squeeze() == y_val).float().mean()
```

### Handling Class Imbalance

```python
# Method 1: Weighted loss
pos_weight = torch.tensor([num_negative / num_positive])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Method 2: Oversampling minority class
from torch.utils.data import WeightedRandomSampler

weights = [1.0 if label == 0 else 5.0 for label in labels]
sampler = WeightedRandomSampler(weights, len(weights))
train_loader = DataLoader(dataset, batch_size=32, sampler=sampler)

# Method 3: Adjust decision threshold
# Instead of 0.5, use threshold based on precision-recall trade-off
threshold = 0.3  # Lower threshold catches more positives
predictions = (probs >= threshold).int()
```

---

## Multi-class Classification

### Model Architecture

```python
class MultiClassClassifier(nn.Module):
    """
    Multi-class classification (one label per sample)

    Output: N logits (one per class)
    """
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)  # N outputs
        )

    def forward(self, x):
        return self.layers(x)  # Return logits

    def predict_proba(self, x):
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)

    def predict(self, x):
        with torch.no_grad():
            logits = self.forward(x)
            return logits.argmax(dim=1)
```

### Training Multi-class Classifier

```python
# Setup
model = MultiClassClassifier(input_dim=784, num_classes=10)
criterion = nn.CrossEntropyLoss()  # Includes softmax
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(num_epochs):
    model.train()
    for X_batch, y_batch in train_loader:
        # y_batch should be long (class indices): [0, 3, 7, 2, ...]

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)  # y_batch is class indices
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            predictions = model.predict(X_batch)
            correct += (predictions == y_batch).sum().item()
            total += len(y_batch)

    accuracy = correct / total
    print(f"Epoch {epoch}: Accuracy = {accuracy:.4f}")
```

### Class Weights for Imbalance

```python
# Calculate class weights
class_counts = torch.bincount(train_labels)
class_weights = 1.0 / class_counts.float()
class_weights = class_weights / class_weights.sum()  # Normalize

criterion = nn.CrossEntropyLoss(weight=class_weights)
```

---

## Multi-label Classification

### Model Architecture

```python
class MultiLabelClassifier(nn.Module):
    """
    Multi-label classification (multiple labels per sample)

    Output: N independent sigmoid outputs
    """
    def __init__(self, input_dim, num_labels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_labels)  # N outputs (no softmax!)
        )

    def forward(self, x):
        return self.layers(x)  # Return logits

    def predict_proba(self, x):
        with torch.no_grad():
            logits = self.forward(x)
            return torch.sigmoid(logits)  # Independent probabilities

    def predict(self, x, threshold=0.5):
        probs = self.predict_proba(x)
        return (probs >= threshold).int()
```

### Training Multi-label Classifier

```python
# Setup
model = MultiLabelClassifier(input_dim=1000, num_labels=20)
criterion = nn.BCEWithLogitsLoss()  # Binary loss per label
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(num_epochs):
    model.train()
    for X_batch, y_batch in train_loader:
        # y_batch is multi-hot: [[1,0,1,0,...], [0,1,0,1,...], ...]
        y_batch = y_batch.float()

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
```

### Multi-label Metrics

```python
from sklearn.metrics import f1_score, hamming_loss

# Get predictions
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        preds = model.predict(X_batch)
        all_preds.append(preds)
        all_labels.append(y_batch)

preds = torch.cat(all_preds).numpy()
labels = torch.cat(all_labels).numpy()

# Metrics
f1_micro = f1_score(labels, preds, average='micro')
f1_macro = f1_score(labels, preds, average='macro')
hamming = hamming_loss(labels, preds)

print(f"F1 Micro: {f1_micro:.4f}")
print(f"F1 Macro: {f1_macro:.4f}")
print(f"Hamming Loss: {hamming:.4f}")
```

---

## Complete Pipeline

### Full Classification Pipeline

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

def train_classifier(X, y, model_class, num_epochs=100, batch_size=32,
                     learning_rate=0.001, val_split=0.2):
    """
    Complete training pipeline for classification
    """
    # 1. Prepare data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # Convert to tensors
    X_train = torch.FloatTensor(X_train)
    X_val = torch.FloatTensor(X_val)
    y_train = torch.LongTensor(y_train)
    y_val = torch.LongTensor(y_val)

    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 2. Setup model, loss, optimizer
    num_classes = len(np.unique(y))
    model = model_class(X.shape[1], num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5
    )

    # 3. Training loop
    best_val_acc = 0
    best_model_state = None

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val)
            val_preds = val_outputs.argmax(dim=1)
            val_acc = (val_preds == y_val).float().mean()

        scheduler.step(val_loss)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Val Acc = {val_acc:.4f}")

    # Load best model
    model.load_state_dict(best_model_state)

    return model, scaler


# Usage
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000, n_features=20, n_classes=3,
                           n_informative=10, random_state=42)

model, scaler = train_classifier(X, y, MultiClassClassifier)
```

---

## Common Patterns

### Confidence Calibration

```python
# Temperature scaling for better calibration
class CalibratedModel(nn.Module):
    def __init__(self, base_model, temperature=1.0):
        super().__init__()
        self.base_model = base_model
        self.temperature = nn.Parameter(torch.ones(1) * temperature)

    def forward(self, x):
        logits = self.base_model(x)
        return logits / self.temperature

# Train temperature on validation set
def calibrate_temperature(model, val_loader):
    calibrated = CalibratedModel(model)
    optimizer = torch.optim.LBFGS([calibrated.temperature], lr=0.01)
    criterion = nn.CrossEntropyLoss()

    for _ in range(100):
        def closure():
            optimizer.zero_grad()
            loss = 0
            for X, y in val_loader:
                logits = calibrated(X)
                loss += criterion(logits, y)
            loss.backward()
            return loss

        optimizer.step(closure)

    return calibrated
```

### Top-K Predictions

```python
def top_k_predictions(model, x, k=5):
    """Get top-k most likely classes"""
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        top_probs, top_classes = probs.topk(k, dim=1)

    return top_classes, top_probs
```

### Confusion Matrix

```python
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

def plot_confusion_matrix(model, test_loader, class_names):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in test_loader:
            preds = model(X).argmax(dim=1)
            all_preds.extend(preds.numpy())
            all_labels.extend(y.numpy())

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

    # Classification report
    print(classification_report(all_labels, all_preds, target_names=class_names))
```

### Ensemble Classification

```python
class EnsembleClassifier:
    def __init__(self, models):
        self.models = models

    def predict_proba(self, x):
        """Average probabilities from all models"""
        probs = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                logits = model(x)
                prob = F.softmax(logits, dim=1)
                probs.append(prob)

        return torch.stack(probs).mean(dim=0)

    def predict(self, x):
        probs = self.predict_proba(x)
        return probs.argmax(dim=1)

# Usage
ensemble = EnsembleClassifier([model1, model2, model3])
predictions = ensemble.predict(X_test)
```

---

## See Also

**Prerequisites**
- [Classification Basics](../../ml-fundamentals/reference/classification_basics.md) - Classical ML classification concepts: decision boundaries, logistic regression, confusion matrices
- [Loss Functions](./loss_functions.md) - Cross-entropy, BCEWithLogitsLoss, and focal loss for classification tasks
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Accuracy, precision, recall, F1, and ROC-AUC for classification evaluation

**Related Concepts**
- [Regularization](./regularization.md) - Dropout, weight decay, and early stopping to prevent overfitting in classifiers
- [Training Fundamentals](./training_fundamentals.md) - Complete training pipeline for classification models

**Advanced Topics**
- [Sequence Classification](../../sequence-models/reference/sequence_classification.md) - Text classification with RNNs and LSTMs; sentiment analysis and document classification
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Fine-tuning BERT for text classification; achieving state-of-the-art on NLP benchmarks
- [CNN Architectures](../../cnn-vision/reference/cnn_architectures.md) - Image classification with ResNet, VGG, and EfficientNet; when to use CNNs vs fully-connected networks
