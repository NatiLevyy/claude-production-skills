# Common Misconceptions

A comprehensive guide to ML/DL misconceptions and their corrections, organized by topic.

---

## Table of Contents

1. [Data Handling Misconceptions](#1-data-handling-misconceptions)
2. [Model Training Misconceptions](#2-model-training-misconceptions)
3. [Neural Network Misconceptions](#3-neural-network-misconceptions)
4. [PyTorch-Specific Misconceptions](#4-pytorch-specific-misconceptions)
5. [Evaluation Misconceptions](#5-evaluation-misconceptions)
6. [Architecture-Specific Misconceptions](#6-architecture-specific-misconceptions)
7. [NLP & Transformers Misconceptions](#7-nlp--transformers-misconceptions)
8. [RAG & Embeddings Misconceptions](#8-rag--embeddings-misconceptions)
9. [Optimization Misconceptions](#9-optimization-misconceptions)
10. [Classical ML Misconceptions](#10-classical-ml-misconceptions)

---

## 1. Data Handling Misconceptions

### Data Scaling

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Fit scaler on all data, then split | Split FIRST, then fit scaler on train only | Prevents data leakage - scaler shouldn't "see" test statistics |
| `scaler.fit(X)` then split | `scaler.fit_transform(X_train)`, `scaler.transform(X_test)` | Test data must remain truly unseen |
| Scale data for all models | Tree-based models (RF, XGBoost) don't need scaling | Trees are scale-invariant |

**Code Example**:
```python
# WRONG: Data leakage!
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Sees test data!
X_train, X_test = train_test_split(X_scaled, ...)

# CORRECT: No leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, ...)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Learn from train
X_test_scaled = scaler.transform(X_test)        # Apply to test
```

---

### Train/Test Split

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Random split without stratify | Use `stratify=y` for classification | Preserves class distribution |
| No `random_state` | Always set `random_state=42` | Results reproducible |
| Shuffle time series data | Use `TimeSeriesSplit`, no shuffle | Temporal dependencies must be preserved |

**Code Example**:
```python
# WRONG: May get unbalanced splits
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# CORRECT: Preserves class distribution, reproducible
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

---

### Missing Data

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Delete all rows with any missing | Consider imputation first | May lose too much data |
| Impute with mean for skewed data | Use median for skewed distributions | Mean is sensitive to outliers |
| Use TF-IDF vectors for LDA | Use raw counts (CountVectorizer) for LDA | LDA expects word counts, not weighted values |

---

## 2. Model Training Misconceptions

### Overfitting & Underfitting

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| High training accuracy = good model | Must check validation/test accuracy | High train + low test = overfitting |
| Add more layers to fix underfitting always | Could be insufficient data or wrong features | More complexity isn't always the answer |
| Accuracy of 99% is always great | Check for class imbalance | With 99% negative class, predicting all negative gives 99% accuracy |

---

### Learning Rate

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Smaller learning rate is always safer | Too small = never converges | Must tune, not just minimize |
| Same learning rate for all layers | Fine-tuning uses lower LR for pretrained layers | Pretrained weights need gentler updates |
| Fixed learning rate throughout training | Use learning rate schedulers | Decay helps converge to better minima |

**Code Example**:
```python
# Different learning rates for different layers (fine-tuning)
optimizer = optim.Adam([
    {'params': model.backbone.parameters(), 'lr': 1e-5},  # Pretrained: low LR
    {'params': model.head.parameters(), 'lr': 1e-3}       # New: high LR
])
```

---

### Regularization

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Higher dropout is always better | Too much dropout (>0.5) prevents learning | Need balance |
| Regularization only for overfitting | Also helps with stability and convergence | Multiple benefits |
| LASSO provides p-values | LASSO cannot compute p-values; use two-step pattern | Need OLS on selected features for p-values |

**Two-Step Pattern for LASSO**:
```python
# Step 1: LASSO for feature selection
lasso = LassoCV(cv=5)
lasso.fit(X_train, y_train)
selected_features = X.columns[lasso.coef_ != 0]

# Step 2: OLS on selected features for p-values
import statsmodels.api as sm
X_subset = X[selected_features]
model = sm.OLS(y, sm.add_constant(X_subset)).fit()
print(model.pvalues)  # Now we have p-values!
```

---

## 3. Neural Network Misconceptions

### Backpropagation

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| "Backprop sends errors backward" | Backprop computes gradients using chain rule | Gradients, not errors, flow backward |
| "It's a type of neural network" | It's an algorithm for computing gradients | Algorithm, not architecture |
| Need to implement backprop manually | `loss.backward()` does it automatically | PyTorch handles it |

---

### Activation Functions

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Add softmax when using CrossEntropyLoss | CrossEntropyLoss INCLUDES softmax internally | Double softmax breaks training |
| Add sigmoid when using BCEWithLogitsLoss | BCEWithLogitsLoss INCLUDES sigmoid | Same reason |
| Use sigmoid/tanh in deep networks | Use ReLU (avoids vanishing gradients) | Sigmoid saturates, gradient vanishes |
| Neural network without activations = deep model | Without activations, all layers collapse to one linear transformation | Activations enable learning complex patterns |

**Code Example**:
```python
# WRONG: Double softmax
model = nn.Sequential(
    nn.Linear(64, 10),
    nn.Softmax(dim=1)  # DON'T DO THIS!
)
criterion = nn.CrossEntropyLoss()  # Already applies softmax!

# CORRECT: No softmax in model
model = nn.Sequential(
    nn.Linear(64, 10)
    # No activation - CrossEntropyLoss handles it
)
criterion = nn.CrossEntropyLoss()
```

---

### Dropout

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Dropout removes neurons permanently | Dropout randomly zeros neurons DURING TRAINING only | Different neurons each forward pass |
| Dropout active during inference | Must call `model.eval()` to disable dropout | Otherwise predictions are stochastic |
| Dropout probability = neurons kept | Dropout probability = neurons dropped | p=0.5 means 50% are zeroed |

---

### Batch Normalization

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| BatchNorm is just like StandardScaler | BatchNorm normalizes per batch AND has learnable scale/shift parameters | It learns optimal normalization |
| Put BatchNorm after activation | Often better BEFORE activation: Linear -> BatchNorm -> ReLU | Debate exists, but before is common |
| BatchNorm works with batch_size=1 | BatchNorm needs batch_size > 1 to compute meaningful statistics | Use LayerNorm for batch_size=1 |

---

### Loss Functions

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| MSE is always good for regression | MSE penalizes outliers heavily; use MAE or Huber for robustness | Choice depends on sensitivity to outliers |
| CrossEntropyLoss for binary classification | Use BCEWithLogitsLoss for binary, CrossEntropyLoss for multi-class | Different implementations |
| Loss function doesn't matter much | Loss function defines what "good" means - crucial choice | Directly affects what model learns |

---

## 4. PyTorch-Specific Misconceptions

### Training Loop

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Skip `optimizer.zero_grad()` | Must zero gradients each step (they accumulate by default!) | Gradients from previous batch add up |
| Evaluate without `model.eval()` | Must call `model.eval()` before inference | Dropout/BatchNorm behave differently |
| Inference without `torch.no_grad()` | Use `torch.no_grad()` for inference | Saves memory, speeds up computation |

**Code Example**:
```python
# WRONG: Missing zero_grad
for epoch in range(epochs):
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()  # Gradients ACCUMULATE!
    optimizer.step()

# CORRECT: Zero gradients each step
for epoch in range(epochs):
    optimizer.zero_grad()  # Clear first!
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()
```

---

### Device Management

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Model on GPU, data on CPU | Both must be on same device | RuntimeError otherwise |
| Forget `.to(device)` for new tensors | Every tensor involved must be on same device | Easy to miss intermediate tensors |

**Code Example**:
```python
# WRONG: Mixing devices
model = model.cuda()
X = torch.randn(32, 10)  # On CPU!
output = model(X)  # Error!

# CORRECT: Same device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
X = X.to(device)
output = model(X)
```

---

### Tensor Operations

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| `torch.tensor(X_numpy)` for float data | `torch.tensor(X_numpy, dtype=torch.float32)` | Default dtype may be wrong |
| In-place operations with gradients | Use non-in-place: `x = x + 1` not `x += 1` | In-place ops can break gradient computation |
| LSTM with default `batch_first=False` | Set `batch_first=True` for [batch, seq, features] | Default expects [seq, batch, features] |

---

### Mode Switching

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Forget to switch back to `train()` after eval | Call `model.train()` before next training epoch | Otherwise dropout stays disabled |
| Think `eval()` disables gradient computation | `eval()` changes behavior, `torch.no_grad()` disables gradients | They do different things |

**Code Example**:
```python
# Full correct pattern
for epoch in range(epochs):
    # Training
    model.train()
    for batch in train_loader:
        # ... training code ...

    # Validation
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            # ... validation code ...

    # DON'T FORGET: Switch back to train for next epoch!
```

---

## 5. Evaluation Misconceptions

### Metrics

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Accuracy is the best metric | F1, Precision, Recall better for imbalanced data | 99% accuracy means nothing if 99% is one class |
| Optimize for accuracy in imbalanced data | Optimize for F1 or use class weights | Accuracy is misleading |
| Report only accuracy | Report full classification_report | Shows per-class performance |

**Example**:
```
Fraud Detection (1% fraud rate):

Model A: Always predicts "Not Fraud"
  Accuracy: 99%  <- Looks great!
  Recall: 0%     <- Catches zero fraud! Useless!

Model B: Catches 80% of fraud
  Accuracy: 98%  <- Lower
  Recall: 80%    <- Actually useful!
```

---

### ROC-AUC

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| AUC from class predictions | AUC needs probability scores (`predict_proba`) | Predictions lose ranking information |
| AUC = 0.5 is terrible | AUC = 0.5 is random baseline | Anything above 0.5 has some signal |

---

### Cross-Validation

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Shuffle time series in CV | Use TimeSeriesSplit for time series | Shuffling breaks temporal order |
| Fit preprocessing in CV loop on all folds | Fit preprocessing only on training folds | Prevents leakage |

---

## 6. Architecture-Specific Misconceptions

### CNNs

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Augment validation/test data | Only augment training data | Validation must reflect real performance |
| Use random normalization values | Use ImageNet stats: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] | Pretrained models expect these |
| Freeze new classifier layer | New layers must be trainable (`requires_grad=True`) | Can't learn if frozen |
| Calculate flatten size by guessing | Calculate: channels * height * width after all conv/pool layers | Common source of errors |

**Code Example**:
```python
# WRONG: New layer accidentally frozen
for param in model.parameters():
    param.requires_grad = False
model.fc = nn.Linear(512, 10)  # Also frozen!

# CORRECT: Explicitly unfreeze new layer
for param in model.parameters():
    param.requires_grad = False
model.fc = nn.Linear(512, 10)
for param in model.fc.parameters():
    param.requires_grad = True
```

---

### Sequence Models (RNN/LSTM)

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Shuffle time series data | Don't shuffle sequential data | Breaks temporal dependencies |
| Fit scaler on all time series data | Fit on training period only | Future data shouldn't influence past |
| Use first LSTM layer's hidden state | Use last layer: `h_n[-1]` not `h_n[0]` | Layer 0 is first (shallow), -1 is last (deep) |
| LSTM without `batch_first=True` | Set `batch_first=True` for clarity | Easier shape reasoning |

**Code Example**:
```python
# WRONG: Using first layer's hidden state
output, (h_n, c_n) = lstm(x)
final_hidden = h_n[0]  # First layer!

# CORRECT: Use last layer
final_hidden = h_n[-1]  # Last layer's hidden state
```

---

## 7. NLP & Transformers Misconceptions

### Tokenization

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Use different tokenizers for train/inference | Same tokenizer for model and data | Vocabulary mismatch otherwise |
| Skip padding and truncation | Always use `padding=True, truncation=True` | Batching fails without padding |
| Forget attention_mask | Pass `attention_mask` to model | Model treats padding as real tokens otherwise |

**Code Example**:
```python
# WRONG: Missing padding/truncation
tokens = tokenizer(texts)  # Variable lengths!

# CORRECT: Consistent lengths
tokens = tokenizer(
    texts,
    padding=True,           # Pad to longest
    truncation=True,        # Truncate if > max_length
    max_length=512,
    return_tensors="pt"
)
```

---

### Attention Mechanism

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| "Attention looks at important words" | Attention computes relevance between ALL position pairs | It's pairwise, not absolute importance |
| "Self-attention is the same as attention" | Self-attention: Q, K, V from same sequence; Cross-attention: Q from one, K/V from another | Different use cases |

---

### BERT vs GPT

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| "BERT can generate text" | BERT is encoder-only; use GPT/LLaMA for generation | Architecture determines capabilities |
| "GPT understands bidirectionally" | GPT is autoregressive (left-to-right only) | BERT is bidirectional |

---

### HuggingFace

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Mix different model's tokenizer | Tokenizer and model must match | Vocabulary mismatch |
| Default num_labels for classification | Specify `num_labels` when loading | Default is 2 |

**Code Example**:
```python
# WRONG: Tokenizer/model mismatch
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("roberta-base")
# Different vocabularies!

# CORRECT: Same model name
model_name = "roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=5)
```

---

## 8. RAG & Embeddings Misconceptions

### Chunking

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Very small chunks (100 chars) | Use 500+ chars with overlap | Information gets fragmented |
| No overlap between chunks | Use 20% overlap (e.g., 500 chunk, 100 overlap) | Context lost at boundaries |

---

### Embeddings

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Mix embedding models | Same model for indexing and querying | Embeddings are incompatible across models |
| Debug LLM when retrieval is the problem | Test retrieval separately first | Often retrieval, not LLM, is broken |

**Code Example**:
```python
# WRONG: Different models
index_embeddings = model_a.encode(documents)
query_embedding = model_b.encode(query)  # Different model!

# CORRECT: Same model
model = SentenceTransformer("all-MiniLM-L6-v2")
index_embeddings = model.encode(documents)
query_embedding = model.encode(query)
```

---

### Vector Search

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Ignore metadata filtering | Use metadata filters to narrow search | More relevant results |
| Semantic search for exact matches | Hybrid search (BM25 + semantic) for exact terms | Semantic misses exact names/IDs |

---

## 9. Optimization Misconceptions

### Optimizer Choice

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Always use SGD | Adam is better default; SGD for fine-tuning | Adam adapts learning rates |
| Adam with weight_decay | Use AdamW for proper weight decay | Adam's weight decay implementation is wrong |

---

### Gradient Issues

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Ignore NaN loss | Check for: too high LR, numerical issues, bad data | Indicates serious problem |
| Ignore stuck loss | Try different LR, architecture, or check data | May be local minimum or wrong setup |

**Debugging Training Issues**:
```
Loss not decreasing?
+-- Learning rate too high? -> Try 10x smaller
+-- Learning rate too low? -> Try 10x larger
+-- Bug in loss/data? -> Check shapes, labels
+-- Model too simple? -> Add layers

Loss is NaN?
+-- Learning rate too high
+-- Numerical instability -> Use BatchNorm
+-- Bad data (NaN in inputs)
```

---

## 10. Classical ML Misconceptions

### Clustering

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Euclidean distance for lat/lon | Use Haversine for geographic data | Earth is spherical |
| Ignore DBSCAN noise points (-1) | Check noise ratio, adjust eps/min_samples | High noise = bad parameters |
| K-Means with n_init=1 | Use n_init=10+ (default) | Avoids bad random initialization |

---

### Dimensionality Reduction

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| PCA on unscaled data | Scale BEFORE PCA | Features with larger scale dominate |
| t-SNE as preprocessing | t-SNE is for visualization only | Use PCA for preprocessing |

**Code Example**:
```python
# WRONG: t-SNE as features
X_tsne = TSNE().fit_transform(X)
model.fit(X_tsne, y)  # Bad!

# CORRECT: Use PCA for preprocessing
X_pca = PCA(n_components=50).fit_transform(X)
model.fit(X_pca, y)

# t-SNE for visualization only
X_tsne = TSNE().fit_transform(X)
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y)
```

---

### Regularization

| Wrong | Correct | Why It Matters |
|-------|---------|----------------|
| Ridge for feature selection | Lasso (L1) does feature selection | Ridge shrinks but keeps all features |
| Skip scaling with Ridge/Lasso | Always scale features with regularization | Regularization penalizes large weights |

---

## Quick Reference Tables

### Data Handling Mistakes
| Mistake | Consequence | Fix |
|---------|-------------|-----|
| Scale before split | Data leakage | Split first |
| No stratify | Unbalanced splits | Use `stratify=y` |
| Shuffle time series | Breaks temporal order | Use TimeSeriesSplit |

### PyTorch Mistakes
| Mistake | Consequence | Fix |
|---------|-------------|-----|
| Missing `zero_grad()` | Gradients accumulate | Add before forward pass |
| Missing `eval()` | Dropout active | Call before inference |
| Missing `no_grad()` | Wastes memory | Wrap inference |
| Wrong device | RuntimeError | Check `.to(device)` |

### Architecture Mistakes
| Mistake | Consequence | Fix |
|---------|-------------|-----|
| Double softmax | Training fails | Remove softmax from model |
| Augment val/test | Misleading metrics | Train only |
| Wrong LSTM hidden | Wrong layer's output | Use `h_n[-1]` |

### Evaluation Mistakes
| Mistake | Consequence | Fix |
|---------|-------------|-----|
| Accuracy on imbalanced | Misleading metric | Use F1/Precision/Recall |
| AUC from predictions | Wrong value | Use `predict_proba` |
| No random_state | Not reproducible | Set seed |

---

## See Also

### Prerequisites
- [../../ml-fundamentals/reference/model_evaluation.md](../../ml-fundamentals/reference/model_evaluation.md) - Correct understanding of evaluation metrics before learning what mistakes to avoid
- [../../data-pipeline/reference/data_foundations.md](../../data-pipeline/reference/data_foundations.md) - Proper data handling foundations to prevent data leakage misconceptions

### Related Concepts
- [../../pytorch-mastery/reference/debugging_tips.md](../../pytorch-mastery/reference/debugging_tips.md) - Debugging strategies for when misconceptions lead to training issues
- [../../pytorch-mastery/reference/training_patterns.md](../../pytorch-mastery/reference/training_patterns.md) - Correct training loop patterns to avoid PyTorch-specific mistakes
- [../../deep-learning-core/reference/regularization.md](../../deep-learning-core/reference/regularization.md) - Proper understanding of dropout, BatchNorm, and regularization techniques

### Advanced Topics
- [../../transformers-llm/reference/huggingface_guide.md](../../transformers-llm/reference/huggingface_guide.md) - Correct HuggingFace usage patterns to avoid tokenizer/model mismatches
- [../../rag-retrieval/reference/embeddings_guide.md](../../rag-retrieval/reference/embeddings_guide.md) - Proper embedding practices to avoid RAG misconceptions
- [../../nlp-classical/reference/text_vectorization.md](../../nlp-classical/reference/text_vectorization.md) - Correct TF-IDF and vectorization usage for NLP tasks
