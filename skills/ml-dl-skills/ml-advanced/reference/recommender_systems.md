# Recommender Systems: Matrix Factorization & NeuMF

מדריך מקיף לבניית מודלי המלצה עם Matrix Factorization ו-Neural Matrix Factorization.

## When to Use

**Use when:**
- יש דאטה דליל (Sparse Data) של אינטראקציות משתמש-פריט (למשל, דירוגי סרטים)
- המטרה היא לחזות ערך חסר (Rating Prediction) מתוך מטריצה ענקית
- יש צורך לתפוס הטיות (Biases) של משתמשים ושל פריטים

**Don't use when:**
- נדרשת יכולת הסבר (Explainability) גבוהה
- הבעיה דורשת לוגיקה בינארית מורכבת או תנאי סף קשיחים

---

## Model Selection

```
Problem: חיזוי דירוג משתמש לפריט (R̂_ij)
├─ If [הקשרים לינאריים פשוטים] → Matrix Factorization (MF) - Dot Product
└─ If [קשרים לא-לינאריים מורכבים] → NeuMF (GMF + MLP)
```

**Analogy:**
- **MF**: כמו להתאים **קו ישר** בין נקודות. עובד כשהקשרים פשוטים וישירים.
- **NeuMF**: כמו לצייר **עקומה גמישה**. משלב קו ישר (GMF) עם גמישות (MLP).

---

## Core Concepts

### The MF Formula

```
R̂_ij = μ + b_i + c_j + p_i · q_j
```

| Symbol | Meaning |
|--------|---------|
| `R̂_ij` | Predicted rating of user i for item j |
| `μ` | Global mean rating (ממוצע גלובלי) |
| `b_i` | User bias (הטיית משתמש - מבקר מחמיר/נדיב) |
| `c_j` | Item bias (הטיית פריט - סרט שכולם אוהבים) |
| `p_i` | User embedding vector |
| `q_j` | Item embedding vector |
| `p_i · q_j` | Dot product (מכפלה סקלרית) |

### NeuMF Architecture

```
User ID ──► [GMF Embedding] ──┐
                              ├── Element-wise Product ──┐
Item ID ──► [GMF Embedding] ──┘                          │
                                                         ├── Concat ──► [Prediction Layer] ──► Rating
User ID ──► [MLP Embedding] ──┐                          │
                              ├── Concat ──► [MLP Layers] ──┘
Item ID ──► [MLP Embedding] ──┘
```

---

## Data Preparation

### Re-enumerate IDs to Start from 0

```python
# Embeddings require IDs 0, 1, 2, ... (not sparse original IDs!)
user2newid = {old: new for new, old in enumerate(train_ratings['userId'].unique())}
movie2newid = {old: new for new, old in enumerate(movies['movieId'].unique())}

train_ratings['userId'] = train_ratings['userId'].map(user2newid)
train_ratings['movieId'] = train_ratings['movieId'].map(movie2newid)

test_ratings['userId'] = test_ratings['userId'].map(user2newid)
test_ratings['movieId'] = test_ratings['movieId'].map(movie2newid)

# CRITICAL: Save mappings for production!
user2newid_df = pd.DataFrame(list(user2newid.items()), columns=['old_userId', 'new_userId'])
user2newid_df.to_feather('user2newid.feather')
```

### Filter Test to Shared Users/Movies

```python
train_user_ids = set(train_ratings['userId'])
train_movie_ids = set(train_ratings['movieId'])

test_ratings = test_ratings[
    test_ratings['userId'].isin(train_user_ids) &
    test_ratings['movieId'].isin(train_movie_ids)
]
```

### Shuffle in Dataset, NOT DataLoader

```python
class RatingsDataset(torch.utils.data.Dataset):
    def __init__(self, df):
        # CRITICAL: Shuffle here! Random access in __getitem__ is
        # much slower than continuous access
        df = df.sample(frac=1.0).copy()

        self.movie_id = torch.tensor(df['movieId'].values, dtype=torch.long)
        self.userId = torch.tensor(df['userId'].values, dtype=torch.long)
        self.ratings = torch.tensor(df['rating'].values, dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.userId[idx], self.movie_id[idx], self.ratings[idx]
```

### DataLoader Optimization

```python
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=1600,      # Large batch for recommenders
    shuffle=False,        # Already shuffled in Dataset!
    pin_memory=True       # Critical for GPU transfer speed
)
```

---

## Model Implementations

### Matrix Factorization Model

```python
import torch
import torch.nn as nn

class MatrixFactorization(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=50, global_mean=0.0):
        super().__init__()

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        # Biases (CRITICAL for good performance!)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

        # Global mean (non-trainable)
        self.global_mean = nn.Parameter(
            torch.tensor(global_mean), requires_grad=False
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.user_embedding.weight, -0.01, 0.01)
        nn.init.uniform_(self.item_embedding.weight, -0.01, 0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_ids, item_ids):
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)

        dot_product = (user_emb * item_emb).sum(dim=1)

        user_b = self.user_bias(user_ids).squeeze()
        item_b = self.item_bias(item_ids).squeeze()

        return dot_product + user_b + item_b + self.global_mean
```

### Neural Matrix Factorization (NeuMF)

```python
class NeuMF(nn.Module):
    def __init__(self, num_users, num_items,
                 gmf_embedding_dim=32, mlp_embedding_dim=32,
                 mlp_hidden_layers=[64, 32, 16],
                 dropout_rate=0.2, global_mean=0.0):
        super().__init__()

        # ========== GMF Path ==========
        self.user_gmf_embedding = nn.Embedding(num_users, gmf_embedding_dim)
        self.item_gmf_embedding = nn.Embedding(num_items, gmf_embedding_dim)

        # ========== MLP Path (SEPARATE embeddings!) ==========
        self.user_mlp_embedding = nn.Embedding(num_users, mlp_embedding_dim)
        self.item_mlp_embedding = nn.Embedding(num_items, mlp_embedding_dim)

        # MLP Layers (pyramid structure)
        mlp_modules = []
        input_size = mlp_embedding_dim * 2
        for hidden_size in mlp_hidden_layers:
            mlp_modules.append(nn.Linear(input_size, hidden_size))
            mlp_modules.append(nn.ReLU())
            if dropout_rate > 0.0:
                mlp_modules.append(nn.Dropout(p=dropout_rate))
            input_size = hidden_size
        self.mlp_layers = nn.Sequential(*mlp_modules)

        # Biases
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_mean = nn.Parameter(
            torch.tensor(global_mean), requires_grad=False
        )

        # Prediction Layer
        combined_size = gmf_embedding_dim + mlp_hidden_layers[-1]
        self.prediction_layer = nn.Linear(combined_size, 1)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.user_gmf_embedding.weight, std=0.01)
        nn.init.normal_(self.item_gmf_embedding.weight, std=0.01)
        nn.init.normal_(self.user_mlp_embedding.weight, std=0.01)
        nn.init.normal_(self.item_mlp_embedding.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        for module in self.mlp_layers:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.prediction_layer.weight)
        nn.init.zeros_(self.prediction_layer.bias)

    def forward(self, user_ids, item_ids):
        # GMF Path
        gmf_user = self.user_gmf_embedding(user_ids)
        gmf_item = self.item_gmf_embedding(item_ids)
        gmf_vector = gmf_user * gmf_item

        # MLP Path
        mlp_user = self.user_mlp_embedding(user_ids)
        mlp_item = self.item_mlp_embedding(item_ids)
        mlp_input = torch.cat([mlp_user, mlp_item], dim=-1)
        mlp_vector = self.mlp_layers(mlp_input)

        # Concatenate & Predict
        combined = torch.cat([gmf_vector, mlp_vector], dim=-1)
        prediction = self.prediction_layer(combined).squeeze(-1)

        # Biases added OUTSIDE the neural network
        user_b = self.user_bias(user_ids).squeeze(-1)
        item_b = self.item_bias(item_ids).squeeze(-1)
        return prediction + user_b + item_b + self.global_mean
```

---

## Evaluation

### Validation with Explained Variance

```python
def validate(model, dataloader, device):
    model.eval()
    total_abs_error = 0.0
    total_sq_error = 0.0
    total_samples = 0
    all_ratings = []

    with torch.no_grad():
        for user_ids, movie_ids, ratings in dataloader:
            user_ids = user_ids.to(device)
            movie_ids = movie_ids.to(device)
            ratings = ratings.to(device)
            all_ratings.append(ratings.cpu())

            preds = model(user_ids, movie_ids)
            total_abs_error += torch.abs(preds - ratings).sum().item()
            total_sq_error += ((preds - ratings) ** 2).sum().item()
            total_samples += ratings.size(0)

    rmse = (total_sq_error / total_samples) ** 0.5
    mae = total_abs_error / total_samples

    all_ratings_tensor = torch.cat(all_ratings)
    var_actual = torch.var(all_ratings_tensor).item()
    mse = total_sq_error / total_samples
    explained_var = 1 - (mse / var_actual) if var_actual > 1e-6 else 0.0

    return rmse, mae, explained_var
```

### Success@k and Precision@k

```python
def evaluate_recommendations(predicted_ids, actual_ids, k_values):
    actual_set = set(actual_ids)
    success_at_k = []
    precision_at_k = []

    for k in k_values:
        top_k = set(predicted_ids[:k])
        hits = len(top_k & actual_set)
        success_at_k.append(1 if hits > 0 else 0)
        precision_at_k.append(hits / k)

    return success_at_k, precision_at_k
```

### t-SNE Visualization of Learned Embeddings

```python
from sklearn.manifold import TSNE

movie_embeddings_np = model.state_dict()['item_embedding.weight'].cpu().detach().numpy()
tsne = TSNE(n_components=2, random_state=42, perplexity=150, max_iter=300)
movie_embeddings_tsne = tsne.fit_transform(movie_embeddings_np)

movie_popularity = train_ratings.groupby('movieId').size().reset_index(name='count')
plt.scatter(
    movie_embeddings_tsne[:, 0], movie_embeddings_tsne[:, 1],
    c=np.log10(movie_popularity['count']), s=5
)
plt.colorbar(label='log10(popularity)')
plt.title('Movie Embeddings - Colored by Popularity')
```

---

## Training

### Training with Mid-Epoch Validation

```python
def train(model, train_loader, val_loader, device, epochs=5,
          lr=1e-3, weight_decay=1e-5, validate_every_n_batches=1000):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    global_step = 0

    for epoch in range(epochs):
        model.train()
        for user_ids, movie_ids, ratings in train_loader:
            user_ids = user_ids.to(device)
            movie_ids = movie_ids.to(device)
            ratings = ratings.to(device)

            preds = model(user_ids, movie_ids)
            loss = criterion(preds, ratings)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            global_step += 1

            if global_step % validate_every_n_batches == 0:
                rmse, mae, ev = validate(model, val_loader, device)
                print(f"Step {global_step}: Val RMSE={rmse:.4f}, MAE={mae:.4f}, EV={ev:.4f}")
                model.train()
```

### Making Recommendations

```python
def recommend_items(model, user_id, all_item_ids, known_items, device, top_k=10):
    model.eval()
    candidate_items = [i for i in all_item_ids if i not in known_items]
    if not candidate_items:
        return []

    user_tensor = torch.LongTensor([user_id] * len(candidate_items)).to(device)
    item_tensor = torch.LongTensor(candidate_items).to(device)

    with torch.no_grad():
        predictions = model(user_tensor, item_tensor).cpu().numpy()

    item_scores = sorted(zip(candidate_items, predictions), key=lambda x: x[1], reverse=True)
    return item_scores[:top_k]
```

---

## Key Parameters

| Parameter | Course Values | When to Change |
|-----------|--------------|----------------|
| `embedding_dim` | 50 | הגדל אם הדאטה מורכב, הקטן אם Overfitting |
| `batch_size` | 1600 | ערך גבוה משפר מהירות במטריצות גדולות |
| `mlp_hidden_layers` | `[64, 32, 16]` | מבנה "פירמידה" לתמצות פיצ'רים |
| `dropout_rate` | 0.2 | הגדל אם Overfitting |
| `lr` | 1e-3 | הקטן אם Loss קופץ |

---

## Critical Pitfalls

### 1. Ignoring Systematic Biases
```python
# WRONG - only dot product
prediction = (user_emb * item_emb).sum(dim=1)

# CORRECT - with biases and global mean
prediction = dot_product + user_bias + item_bias + global_mean
```

### 2. Using MF for Non-Linear Relationships
MF assumes dot product interaction. For complex dependencies, use NeuMF.

### 3. Shared Embeddings for GMF and MLP
```python
# WRONG - shared embeddings limit flexibility
self.user_embedding = nn.Embedding(num_users, embedding_dim)

# CORRECT - separate embeddings
self.user_gmf_embedding = nn.Embedding(num_users, gmf_dim)
self.user_mlp_embedding = nn.Embedding(num_users, mlp_dim)
```

### 4. Biases Inside the MLP
```python
# WRONG - biases inside neural network
mlp_input = torch.cat([user, item, user_bias, item_bias], dim=-1)

# CORRECT - biases added linearly at the end
prediction = self.prediction_layer(combined) + user_b + item_b + global_mean
```

### 5. Not Shuffling Data Before Split
```python
# WRONG - relies only on DataLoader shuffle
train_loader = DataLoader(dataset, shuffle=True)

# CORRECT - shuffle entire DataFrame first
df = df.sample(frac=1.0).copy()
```

---

## Optimization Tips

- **Separate Embeddings for GMF/MLP**: Maximum flexibility for each path
- **Bias Injection at End**: Linear biases outside MLP = easier learning
- **PyTorch BMM**: More efficient dot product computation:
  ```python
  dot_product = torch.bmm(
      user_emb.unsqueeze(1),   # (batch, 1, emb_dim)
      item_emb.unsqueeze(2)    # (batch, emb_dim, 1)
  ).squeeze()
  ```
- **Pyramid MLP Structure**: `[64, 32, 16]` - progressively condenses features
- **Feather Format**: Use for fast I/O with large DataFrames

---

## Model Comparison

| This | Alternative | Prefer This When | Prefer Alt When |
|------|-------------|------------------|-----------------|
| **MF** | NeuMF | Simple, sparse, need speed | Need accuracy, complex interactions |
| **NeuMF** | MF | Non-linear interactions suspected | Limited compute, simple data |
| **User-Item MF** | Content-Based | Many interactions available | Cold Start (new items) |

---

## Course Results

**Dataset:** MovieLens (User, Movie, Rating)
- RMSE ~0.858 after 1 epoch
- Embedding Layers + Bias Terms + Global Mean = critical for stable training

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Three Pillars, loss functions, optimizers
- [Tensors & Operations](../../pytorch-mastery/reference/tensors_operations.md) - Tensor creation, broadcasting, shapes

**Related Concepts**
- [Ensemble Methods](ensemble_methods.md) - Alternative supervised approaches
- [Clustering Algorithms](clustering_algorithms.md) - Unsupervised grouping methods
- [Dimensionality Reduction](dimensionality_reduction.md) - PCA/t-SNE for embedding visualization

**Advanced Topics**
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Modern embedding approaches
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU optimization for large embedding tables
