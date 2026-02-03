# Dimensionality Reduction

PCA, t-SNE, UMAP, PaCMAP, MDS, and Visualization Techniques for High-Dimensional Data.

---

## Table of Contents

1. [PCA - Principal Component Analysis (Detailed)](#1-pca---principal-component-analysis-detailed)
2. [t-SNE (t-Distributed Stochastic Neighbor Embedding)](#2-t-sne-t-distributed-stochastic-neighbor-embedding)
3. [UMAP (Uniform Manifold Approximation and Projection)](#3-umap-uniform-manifold-approximation-and-projection)
4. [PaCMAP (Pairwise Controlled Manifold Approximation)](#4-pacmap-pairwise-controlled-manifold-approximation)
5. [Cluster Homogeneity Testing](#5-cluster-homogeneity-testing)
6. [Complete MNIST Clustering Pipeline](#6-complete-mnist-clustering-pipeline)
7. [Dimensionality Reduction Comparison](#7-dimensionality-reduction-comparison)
8. [MDS (Multidimensional Scaling)](#8-mds-multidimensional-scaling)
9. [Real-World Example: Knesset Voting Patterns](#9-real-world-example-knesset-voting-patterns)
10. [Merging Multiple Data Sources for Analysis](#10-merging-multiple-data-sources-for-analysis)
11. [Time Series Clustering with t-SNE](#11-time-series-clustering-with-t-sne)
12. [PCA Interpretation with Survey Data](#12-pca-interpretation-with-survey-data)
13. [Summary: Choosing the Right Method](#13-summary-choosing-the-right-method)

---

## 1. PCA - Principal Component Analysis (Detailed)

### Concept

PCA finds orthogonal axes (principal components) that maximize variance in the data.

```
Original Data (n features) → PCA → Reduced Data (k components)

Each component is a linear combination of original features:
PC1 = a₁·feature1 + a₂·feature2 + ... + aₙ·featureN
```

### Iris Dataset Example

```python
from sklearn import datasets
from sklearn.decomposition import PCA
import pandas as pd

# Load Iris dataset
iris = datasets.load_iris()
print(f"Shape: {iris.data.shape}")  # (150, 4)
print(f"Features: {iris.feature_names}")
print(f"Classes: {iris.target_names}")

# Create DataFrame
data = pd.DataFrame(iris.data, columns=iris.feature_names)
data['class'] = iris.target
```

### Fitting PCA

```python
# Reduce from 4D to 3D
pca = PCA(n_components=3)
X_reduced = pca.fit_transform(data[iris.feature_names])

print(f"Reduced shape: {X_reduced.shape}")  # (150, 3)
```

### Explained Variance

```python
# How much information each component captures
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
# e.g., [0.9246, 0.0531, 0.0172] - PC1 captures 92.46%!

print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.2%}")
# 99.49% - almost all information preserved
```

### Component Composition (Eigenvectors)

```python
# What features contribute to each principal component?
for i, component in enumerate(pca.components_):
    print(f"\nPC{i+1}:")
    for j, weight in enumerate(component):
        sign = '+' if weight >= 0 else ''
        print(f"  {sign}{weight:.3f} × {iris.feature_names[j]}")
```

**Example Output:**
```
PC1:
  +0.361 × sepal length (cm)
  -0.085 × sepal width (cm)
  +0.857 × petal length (cm)
  +0.358 × petal width (cm)
```

### 2D PCA Visualization

```python
# Reduce to 2D for visualization
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(data[iris.feature_names])

plt.figure(figsize=(10, 8))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=iris.target, cmap='prism')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Iris Dataset: 2D PCA')
plt.colorbar(label='Class')
```

### Train/Test Split with PCA

**Important:** Fit PCA only on training data, then transform test data.

```python
from sklearn.model_selection import train_test_split

# Split data
train, test = train_test_split(data, test_size=0.5, random_state=42)

# Fit PCA on training data only
pca = PCA(n_components=2, whiten=True)
pca.fit(train[iris.feature_names])

# Transform both train and test
train_pca = pca.transform(train[iris.feature_names])
test_pca = pca.transform(test[iris.feature_names])

# Visualize test data
plt.scatter(test_pca[:, 0], test_pca[:, 1], c=test['class'], cmap='prism')
```

### PCA Methods Reference

| Method | Description |
|--------|-------------|
| `fit(X)` | Compute principal components |
| `transform(X)` | Apply dimensionality reduction |
| `fit_transform(X)` | Fit and transform in one step |
| `inverse_transform(X)` | Transform back to original space |
| `get_covariance()` | Compute data covariance matrix |

### PCA Attributes

| Attribute | Description |
|-----------|-------------|
| `components_` | Principal axes (eigenvectors) |
| `explained_variance_` | Variance explained by each component |
| `explained_variance_ratio_` | Percentage of variance per component |
| `n_components_` | Number of components |
| `mean_` | Per-feature mean (for centering) |

---

## 2. t-SNE (t-Distributed Stochastic Neighbor Embedding)

### When to Use

- **Visualization** of high-dimensional data
- Finding clusters that PCA misses
- Non-linear dimensionality reduction

**Important:** t-SNE is for **visualization only**, not for downstream ML.

### Basic Usage

```python
from sklearn.manifold import TSNE

tsne = TSNE(
    n_components=2,      # Usually 2 or 3
    perplexity=40,       # Balance local/global structure (5-50)
    n_iter=300,          # Number of iterations (>=250)
    random_state=42,
    verbose=1
)

X_tsne = tsne.fit_transform(X)
```

### Perplexity Parameter

| Perplexity | Effect |
|------------|--------|
| **Low (5-10)** | Focus on local structure, small clusters |
| **Medium (30-50)** | Balanced view |
| **High (50-100)** | More global structure |

**Rule of thumb:** perplexity ≈ sqrt(n_samples)

### MNIST Example

```python
from sklearn.manifold import TSNE
import numpy as np

# Load MNIST (28x28 = 784 dimensions)
# X shape: (70000, 784), y shape: (70000,)

sample_size = 7000  # t-SNE is slow on large data

tsne = TSNE(
    n_components=2,
    perplexity=40,
    n_iter=300,
    random_state=42,
    verbose=1
)

X_tsne = tsne.fit_transform(X[:sample_size])

# Visualize
plt.figure(figsize=(12, 12))
for digit in range(10):
    mask = y[:sample_size] == digit
    plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1], label=str(digit), alpha=0.6)
plt.legend()
plt.title('MNIST t-SNE Visualization')
```

### PCA + t-SNE Pipeline (Recommended)

t-SNE is slow on high dimensions. Use PCA first:

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Step 1: PCA reduces 784 → 50 dimensions
pca = PCA(n_components=50)
X_pca = pca.fit_transform(X[:sample_size])
print(f"Variance preserved: {pca.explained_variance_ratio_.sum():.2%}")

# Step 2: t-SNE on reduced data (much faster!)
tsne = TSNE(
    n_components=2,
    perplexity=40,
    n_iter=300,
    init='pca',  # Use PCA initialization
    random_state=42
)
X_tsne = tsne.fit_transform(X_pca)
```

### 3D t-SNE

```python
from mpl_toolkits.mplot3d import Axes3D

tsne_3d = TSNE(n_components=3, perplexity=40, n_iter=300, random_state=42)
X_3d = tsne_3d.fit_transform(X[:sample_size])

fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(111, projection='3d')

for digit in range(10):
    mask = y[:sample_size] == digit
    ax.scatter(X_3d[mask, 0], X_3d[mask, 1], X_3d[mask, 2], label=str(digit))

plt.legend()
```

---

## 3. UMAP (Uniform Manifold Approximation and Projection)

### Advantages over t-SNE

- **Faster** than t-SNE
- **Preserves global structure** better
- Can be used for **downstream tasks** (not just visualization)
- Supports **transform()** on new data

### Installation

```bash
pip install umap-learn
```

### Basic Usage

```python
import umap

umap_model = umap.UMAP(
    n_components=2,
    n_neighbors=15,      # Local neighborhood size
    min_dist=0.1,        # Minimum distance between points
    metric='euclidean',
    random_state=42
)

X_umap = umap_model.fit_transform(X[:sample_size])

# Visualize
plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y[:sample_size], cmap='tab10', s=1)
```

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_neighbors` | 15 | Local vs global balance |
| `min_dist` | 0.1 | How tight clusters are (0.0-1.0) |
| `metric` | euclidean | Distance metric |
| `n_components` | 2 | Output dimensions |

---

## 4. PaCMAP (Pairwise Controlled Manifold Approximation)

### When to Use

- Newer alternative to t-SNE/UMAP
- Better at preserving **both** local and global structure
- Good for very high-dimensional data

### Installation

```bash
pip install pacmap
```

### Basic Usage

```python
import pacmap

pacmap_model = pacmap.PaCMAP(
    n_components=2,
    n_neighbors=None,    # Auto-select
    MN_ratio=0.5,        # Mid-near pair ratio
    FP_ratio=2.0         # Far pair ratio
)

X_pacmap = pacmap_model.fit_transform(X[:sample_size], init='pca')

plt.scatter(X_pacmap[:, 0], X_pacmap[:, 1], c=y[:sample_size], cmap='tab10', s=1)
```

---

## 5. Cluster Homogeneity Testing

### The Problem

After clustering, how do we know if clusters are "pure" (contain one class)?

### Homogeneity Function

```python
def check_cluster_homogeneity(true_labels, predicted_labels):
    """
    Check how well clusters align with true labels.
    Returns overall accuracy if each cluster is assigned its dominant label.
    """
    total_correct = 0
    total_all = 0

    for cluster_id in np.unique(predicted_labels):
        # Get true labels for points in this cluster
        cluster_mask = predicted_labels == cluster_id
        cluster_true_labels = true_labels[cluster_mask]

        # Count frequency of each true label
        label_counts = np.bincount(cluster_true_labels)

        # Find dominant label
        dominant_label = np.argmax(label_counts)
        dominant_count = label_counts[dominant_label]
        cluster_size = len(cluster_true_labels)
        purity = dominant_count / cluster_size

        print(f"Cluster {cluster_id}: Size={cluster_size}, "
              f"Dominant Label={dominant_label} ({purity:.1%})")

        total_correct += dominant_count
        total_all += cluster_size

    accuracy = total_correct / total_all
    print(f"\nOverall Accuracy: {accuracy:.2%}")
    return accuracy
```

### Usage Example

```python
from sklearn.cluster import KMeans, AgglomerativeClustering

# K-Means clustering
kmeans = KMeans(n_clusters=10, n_init='auto', random_state=42)
kmeans_labels = kmeans.fit_predict(X[:sample_size])

print("=== K-Means ===")
check_cluster_homogeneity(y[:sample_size], kmeans_labels)

# Agglomerative clustering
agg = AgglomerativeClustering(n_clusters=10)
agg_labels = agg.fit_predict(X[:sample_size])

print("\n=== Agglomerative ===")
check_cluster_homogeneity(y[:sample_size], agg_labels)
```

### Improving Homogeneity

Try more clusters than expected classes:

```python
# 10 classes but 15 clusters → higher purity per cluster
agg_15 = AgglomerativeClustering(n_clusters=15)
agg_15_labels = agg_15.fit_predict(X[:sample_size])

check_cluster_homogeneity(y[:sample_size], agg_15_labels)

# 20 clusters → even higher purity
agg_20 = AgglomerativeClustering(n_clusters=20)
agg_20_labels = agg_20.fit_predict(X[:sample_size])

check_cluster_homogeneity(y[:sample_size], agg_20_labels)
```

---

## 6. Complete MNIST Clustering Pipeline

### Full Pipeline: PCA --> Clustering --> Visualization

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

# Load MNIST
# X: (n_samples, 784), y: (n_samples,)
sample_size = 10000

# Step 1: PCA for speed (784 → 50)
pca = PCA(n_components=50)
X_pca = pca.fit_transform(X[:sample_size])
print(f"PCA: {pca.explained_variance_ratio_.sum():.2%} variance")

# Step 2: K-Means on PCA data
clusters = list(range(5, 25))
inertias = []

for k in clusters:
    km = KMeans(n_clusters=k, n_init='auto', random_state=42)
    km.fit(X_pca)
    inertias.append(km.inertia_)

# Elbow plot with derivative
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(clusters, inertias, '*:')
ax[0].set_xlabel('Clusters')
ax[0].set_ylabel('Inertia')
ax[0].set_title('Elbow Method')

ax[1].plot(clusters[:-1], np.diff(inertias), '*:')
ax[1].set_xlabel('Clusters')
ax[1].set_ylabel('Inertia Derivative')
ax[1].set_title('Elbow Detection')
ax[1].grid(True)

# Step 3: t-SNE for visualization
tsne = TSNE(n_components=2, perplexity=40, n_iter=300, init='pca')
X_tsne = tsne.fit_transform(X_pca)

# Step 4: Visualize with cluster labels
best_k = 10
kmeans = KMeans(n_clusters=best_k, n_init='auto', random_state=42)
labels = kmeans.fit_predict(X_pca)

plt.figure(figsize=(12, 12))
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels, cmap='tab10', s=2)
plt.title('MNIST Clusters (K-Means on PCA, visualized with t-SNE)')
plt.colorbar(label='Cluster')
```

### Clustering on t-SNE Embeddings

```python
# Alternative: Cluster the t-SNE output directly
# Note: This clusters based on 2D visualization, not original features

clusters = list(range(5, 25))
inertias_tsne = []

for k in clusters:
    km = KMeans(n_clusters=k, n_init='auto', random_state=42)
    km.fit(X_tsne)
    inertias_tsne.append(km.inertia_)

# Compare elbow
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(clusters, inertias_tsne, '*:')
ax[0].set_title('Elbow on t-SNE')

ax[1].plot(clusters[:-1], np.diff(inertias_tsne), '*:')
ax[1].set_title('Derivative')
ax[1].grid(True)
```

---

## 7. Dimensionality Reduction Comparison

| Method | Speed | Global Structure | Local Structure | Downstream Use | When to Use |
|--------|-------|------------------|-----------------|----------------|-------------|
| **PCA** | Fast | Excellent | Poor | Yes | Pre-processing, linear data |
| **t-SNE** | Slow | Poor | Excellent | No | Visualization only |
| **UMAP** | Fast | Good | Good | Yes | General purpose |
| **PaCMAP** | Fast | Excellent | Excellent | Yes | Best of both worlds |
| **MDS** | Slow | Excellent | Medium | Yes | Distance preservation |

### Choosing the Right Method

```
Need to reduce dimensions for ML pipeline?
├── Yes → PCA or UMAP
└── No (just visualization)?
    ├── Data < 10K samples → t-SNE
    └── Data > 10K samples → UMAP or PaCMAP

Need to preserve global distances?
├── Yes → PCA, UMAP, PaCMAP, or MDS
└── No (only clusters matter) → t-SNE

Need to transform new data?
├── Yes → PCA or UMAP (has transform method)
└── No → Any method works
```

---

## 8. MDS (Multidimensional Scaling)

### Concept

MDS minimizes the difference between distances in input and output spaces.
Unlike PCA (which maximizes variance), MDS tries to **preserve pairwise distances**.

### Basic Usage

```python
from sklearn.manifold import MDS

mds = MDS(
    n_components=2,      # Output dimensions
    metric=True,         # Metric MDS (preserve actual distances)
    random_state=42,
    n_jobs=-1            # Parallel processing
)

X_mds = mds.fit_transform(X)

plt.scatter(X_mds[:, 0], X_mds[:, 1])
plt.title('MDS Projection')
```

### When to Use MDS

| Use Case | Why MDS |
|----------|---------|
| **Distance preservation** | Maintains pairwise relationships |
| **Non-linear data** | Better than PCA for curved manifolds |
| **Small datasets** | Works well with < 5000 samples |
| **Interpretable distances** | Output distances are meaningful |

### MDS vs Other Methods

| Aspect | MDS | PCA | t-SNE |
|--------|-----|-----|-------|
| **Preserves** | Distances | Variance | Local structure |
| **Speed** | Slow | Fast | Very slow |
| **Scalability** | Poor (O(n^2)) | Excellent | Poor |
| **Use for ML** | Yes | Yes | No |

---

## 9. Real-World Example: Knesset Voting Patterns

### Data Structure

Voting matrix where:
- Rows = Parliament Members (MPs)
- Columns = Votes
- Values: +1 (for), -1 (against), 0 (abstain/absent)

```python
import pickle
import numpy as np

# Load voting data
with open('vote_matrix.pickle', 'rb') as f:
    votings = pickle.load(f)            # Vote info (id, name)
    parliament_members = pickle.load(f)  # MP info (id, party)
    mp_parties = pickle.load(f)          # Party by MP-id
    mp_names = pickle.load(f)            # Name by MP-id
    data = pickle.load(f)                # Voting matrix (MPs × Votes)

print(f"MPs: {data.shape[0]}, Votes: {data.shape[1]}")
```

### Visualization Function with Labels

```python
def display_dims_with_labels(X0, X1, labels, names):
    """
    2D scatter plot with party colors and member name annotations.
    """
    colormap = plt.get_cmap('tab20')
    fig = plt.figure(figsize=(14, 14))

    # Get unique parties
    party_names, party_indices = np.unique(labels, return_inverse=True)

    for party_idx in range(len(party_names)):
        # Get members of this party
        member_mask = party_indices == party_idx
        member_indices = np.where(member_mask)[0]

        if len(member_indices) > 3:  # Only show parties with >3 members
            plt.scatter(
                X0[member_indices], X1[member_indices],
                c=[colormap.colors[party_idx]],
                label=party_names[party_idx],
                s=230
            )

            # Annotate names
            for i in member_indices:
                plt.annotate(names[i], (X0[i], X1[i]))

    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.legend(loc='lower right')
    plt.show()
```

### Compare All Methods

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, MDS
import umap
import pacmap

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(data)
print(f"PCA explained variance: {pca.explained_variance_ratio_}")

# t-SNE
tsne = TSNE(n_components=2, perplexity=10, n_iter=300, verbose=0)
X_tsne = tsne.fit_transform(data)

# UMAP
umap_model = umap.UMAP()
X_umap = umap_model.fit_transform(data)

# PaCMAP
pacmap_model = pacmap.PaCMAP(n_components=2, n_neighbors=None, MN_ratio=0.5, FP_ratio=2.0)
X_pacmap = pacmap_model.fit_transform(data, init='pca')

# MDS
mds = MDS(n_components=2)
X_mds = mds.fit_transform(data)

# Visualize each
for name, X_reduced in [('PCA', X_pca), ('t-SNE', X_tsne),
                        ('UMAP', X_umap), ('PaCMAP', X_pacmap), ('MDS', X_mds)]:
    print(f"\n=== {name} ===")
    display_dims_with_labels(X_reduced[:, 0], X_reduced[:, 1], mp_parties, mp_names)
```

---

## 10. Merging Multiple Data Sources for Analysis

### US Elections Example: Socio-Economic Factors by State

Combine data from multiple Wikipedia tables:

| Variable | Source |
|----------|--------|
| Income | List of U.S. states by income |
| Education | List of U.S. states by educational attainment |
| Religiosity | List of U.S. states by religiosity |
| Life Expectancy | List of U.S. states by life expectancy |
| Urbanization | Urbanization in the United States |
| **Outcome** | Electoral Vote (2016) |

### Loading Multiple CSV Files

```python
import os
import pandas as pd

local_data_folder = 'ElectionsData'
data_file_names = ['Income', 'Education', 'Religiosity',
                   'Life Expectancy', 'Urbanization', 'Electoral Vote']

# Load each CSV into a dictionary
data_set = {}
for file_name in data_file_names:
    df = pd.read_csv(os.path.join(local_data_folder, file_name + '.csv'))
    df['State'] = df['State'].str.strip()  # Clean whitespace
    data_set[file_name] = df
```

### Merging on Common Key

```python
# Merge all dataframes on 'State' column
data = None
for file_name in data_file_names:
    if data is None:
        data = data_set[file_name]
    else:
        data = data.merge(
            data_set[file_name],
            left_on='State',
            right_on='State',
            how='inner'  # Keep only states present in all sources
        )

data.drop_duplicates(inplace=True)
print(f"Found {data.shape[0]} states & {data.shape[1]} columns")
```

### Prepare Features and Target

```python
# Separate features (X) and target (y)
feature_cols = [col for col in data.columns
                if col not in ['IsRepublican', 'State']]

X = data[feature_cols]
y = data['IsRepublican']

print(f"X: {X.shape}")  # (50, 5) - 50 states, 5 features
print(f"y: {y.shape}")  # (50,)
```

### PCA Visualization with Labels

```python
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# PCA transform (unsupervised - doesn't use y!)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Plot with party colors and state annotations
plt.figure(figsize=(12, 8))
plt.scatter(X_pca[y==1, 0], X_pca[y==1, 1], c='red', s=150,
            label='Republican', marker='o')
plt.scatter(X_pca[y==0, 0], X_pca[y==0, 1], c='blue', s=150,
            label='Democrat', marker='d')

# Annotate each point with state name
for idx, state in enumerate(data['State']):
    plt.annotate(state, (X_pca[idx, 0], X_pca[idx, 1]), fontsize=8)

plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.title('US States by Socio-Economic Factors (PCA)')
plt.show()
```

### t-SNE Visualization

```python
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, init='pca', random_state=42)
X_tsne = tsne.fit_transform(X)

plt.figure(figsize=(12, 8))
plt.scatter(X_tsne[y==1, 0], X_tsne[y==1, 1], c='red', s=150,
            label='Republican')
plt.scatter(X_tsne[y==0, 0], X_tsne[y==0, 1], c='blue', s=150,
            label='Democrat')

for idx, state in enumerate(data['State']):
    plt.annotate(state, (X_tsne[idx, 0], X_tsne[idx, 1]), fontsize=8)

plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.legend()
plt.title('US States by Socio-Economic Factors (t-SNE)')
```

---

## 11. Time Series Clustering with t-SNE

### Sports Activity Recognition Dataset

- **19 activities** (sitting, walking, running, cycling, etc.)
- **8 subjects** (4 male, 4 female)
- **Multiple sensors** (accelerometer, gyroscope)
- **9,120 time series** samples

| Activity ID | Description |
|-------------|-------------|
| A1 | Sitting |
| A2 | Standing |
| A5-A6 | Ascending/Descending stairs |
| A9-A11 | Walking (various speeds) |
| A12 | Running |
| A15-A16 | Cycling |
| A17 | Rowing |
| A18 | Jumping |
| A19 | Playing basketball |

### Loading Time Series Data

```python
import numpy as np
import pandas as pd

# X shape: (n_samples, n_timesteps, n_sensors) or (n_samples, n_features)
# y: DataFrame with activity_id, subject_id, segment_id

# Flatten time series for sklearn
X_flat = X.reshape(len(X), -1)  # (9120, timesteps * sensors)
print(f"Flattened shape: {X_flat.shape}")
```

### t-SNE for Activity Recognition

```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def plot_tsne_activities(X, y):
    """Plot t-SNE colored by activity and subject."""

    # Flatten if needed
    X_flat = X.reshape(len(X), -1)

    # t-SNE
    tsne = TSNE(n_components=2, perplexity=20, random_state=42)
    X_embedded = tsne.fit_transform(X_flat)

    # Plot by activity
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        X_embedded[:, 0], X_embedded[:, 1],
        c=y['activity_id'].cat.codes,
        cmap='viridis',
        alpha=0.6,
        s=10
    )
    plt.colorbar(scatter, label='Activity ID')
    plt.title('t-SNE: Sports Activities')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.show()

    # Plot by subject
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        X_embedded[:, 0], X_embedded[:, 1],
        c=y['subject_id'].cat.codes,
        cmap='plasma',
        alpha=0.6,
        s=10
    )
    plt.colorbar(scatter, label='Subject ID')
    plt.title('t-SNE: By Subject')
    plt.show()

plot_tsne_activities(X, y)
```

### 3D t-SNE for Better Separation

```python
from sklearn.manifold import TSNE
from mpl_toolkits.mplot3d import Axes3D

def plot_tsne_3d(X, y):
    """3D t-SNE with interactive rotation."""

    X_flat = X.reshape(len(X), -1)

    print("Computing 3D t-SNE...")
    tsne = TSNE(n_components=3, perplexity=20, random_state=42)
    X_3d = tsne.fit_transform(X_flat)

    # 3D scatter plot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    scatter = ax.scatter(
        X_3d[:, 0], X_3d[:, 1], X_3d[:, 2],
        c=y['activity_id'].cat.codes,
        cmap='viridis',
        alpha=0.6,
        s=20
    )

    fig.colorbar(scatter, ax=ax, label='Activity ID', shrink=0.5)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_zlabel('t-SNE 3')
    ax.set_title('3D t-SNE: Sports Activities')
    plt.show()

# Use %matplotlib widget for interactive rotation
plot_tsne_3d(X, y)
```

### Visualizing Time Series Samples

```python
# Plot random samples from the dataset
plt.figure(figsize=(12, 8))
n_samples = 3

for i in range(n_samples):
    plt.subplot(n_samples, 1, i + 1)

    # Random sample
    idx = np.random.randint(0, len(X))

    # Plot first 250 timesteps
    plt.plot(X[idx, :250])
    plt.legend([f"Activity: {y['activity_id'].iloc[idx]}, "
                f"Subject: {y['subject_id'].iloc[idx]}"])

plt.tight_layout()
plt.show()
```

### Tips for Time Series t-SNE

| Challenge | Solution |
|-----------|----------|
| Very long sequences | Subsample or use summary statistics |
| Multiple sensors | Flatten all channels together |
| Slow computation | Use PCA first to reduce dimensions |
| Class overlap | Try perplexity 5-50, find best |
| Subject variation | Color by subject to see if it dominates |

---

## 12. PCA Interpretation with Survey Data

### Understanding Principal Components

When features have meaningful names, we can interpret what each PC represents:

```python
import pandas as pd
from sklearn.decomposition import PCA

# Survey data example: Computer preferences
# Features: Price, Software, Aesthetics, Brand (1-7 Likert scale)
# Target: OS preference (0=Windows, 1=Mac)

data = pd.read_csv('ComputerQuestionnaire.csv')
OS = data['OS']
del data['OS']  # Remove target for unsupervised PCA

print(f"Features: {data.columns.tolist()}")
# ['Price', 'Software', 'Aesthetics', 'Brand']
```

### Finding Optimal Number of Components

```python
from sklearn.decomposition import PCA

# Test different numbers of components
for n in range(1, 5):
    pca = PCA(n_components=n)
    pca.fit(data)
    total_var = sum(pca.explained_variance_ratio_) * 100
    print(f"{n} components: {total_var:.1f}% variance explained")
    print(f"  Per component: {pca.explained_variance_ratio_}")

# Example output:
# 1 components: 47.8% variance explained
# 2 components: 78.4% variance explained
# 3 components: 94.2% variance explained
# 4 components: 100.0% variance explained
```

### Interpreting Component Composition

```python
pca = PCA(n_components=3)
pca.fit(data)

# Print component equations
for i in range(pca.n_components):
    print(f"PC{i+1} = ", end='')
    terms = []
    for j, col in enumerate(data.columns):
        weight = pca.components_[i, j]
        terms.append(f"{weight:+.2f}×{col}")
    print(' '.join(terms))

# Example output:
# PC1 = -0.58×Price + -0.37×Software + 0.52×Aesthetics + 0.50×Brand
# PC2 = -0.40×Price + 0.76×Software + 0.31×Aesthetics + -0.39×Brand
# PC3 = ...
```

**Interpretation:**
- **PC1**: Aesthetics/Brand vs Price --> "Style vs Value" dimension
- **PC2**: Software preference --> "Functionality" dimension

### Visualize with Target Labels

```python
pca = PCA(n_components=2)
X_pca = pca.fit_transform(data)

plt.figure(figsize=(10, 8))
plt.scatter(X_pca[OS==0, 0], X_pca[OS==0, 1], label='Windows', s=100)
plt.scatter(X_pca[OS==1, 0], X_pca[OS==1, 1], label='Mac', s=100)
plt.xlabel('PC1 (Style vs Value)')
plt.ylabel('PC2 (Functionality)')
plt.legend()
plt.title('Computer Preferences by OS')
```

---

## 13. Summary: Choosing the Right Method

### Decision Tree for Dimensionality Reduction

```
What's your goal?
├── Visualization only?
│   ├── < 1000 samples → t-SNE (perplexity 30)
│   ├── 1000-50000 → UMAP or PaCMAP
│   └── > 50000 → Sample first, then UMAP
│
├── Preprocessing for ML?
│   ├── Linear relationships → PCA
│   ├── Non-linear → UMAP
│   └── Sparse data → TruncatedSVD
│
└── Need to transform new data?
    ├── Yes → PCA or UMAP (has transform())
    └── No → t-SNE is fine
```

### Decision Tree for Clustering

```
What type of data?
├── Geographic (lat/lon)?
│   ├── Uniform density → DBSCAN (Haversine)
│   ├── Varying density → HDBSCAN or Hierarchical DBSCAN
│   └── Need boundaries → Add ConvexHull
│
├── High-dimensional sparse?
│   ├── Apply PCA/SVD first
│   └── Then K-Means or Agglomerative
│
├── Graph/Network?
│   ├── Large + fast → Label Propagation
│   └── Quality → Louvain
│
└── Tabular features?
    ├── Know K → K-Means
    ├── Unknown K → Use Elbow/Silhouette
    └── Need outliers → DBSCAN
```

### Real-World Examples Summary

| Example | Technique | Key Insight |
|---------|-----------|-------------|
| **MNIST** | PCA + t-SNE | PCA first speeds up t-SNE |
| **Iris** | PCA | Component interpretation |
| **MovieLens** | K-Means + PCA | Sparse matrix handling |
| **Knesset** | PCA/t-SNE/UMAP/MDS | Compare methods |
| **US Elections** | PCA + t-SNE | Merge multiple sources |
| **Sports** | t-SNE 2D/3D | Time series flattening |
| **NYC Safety** | Hierarchical DBSCAN | Varying density |
| **Online Retail** | RFM + K-Means | Customer segmentation |
| **Enron/LastFM** | Community Detection | Graph clustering |

---

## Quick Reference

### PCA

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

# Important attributes
print(pca.explained_variance_ratio_)  # Variance per component
print(pca.components_)                 # Eigenvectors
```

### t-SNE

```python
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, perplexity=30, n_iter=300, random_state=42)
X_embedded = tsne.fit_transform(X)

# Note: t-SNE has no transform() method - cannot apply to new data
```

### UMAP

```python
import umap

umap_model = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1)
X_umap = umap_model.fit_transform(X)

# UMAP supports transform() for new data
X_new_umap = umap_model.transform(X_new)
```

### PaCMAP

```python
import pacmap

pacmap_model = pacmap.PaCMAP(n_components=2, n_neighbors=None)
X_pacmap = pacmap_model.fit_transform(X, init='pca')
```

### MDS

```python
from sklearn.manifold import MDS

mds = MDS(n_components=2, metric=True, random_state=42)
X_mds = mds.fit_transform(X)
```

### TruncatedSVD (for Sparse Data)

```python
from sklearn.decomposition import TruncatedSVD

svd = TruncatedSVD(n_components=50, random_state=42)
X_reduced = svd.fit_transform(X_sparse)
```

---

## See Also

**Prerequisites**
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Standardization required before PCA; manual vs automated feature selection
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Explained variance and silhouette scores for evaluating reduced representations

**Related Concepts**
- [Clustering Algorithms](./clustering_algorithms.md) - PCA + K-Means pipeline; t-SNE for visualizing cluster quality
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Visualizing word vectors with t-SNE/UMAP; reducing embedding dimensions

**Advanced Topics**
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Contextual embeddings require different visualization approaches than static embeddings
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Dimensionality reduction for dense retrieval embeddings; visualization of semantic space
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Autoencoders as nonlinear alternative to PCA for learned representations
