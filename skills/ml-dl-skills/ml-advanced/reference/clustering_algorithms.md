# Clustering Algorithms

Unsupervised Learning: DBSCAN, K-Means, Hierarchical Clustering, and Geospatial Analysis.
<!-- Hebrew: Unsupervised Learning: DBSCAN, K-Means, Hierarchical Clustering, ו-Geospatial Analysis. -->

---

## Table of Contents

1. [What is Clustering?](#1-what-is-clustering)
2. [DBSCAN (Density-Based Spatial Clustering)](#2-dbscan-density-based-spatial-clustering)
3. [Geospatial Clustering (Chicago Crime Example)](#3-geospatial-clustering-chicago-crime-example)
4. [DBSCAN Parameter Tuning](#4-dbscan-parameter-tuning)
5. [K-Means Clustering](#5-k-means-clustering)
6. [K-Means vs DBSCAN](#6-k-means-vs-dbscan)
7. [Hierarchical Clustering](#7-hierarchical-clustering)
8. [Clustering Evaluation Metrics](#8-clustering-evaluation-metrics)
9. [High-Dimensional Sparse Data Clustering (MovieLens Example)](#9-high-dimensional-sparse-data-clustering-movielens-example)
10. [Feature Engineering for Cluster Analysis](#10-feature-engineering-for-cluster-analysis)
11. [Comparing Clustering Algorithms](#11-comparing-clustering-algorithms)
12. [PCA Before Clustering (Dimensionality Reduction)](#12-pca-before-clustering-dimensionality-reduction)
13. [Best Practices for Clustering](#13-best-practices-for-clustering)
14. [Community Detection (Graph Clustering)](#14-community-detection-graph-clustering)
15. [Graph Layouts and Visualization](#15-graph-layouts-and-visualization)
16. [RFM Customer Segmentation](#16-rfm-customer-segmentation)
17. [GeoPandas for Spatial Data](#17-geopandas-for-spatial-data)
18. [Density Plots for Geospatial Data](#18-density-plots-for-geospatial-data)
19. [Hierarchical DBSCAN (Two-Stage Clustering)](#19-hierarchical-dbscan-two-stage-clustering)
20. [Quick Reference](#20-quick-reference)

---

## 1. What is Clustering?

### Definition

Clustering is an **unsupervised learning** technique that groups similar data points together without predefined labels.

```
Supervised Learning:     X, y → model → predict y
Unsupervised Learning:   X    → model → discover structure
```

### Applications

| Domain | Application |
|--------|-------------|
| **Marketing** | Customer segmentation |
| **Geography** | Crime hotspots, disease outbreaks |
| **Biology** | Gene expression grouping |
| **Image Processing** | Image segmentation |
| **Anomaly Detection** | Fraud detection (outliers) |
| **Recommendation** | User grouping |

### Types of Clustering

| Type | Method | Description |
|------|--------|-------------|
| **Partitioning** | K-Means, K-Medoids | Divide data into K clusters |
| **Density-based** | DBSCAN, HDBSCAN | Find dense regions |
| **Hierarchical** | Agglomerative, Divisive | Build tree of clusters |
| **Model-based** | Gaussian Mixture | Assume statistical distribution |

---

## 2. DBSCAN (Density-Based Spatial Clustering)

### Concept

DBSCAN finds clusters based on **density** - areas with many nearby points.

```
Key Parameters:
├── ε (epsilon): Maximum distance between neighbors
├── min_samples: Minimum points to form a cluster
└── metric: Distance function (euclidean, haversine, etc.)
```

### Point Types

| Type | Definition | Role |
|------|------------|------|
| **Core Point** | Has ≥ min_samples within ε | Forms cluster center |
| **Border Point** | Within ε of core point, but < min_samples neighbors | Cluster edge |
| **Noise Point** | Not within ε of any core point | Outlier (label = -1) |

### Basic Implementation

```python
from sklearn.cluster import DBSCAN
import numpy as np

# Sample data
X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8], [1, 0.6], [9, 11]])

# DBSCAN clustering
db = DBSCAN(
    eps=3,              # Neighborhood radius
    min_samples=2,      # Min points for core
    metric='euclidean'  # Distance metric
)

labels = db.fit_predict(X)
print("Cluster labels:", labels)
# Output: [0, 0, 1, 1, 0, -1]  (-1 = noise)

# Number of clusters (excluding noise)
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print(f"Found {n_clusters} clusters")

# Noise fraction
noise_mask = labels == -1
noise_fraction = noise_mask.sum() / len(labels)
print(f"Noise: {noise_fraction:.2%}")
```

### DBSCAN Attributes

```python
# After fitting
db.fit(X)

# Core sample indices
core_samples = db.core_sample_indices_
print("Core point indices:", core_samples)

# Components (core samples)
print("Core samples:", db.components_)

# Labels
print("Labels:", db.labels_)
```

---

## 3. Geospatial Clustering (Chicago Crime Example)

### The Problem with Lat/Lon

Latitude and Longitude are not linear in terms of distance:
- 1 degree difference means different distances at different locations on Earth
- Solution: Use **Haversine formula** for great-circle distance

### Haversine Formula

$$
d = 2r \cdot \arcsin\left( \sqrt{ \sin^2\left( \frac{\Delta\phi}{2} \right) + \cos(\phi_1) \cos(\phi_2) \sin^2\left( \frac{\Delta\lambda}{2} \right) } \right)
$$

Where:
- φ₁, φ₂ = latitudes (in radians)
- λ₁, λ₂ = longitudes (in radians)
- r = Earth's radius (approximately 6371 km)

### Full Geospatial Clustering Pipeline

```python
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt

# Load crime data
df = pd.read_csv('crimes.csv')
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Filter recent data
start_date = pd.to_datetime('2025-05-15')
df_subset = df[df['Date'] >= start_date].copy()
df_subset.dropna(subset=['Latitude', 'Longitude'], inplace=True)

print(f"Loaded {df_subset.shape[0]} rows since {start_date.date()}")

# Convert coordinates to radians (required for Haversine)
coords_rad = np.radians(df_subset[['Latitude', 'Longitude']].values)

# DBSCAN parameters
kms_per_radian = 6371.0088  # Earth radius in km
eps_km = 0.4                 # Cluster radius in km
eps = eps_km / kms_per_radian

# Run DBSCAN with Haversine metric
db = DBSCAN(
    eps=eps,
    min_samples=20,
    metric='haversine',
    algorithm='ball_tree'  # Efficient for low dimensions
)

df_subset['cluster'] = db.fit_predict(coords_rad)

# Results
n_clusters = df_subset['cluster'].nunique()
noise_fraction = (df_subset['cluster'] == -1).sum() / len(df_subset)
print(f"Found {n_clusters} clusters. {noise_fraction:.2%} noise.")
```

### Visualizing Clusters with Plotly

```python
import plotly.express as px
import plotly.graph_objects as go

# Scatter map of all points
fig = px.scatter_map(
    df_subset,
    lat='Latitude',
    lon='Longitude',
    size_max=8,
    map_style='open-street-map',
    title='Chicago Crime Events',
    zoom=10,
    height=600
)

fig.update_layout(
    map=dict(
        center=dict(
            lat=df_subset['Latitude'].mean(),
            lon=df_subset['Longitude'].mean()
        )
    )
)
fig.show()

# Colored by cluster (excluding noise)
fig = px.scatter_map(
    df_subset[df_subset['cluster'] != -1],
    lat='Latitude',
    lon='Longitude',
    color='cluster',
    size_max=8,
    map_style='open-street-map',
    title='Chicago Crime Clusters',
    color_discrete_sequence=px.colors.qualitative.Set3,
    zoom=10,
    height=600
)
fig.show()
```

### Drawing Cluster Boundaries (Convex Hull)

```python
from scipy.spatial import ConvexHull

hull_traces = []

for cluster_id in df_subset['cluster'].unique():
    if cluster_id == -1:
        continue  # Skip noise

    cluster_points = df_subset[df_subset['cluster'] == cluster_id][
        ['Latitude', 'Longitude']
    ].values

    if len(cluster_points) < 3:
        continue  # Convex hull needs at least 3 points

    # Compute convex hull
    hull = ConvexHull(cluster_points)
    hull_points = cluster_points[hull.vertices]

    # Close the polygon
    lats = list(hull_points[:, 0]) + [hull_points[0, 0]]
    lons = list(hull_points[:, 1]) + [hull_points[0, 1]]

    hull_traces.append(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode='lines',
            line=dict(width=2),
            name=f'Cluster {cluster_id}',
            showlegend=True,
            marker=dict(opacity=0.5)
        )
    )

fig.add_traces(hull_traces)
fig.show()
```

### Cluster Analysis (Prominent Features)

```python
# Compute overall crime type frequencies
overall_freq = df['Primary Type'].value_counts(normalize=True)

# Get top 20 most frequent crime types
top20_types = overall_freq.head(20).index

# Compute cluster-wise prominence
cluster_prominence = {}

for cluster_id in sorted(df_subset['cluster'].unique()):
    if cluster_id == -1:
        continue  # Skip noise

    cluster_data = df_subset[df_subset['cluster'] == cluster_id]
    cluster_freq = cluster_data['Primary Type'].value_counts(normalize=True)

    # Restrict to top 20 types
    cluster_freq_top20 = cluster_freq[cluster_freq.index.isin(top20_types)]
    overall_freq_top20 = overall_freq[top20_types]

    # Prominence = cluster frequency / overall frequency
    prominence = (cluster_freq_top20 / overall_freq_top20).fillna(0)

    if not prominence.empty:
        most_prominent_type = prominence.idxmax()
        cluster_prominence[cluster_id] = {
            'most_prominent_type': most_prominent_type,
            'prominence_score': prominence.max(),
            'cluster_freq': cluster_freq_top20.get(most_prominent_type, 0),
            'overall_freq': overall_freq_top20[most_prominent_type]
        }

# Display results
for cid, info in cluster_prominence.items():
    print(f"Cluster {cid}: {info['most_prominent_type']} "
          f"(Prominence: {info['prominence_score']:.2f}, "
          f"Cluster: {info['cluster_freq']:.2%}, "
          f"Overall: {info['overall_freq']:.2%})")

# Add prominent crime to dataframe
df_subset['prominent_crime'] = df_subset['cluster'].map(
    lambda cid: cluster_prominence.get(cid, {}).get('most_prominent_type')
)

# Visualize by prominent crime type
fig = px.scatter_map(
    df_subset[df_subset['cluster'] != -1],
    lat='Latitude',
    lon='Longitude',
    color='prominent_crime',
    size_max=8,
    map_style='open-street-map',
    title='Crime Clusters by Prominent Type',
    color_discrete_sequence=px.colors.qualitative.Set3,
    zoom=10,
    height=600
)
fig.show()
```

---

## 4. DBSCAN Parameter Tuning

### Tuning Guidelines

| Problem | Solution |
|---------|----------|
| Too many tiny clusters | Increase ε |
| Too much noise | Increase ε, decrease min_samples |
| Clusters too sparse | Decrease min_samples |
| Varying density clusters | Use **HDBSCAN** |

### Finding Optimal Epsilon (Elbow Method)

```python
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

# Compute k-nearest neighbor distances
k = 5  # min_samples - 1
nn = NearestNeighbors(n_neighbors=k)
nn.fit(X)
distances, _ = nn.kneighbors(X)

# Sort distances to k-th neighbor
k_distances = np.sort(distances[:, k-1])

# Plot elbow curve
plt.figure(figsize=(10, 6))
plt.plot(k_distances)
plt.xlabel('Points (sorted)')
plt.ylabel(f'{k}-th Nearest Neighbor Distance')
plt.title('Elbow Method for Epsilon Selection')
plt.axhline(y=0.5, color='r', linestyle='--', label='Potential ε')
plt.legend()
plt.show()
```

### HDBSCAN (Variable Density)

```python
from sklearn.cluster import HDBSCAN

# HDBSCAN - no epsilon needed!
hdb = HDBSCAN(
    min_cluster_size=20,   # Minimum cluster size
    min_samples=5,         # Core point threshold
    metric='haversine',
    algorithm='ball_tree'
)

labels = hdb.fit_predict(coords_rad)

# HDBSCAN provides cluster probabilities
print("Cluster probabilities:", hdb.probabilities_)
print("Outlier scores:", hdb.outlier_scores_)
```

**When to use HDBSCAN:**
- Clusters have different densities
- Don't know optimal ε
- Need outlier scores (soft assignments)

---

## 5. K-Means Clustering

### Concept

K-Means partitions data into K clusters by minimizing within-cluster variance.

```
Algorithm:
1. Initialize K centroids randomly
2. Assign each point to nearest centroid
3. Update centroids to cluster means
4. Repeat 2-3 until convergence
```

### Inertia (Within-Cluster Sum of Squares)

The objective function K-Means minimizes:

$$\text{Inertia} = \sum_{j=1}^{K} \sum_{i \in \text{cluster}_j} \left\| x_i - \bar{x}_j \right\|^2$$

Where:
- $x_i$ = observation vector $i$
- $\bar{x}_j$ = centroid of cluster $j$
- $K$ = number of clusters

### Synthetic Data for Testing

```python
from sklearn.datasets import make_blobs
import numpy as np

# Generate Gaussian blobs for clustering experiments
X, y_true = make_blobs(
    n_samples=800,      # Total samples
    n_features=3,       # Dimensions
    centers=4,          # Number of clusters
    cluster_std=1.0,    # Cluster spread
    random_state=42
)

print(f"Shape: {X.shape}, Labels: {np.unique(y_true)}")
```

### 3D Visualization

```python
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt

# Plot raw data
fig = plt.figure(figsize=(16, 9))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c='gray', s=3)
plt.title('Raw Data')

# Plot with true labels
fig = plt.figure(figsize=(16, 9))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y_true, s=3)
plt.title('True Clusters')
```

### Implementation

```python
from sklearn.cluster import KMeans
import os

# Fix for KMeans memory leak on Windows
os.environ['OMP_NUM_THREADS'] = '4'

# K-Means clustering
kmeans = KMeans(
    n_clusters=4,
    n_init='auto',      # 'auto' or int (number of runs)
    init='k-means++',   # Smart initialization
    max_iter=300,
    random_state=42
)

kmeans.fit(X)

# Results
C = kmeans.cluster_centers_  # Centroids
labels = kmeans.labels_       # Cluster assignments
inertia = kmeans.inertia_     # Within-cluster sum of squares

print(f"Centroids shape: {C.shape}")
print(f"Inertia: {inertia:.2f}")

# Visualize with centroids
fig = plt.figure(figsize=(16, 9))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, s=3)
ax.scatter(C[:, 0], C[:, 1], C[:, 2], marker='*', c='black', s=200)
plt.title('K-Means Clustering with Centroids')
```

### Finding Optimal K (Elbow Method)

```python
n_clusters_range = list(range(2, 50))
inertias = []

for k in n_clusters_range:
    kmeans = KMeans(n_clusters=k, n_init='auto', random_state=42)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)

# Plot elbow curve
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

ax[0].plot(n_clusters_range, inertias, '*:')
ax[0].set_xlabel('Number of Clusters')
ax[0].set_ylabel('Inertia')
ax[0].set_title('Elbow Method')
ax[0].grid()

# Plot derivative (change in inertia) - easier to spot elbow
ax[1].plot(n_clusters_range[:-1], np.diff(inertias), '*:')
ax[1].set_xlabel('Number of Clusters')
ax[1].set_ylabel('Change in Inertia')
ax[1].set_title('Inertia Derivative (Elbow Detection)')
ax[1].grid()

plt.tight_layout()
```

### Confidence Intervals (Multiple Experiments)

K-Means results vary with random initialization. Run multiple experiments:

```python
n_clusters_range = list(range(2, 50))
cluster_means = np.zeros(len(n_clusters_range))
cluster_stds = np.zeros(len(n_clusters_range))

for j, n_clusters in enumerate(n_clusters_range):
    # Run 10 experiments with different seeds
    inertias = []
    for experiment in range(10):
        kmeans = KMeans(
            n_clusters=n_clusters,
            n_init='auto',
            random_state=42 + experiment
        )
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)

    cluster_means[j] = np.mean(inertias)
    cluster_stds[j] = np.std(inertias)

# Plot with error bars
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

ax[0].errorbar(n_clusters_range, cluster_means, yerr=cluster_stds, fmt='*:')
ax[0].set_xlabel('Number of Clusters')
ax[0].set_ylabel('Inertia')
ax[0].set_title('K-Means Quality with Confidence Intervals')
ax[0].grid()

ax[1].plot(n_clusters_range, cluster_stds, '*-')
ax[1].set_xlabel('Number of Clusters')
ax[1].set_ylabel('Inertia Std')
ax[1].set_title('Clustering Variability')
ax[1].grid()
```

### Silhouette Score

**Mathematical Definition:**

$$S = \frac{b - a}{\max(a, b)}$$

Where:
- $a$ = mean distance to observations **in own cluster**
- $b$ = mean distance to observations **in nearest cluster**
- Range: $[-1, +1]$ (higher is better)

**Interpretation:**
| Score | Meaning |
|-------|---------|
| **+1** | Perfect - far from other clusters |
| **0** | On cluster boundary |
| **-1** | Wrong cluster assignment |

```python
from sklearn.metrics import silhouette_score, silhouette_samples

# Overall silhouette score
score = silhouette_score(X, labels)
print(f"Silhouette Score: {score:.3f}")

# Find optimal K using silhouette
silhouettes = []
for k in range(2, 10):
    kmeans = KMeans(n_clusters=k, n_init='auto', random_state=42).fit(X)
    sil = silhouette_score(X, kmeans.labels_)
    silhouettes.append(sil)

plt.figure(figsize=(8, 6))
plt.plot(range(2, 10), silhouettes, '*-')
plt.xlabel('Number of Clusters')
plt.ylabel('Silhouette Score')
plt.title('Optimal K via Silhouette Score')
plt.grid()
```

### Identifying Problematic Points (Per-Sample Silhouette)

```python
from sklearn.metrics import silhouette_samples

# Compute per-sample silhouette scores
sample_scores = silhouette_samples(X, kmeans.labels_)

# Histogram of scores
plt.figure(figsize=(8, 6))
plt.hist(sample_scores, bins=100)
plt.xlabel('Silhouette Score')
plt.ylabel('Number of Samples')
plt.title('Distribution of Per-Sample Silhouette Scores')

# Visualize low-scoring points (potential misassignments)
threshold = 0.4
bad_points = sample_scores < threshold

fig = plt.figure(figsize=(16, 9))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c='gray', s=3)
ax.scatter(X[bad_points, 0], X[bad_points, 1], X[bad_points, 2], c='red', s=6)
plt.title(f'Points with Silhouette < {threshold} ({bad_points.sum()} points)')
```

### Finding Worst 10% Points Per Cluster

```python
# Identify worst-fitting points in each cluster
colors = plt.cm.tab10(np.arange(n_clusters))

fig = plt.figure(figsize=(16, 9))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c='gray', s=3, alpha=0.5)

for c in range(n_clusters):
    # Filter points for this cluster
    cluster_mask = kmeans.labels_ == c
    cluster_scores = sample_scores[cluster_mask]

    # Find 10th percentile threshold
    threshold = np.percentile(cluster_scores, 10)

    # Get worst 10% points
    bad_mask = cluster_scores < threshold
    bad_points = X[cluster_mask][bad_mask]

    ax.scatter(
        bad_points[:, 0], bad_points[:, 1], bad_points[:, 2],
        s=6, color=colors[c],
        label=f'Cluster {c}: {len(bad_points)} pts (< {threshold:.2f})'
    )

plt.title('Worst 10% Points Per Cluster')
plt.legend()
```

---

## 6. K-Means vs DBSCAN

| Aspect | K-Means | DBSCAN |
|--------|---------|--------|
| **Clusters** | Must specify K | Automatic |
| **Shape** | Spherical | Arbitrary |
| **Outliers** | Assigns all points | Identifies noise (-1) |
| **Density** | Assumes equal density | Handles varying density |
| **Scalability** | Very fast | Slower for large data |
| **Use Case** | Customer segmentation | Geospatial, anomaly detection |

### When to Use What

```
Need to specify number of clusters?
├── Yes → K-Means
└── No → DBSCAN / HDBSCAN

Clusters have irregular shapes?
├── Yes → DBSCAN
└── No → K-Means works fine

Need to detect outliers?
├── Yes → DBSCAN (noise = -1)
└── No → Either works

Varying density clusters?
├── Yes → HDBSCAN
└── No → DBSCAN or K-Means
```

---

## 7. Hierarchical Clustering

### Concept

Build a tree (dendrogram) of clusters, then cut at desired level.

```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

# Agglomerative clustering
agg = AgglomerativeClustering(
    n_clusters=3,           # Or use distance_threshold
    linkage='ward',         # ward, complete, average, single
    metric='euclidean'
)

labels = agg.fit_predict(X)

# Dendrogram visualization
Z = linkage(X, method='ward')

plt.figure(figsize=(12, 6))
dendrogram(Z)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.show()
```

### Linkage Methods

| Method | Description | Use Case |
|--------|-------------|----------|
| **Ward** | Minimize variance | Default, balanced clusters |
| **Complete** | Max distance | Compact clusters |
| **Average** | Mean distance | Balanced approach |
| **Single** | Min distance | Chaining effect |

---

## 8. Clustering Evaluation Metrics

### Internal Metrics (No Ground Truth)

```python
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)

# Silhouette Score (-1 to 1, higher = better)
sil = silhouette_score(X, labels)

# Calinski-Harabasz Index (higher = better)
ch = calinski_harabasz_score(X, labels)

# Davies-Bouldin Index (lower = better)
db = davies_bouldin_score(X, labels)

print(f"Silhouette: {sil:.3f}")
print(f"Calinski-Harabasz: {ch:.3f}")
print(f"Davies-Bouldin: {db:.3f}")
```

### External Metrics (With Ground Truth)

```python
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score
)

# Adjusted Rand Index (0 to 1)
ari = adjusted_rand_score(y_true, labels)

# Normalized Mutual Information (0 to 1)
nmi = normalized_mutual_info_score(y_true, labels)

# Homogeneity and Completeness
homo = homogeneity_score(y_true, labels)
comp = completeness_score(y_true, labels)
```

---

## 9. High-Dimensional Sparse Data Clustering (MovieLens Example)

### The Challenge

Collaborative filtering matrices (users x items) are:
- **High-dimensional**: Hundreds/thousands of features (users)
- **Extremely sparse**: Most entries are zero (users don't rate most items)
- **Euclidean distance becomes meaningless** in high dimensions (curse of dimensionality)

### Creating User-Item Rating Matrix

```python
import pandas as pd
import numpy as np

# Load MovieLens data
movies = pd.read_csv('movies.csv', index_col='movieId')
ratings = pd.read_csv('ratings.csv')

# Create pivot table: movies × users
ratings_matrix = ratings.pivot_table(
    index='movieId',
    columns='userId',
    values='rating',
    fill_value=0  # Unrated = 0
)

print(f"Shape: {ratings_matrix.shape}")
# Output: (9742, 610) - 9742 movies, 610 users

# Calculate sparsity
total_elements = ratings_matrix.shape[0] * ratings_matrix.shape[1]
non_zero = (ratings_matrix != 0).sum().sum()
sparsity = 1 - (non_zero / total_elements)
print(f"Sparsity: {sparsity:.2%}")
# Output: ~98% zeros - extremely sparse!
```

### Add Item Popularity

```python
# Compute movie popularity (number of ratings)
movie_popularity = ratings.groupby('movieId').size().reset_index(name='rating_count')
movie_popularity = movie_popularity.sort_values('rating_count', ascending=False)

# Join with movies dataframe
movies = movies.join(movie_popularity.set_index('movieId'), on='movieId')
```

### Basic K-Means Clustering on Sparse Data

```python
from sklearn.cluster import KMeans

# K-Means on raw ratings matrix
number_of_clusters = 20
kmeans = KMeans(
    n_clusters=number_of_clusters,
    random_state=42,
    n_init=10
)
kmeans.fit(ratings_matrix)

# Create cluster assignments
movie_clusters = pd.DataFrame(
    {'cluster': kmeans.labels_},
    index=ratings_matrix.index
)
movie_clusters = movie_clusters.join(
    movies[['title', 'genres', 'rating_count']],
    on='movieId'
)
```

### Analyze Clusters - Top Movies per Cluster

```python
# Print top movies in each cluster
for cluster_id, cluster_movies in movie_clusters.groupby('cluster'):
    print(f'\n{"="*60}')
    print(f'CLUSTER {cluster_id} - {len(cluster_movies)} movies')
    print(f'{"="*60}')

    # Sort by popularity
    top_movies = cluster_movies.sort_values(
        'rating_count', ascending=False
    ).head(10)

    for idx, (movie_id, row) in enumerate(top_movies.iterrows(), 1):
        print(f'{idx:2d}. {row["title"]:<50} | {row["genres"]:<30} | {row["rating_count"]} ratings')
```

---

## 10. Feature Engineering for Cluster Analysis

### Extract Temporal Features

```python
# Extract year from movie titles like "Toy Story (1995)"
movie_clusters['year'] = movie_clusters['title'].str.extract(r'\((\d{4})\)$')
movie_clusters['year'] = pd.to_numeric(movie_clusters['year'], errors='coerce')
```

### Multi-Label Genre Encoding

```python
from sklearn.preprocessing import MultiLabelBinarizer

# Movies have multiple genres: "Action|Adventure|Sci-Fi"
mlb = MultiLabelBinarizer()
genre_matrix = mlb.fit_transform(
    movie_clusters['genres'].str.split('|')
)

print("Available genres:", mlb.classes_)
# ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', ...]

# Create one-hot encoded genre columns
genre_df = pd.DataFrame(
    genre_matrix,
    columns=mlb.classes_,
    index=movie_clusters.index
)

# Merge with main dataframe
movie_clusters = pd.concat([movie_clusters, genre_df], axis=1)
```

### Comprehensive Cluster Characterization

```python
genre_columns = list(mlb.classes_)  # All genre names

cluster_stats = []

for cluster_id in sorted(movie_clusters['cluster'].unique()):
    cluster_movies = movie_clusters[movie_clusters['cluster'] == cluster_id]

    # Basic stats
    num_movies = len(cluster_movies)

    # Year statistics
    year_data = cluster_movies['year'].dropna()
    mean_year = year_data.mean() if len(year_data) > 0 else np.nan
    std_year = year_data.std() if len(year_data) > 0 else np.nan

    # Rating statistics (from original ratings)
    cluster_movie_ids = cluster_movies.index
    cluster_ratings = ratings[ratings['movieId'].isin(cluster_movie_ids)]
    mean_rating = cluster_ratings['rating'].mean()
    std_rating = cluster_ratings['rating'].std()

    # Top 3 genres by frequency
    genre_counts = cluster_movies[genre_columns].sum().sort_values(ascending=False)
    top_3_genres = genre_counts.head(3).index.tolist()

    # Top 10 most popular movies
    top_movies = cluster_movies.sort_values('rating_count', ascending=False).head(10)
    top_movie_titles = top_movies['title'].tolist()

    cluster_stats.append({
        'cluster_id': cluster_id,
        'num_movies': num_movies,
        'mean_year': mean_year,
        'std_year': std_year,
        'mean_rating': mean_rating,
        'std_rating': std_rating,
        'top_3_genres': top_3_genres,
        'top_10_movies': top_movie_titles
    })

# Display results
for stats in cluster_stats:
    print(f"\n{'='*80}")
    print(f"CLUSTER {stats['cluster_id']} - {stats['num_movies']} movies")
    print(f"{'='*80}")
    print(f"Year: {stats['mean_year']:.1f} ± {stats['std_year']:.1f}")
    print(f"Rating: {stats['mean_rating']:.2f} ± {stats['std_rating']:.2f}")
    print(f"Top 3 Genres: {', '.join(stats['top_3_genres'])}")
    print(f"\nTop 10 Most Popular Movies:")
    for i, movie in enumerate(stats['top_10_movies'], 1):
        print(f"  {i:2d}. {movie}")
```

---

## 11. Comparing Clustering Algorithms

### Silhouette Score for Algorithm Comparison

Unlike inertia (K-Means only), Silhouette Score works for **any clustering algorithm**.

```python
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from tqdm import tqdm

# Range of cluster numbers
cluster_range = range(2, 22)  # Need at least 2 clusters for silhouette

kmeans_silhouette_scores = []
agglomerative_silhouette_scores = []

for n_clusters in tqdm(cluster_range, desc='Computing Silhouette Scores'):

    # K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(ratings_matrix)
    kmeans_sil = silhouette_score(ratings_matrix, kmeans_labels)
    kmeans_silhouette_scores.append(kmeans_sil)

    # Agglomerative clustering (Ward linkage)
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    agg_labels = agg.fit_predict(ratings_matrix)
    agg_sil = silhouette_score(ratings_matrix, agg_labels)
    agglomerative_silhouette_scores.append(agg_sil)
```

### Silhouette Score Interpretation

| Score Range | Interpretation |
|-------------|---------------|
| **> 0.7** | Strong cluster structure |
| **0.5 - 0.7** | Reasonable structure |
| **0.25 - 0.5** | Weak structure |
| **< 0.25** | No substantial structure |

### Visualize Algorithm Comparison

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Silhouette Scores
axes[0].plot(cluster_range, kmeans_silhouette_scores, 'bo-', label='K-means')
axes[0].plot(cluster_range, agglomerative_silhouette_scores, 'ro-', label='Agglomerative')
axes[0].axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='Strong (0.7)')
axes[0].axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Reasonable (0.5)')
axes[0].axhline(y=0.25, color='red', linestyle='--', alpha=0.5, label='Weak (0.25)')
axes[0].set_xlabel('Number of Clusters')
axes[0].set_ylabel('Silhouette Score')
axes[0].set_title('K-means vs Agglomerative Clustering')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Difference (positive = K-means better)
diff = np.array(kmeans_silhouette_scores) - np.array(agglomerative_silhouette_scores)
colors = ['green' if d > 0 else 'red' for d in diff]
axes[1].bar(cluster_range, diff, color=colors, alpha=0.7)
axes[1].axhline(y=0, color='black', linestyle='-')
axes[1].set_xlabel('Number of Clusters')
axes[1].set_ylabel('Score Difference')
axes[1].set_title('K-means - Agglomerative\n(Green = K-means Better)')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## 12. PCA Before Clustering (Dimensionality Reduction)

### Why PCA Helps Clustering

```
High-dimensional sparse data problems:
├── Euclidean distance becomes meaningless (curse of dimensionality)
├── Computational cost increases exponentially
├── Noise dominates signal
└── Low silhouette scores

Solution: PCA
├── Reduces dimensions while preserving variance
├── Removes noise (low-variance components)
├── Makes distances meaningful again
└── Dramatically improves clustering quality
```

### Complete PCA + Clustering Pipeline

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster

# Step 1: Analyze original data
print(f"Original shape: {ratings_matrix.shape}")
sparsity = 1 - (ratings_matrix != 0).sum().sum() / ratings_matrix.size
print(f"Sparsity: {sparsity:.2%}")

# Step 2: Standardize data (required for PCA)
scaler = StandardScaler()
ratings_scaled = scaler.fit_transform(ratings_matrix)

# Step 3: Find optimal PCA components
n_components_list = [10, 25, 50, 100, 200]

for n_comp in n_components_list:
    if n_comp < min(ratings_matrix.shape):
        pca = PCA(n_components=n_comp, random_state=42)
        pca.fit(ratings_scaled)
        explained_var = pca.explained_variance_ratio_.sum()
        print(f"PCA {n_comp} components: {explained_var:.2%} variance explained")

# Step 4: Apply PCA with chosen components
best_n_components = 50  # Good balance
pca = PCA(n_components=best_n_components, random_state=42)
ratings_pca = pca.fit_transform(ratings_scaled)

print(f"\nReduced shape: {ratings_pca.shape}")
print(f"Variance explained: {pca.explained_variance_ratio_.sum():.2%}")
```

### Efficient Agglomerative Clustering on PCA Data

```python
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster

# Compute linkage matrix ONCE
print("Computing linkage matrix...")
distances_pca = pdist(ratings_pca, metric='euclidean')
linkage_matrix_pca = linkage(distances_pca, method='ward')

# Now extract any number of clusters efficiently
cluster_range = range(2, 16)
silhouette_scores = []

for n_clusters in tqdm(cluster_range):
    # Extract n_clusters from pre-computed hierarchy
    labels = fcluster(linkage_matrix_pca, n_clusters, criterion='maxclust') - 1
    sil = silhouette_score(ratings_pca, labels)
    silhouette_scores.append(sil)

# Find best
best_n = cluster_range[np.argmax(silhouette_scores)]
print(f"Best: {best_n} clusters (silhouette: {max(silhouette_scores):.4f})")
```

### Compare Original vs PCA Clustering

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: K-means comparison
axes[0].plot(cluster_range, kmeans_silhouette_original, 'b-o', label='Original')
axes[0].plot(cluster_range, kmeans_silhouette_pca, 'r-o', label='PCA')
axes[0].set_title('K-means: Original vs PCA Data')
axes[0].set_xlabel('Number of Clusters')
axes[0].set_ylabel('Silhouette Score')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Improvement bar chart
improvement = max(kmeans_silhouette_pca) - max(kmeans_silhouette_original)
algorithms = ['K-means', 'Agglomerative']
original_scores = [max(kmeans_silhouette_original), max(agg_silhouette_original)]
pca_scores = [max(kmeans_silhouette_pca), max(agg_silhouette_pca)]

x = np.arange(len(algorithms))
width = 0.35
axes[1].bar(x - width/2, original_scores, width, label='Original', alpha=0.7)
axes[1].bar(x + width/2, pca_scores, width, label='PCA', alpha=0.7)
axes[1].set_ylabel('Best Silhouette Score')
axes[1].set_title('Maximum Silhouette Score Comparison')
axes[1].set_xticks(x)
axes[1].set_xticklabels(algorithms)
axes[1].legend()

plt.tight_layout()
plt.show()
```

---

## 13. Best Practices for Clustering

### Workflow Decision Tree

```
Start
├── What type of data?
│   ├── Geographic coordinates → DBSCAN with Haversine
│   ├── High-dimensional dense → PCA first, then K-Means/Agglomerative
│   ├── High-dimensional sparse → PCA first (critical!)
│   └── Low-dimensional dense → K-Means or DBSCAN directly
│
├── Know number of clusters?
│   ├── Yes → K-Means or Agglomerative
│   └── No → DBSCAN/HDBSCAN or use Elbow/Silhouette
│
├── Need to detect outliers?
│   ├── Yes → DBSCAN (noise = -1)
│   └── No → Any algorithm works
│
└── Varying density clusters?
    ├── Yes → HDBSCAN
    └── No → K-Means or DBSCAN
```

### Common Pitfalls and Solutions

| Problem | Symptom | Solution |
|---------|---------|----------|
| Curse of dimensionality | Low silhouette scores | Apply PCA first |
| Sparse matrix issues | Clustering doesn't converge | Use TruncatedSVD instead of PCA |
| Memory issues | OOM errors | Use MiniBatchKMeans |
| Unbalanced clusters | One giant cluster | Check for scaling issues |
| Poor reproducibility | Different results each run | Set `random_state` |

### Scaling Tips

```python
# For large datasets (>100K samples)
from sklearn.cluster import MiniBatchKMeans

mbk = MiniBatchKMeans(
    n_clusters=10,
    batch_size=1024,
    random_state=42
)
labels = mbk.fit_predict(X)

# For sparse matrices - use TruncatedSVD instead of PCA
from sklearn.decomposition import TruncatedSVD

svd = TruncatedSVD(n_components=50, random_state=42)
X_reduced = svd.fit_transform(X_sparse)
```

### Windows-Specific Fix

```python
import os
# Fix for KMeans memory leak warning on Windows
os.environ['OMP_NUM_THREADS'] = '1'
```

---

## 14. Community Detection (Graph Clustering)

### Concept

Community detection finds groups of **densely connected nodes** in graphs/networks.
Different from regular clustering - uses **graph structure**, not feature vectors.

```
Regular Clustering:  X (features) → clusters
Community Detection: G (graph)   → communities
```

### NetworkX Basics

```python
import networkx as nx
import numpy as np

# Create graph from edge list
edges = np.loadtxt('edges.csv', skiprows=1, delimiter=',', dtype=int)
G = nx.from_edgelist(edges)

print(f"Nodes: {G.number_of_nodes()}")
print(f"Edges: {G.number_of_edges()}")

# Visualize
nx.draw_networkx(G, with_labels=True, node_size=300)
```

### Karate Club Example

Classic social network dataset for community detection:

```python
# Load built-in Karate Club graph
G = nx.karate_club_graph()

# 34 members, 2 communities (Mr. Hi vs Officer)
nx.draw_networkx(G, with_labels=True)
```

### Label Propagation Algorithm

Fast, simple algorithm where labels "spread" through the network:

```python
# Detect communities using Label Propagation
communities = nx.algorithms.community.label_propagation.asyn_lpa_communities(G)

# Convert to list of sets
node_groups = [community for community in communities]

print(f"Found {len(node_groups)} communities")
for i, group in enumerate(node_groups):
    print(f"Community {i}: {len(group)} nodes")
```

### Louvain Algorithm

More sophisticated, optimizes **modularity**:

```python
# Louvain community detection
communities = nx.algorithms.community.louvain.louvain_communities(G)
node_groups = [community for community in communities]

print(f"Found {len(node_groups)} communities")
```

### Modularity Score

Measures quality of community structure (higher = better):

```python
# Compute modularity
modularity = nx.community.modularity(G, node_groups)
print(f"Modularity: {modularity:.4f}")

# Interpretation:
# 0.0 - 0.3: Weak community structure
# 0.3 - 0.5: Moderate community structure
# 0.5 - 0.7: Strong community structure
# > 0.7: Very strong community structure
```

### Visualize Communities

```python
def visualize_communities(G, node_groups):
    """
    Draw graph with nodes colored by community.
    """
    # Create color map
    node_colors = [0] * G.number_of_nodes()

    for group_idx, group in enumerate(node_groups):
        for node in group:
            node_colors[node] = group_idx

    # Draw
    fig, ax = plt.subplots(figsize=(12, 12))
    nx.draw_networkx(
        G,
        with_labels=False,
        node_size=50,
        node_color=node_colors,
        cmap='tab20',
        ax=ax
    )
    plt.title(f'{len(node_groups)} Communities Detected')
    plt.show()

visualize_communities(G, node_groups)
```

### Filtering Low-Degree Nodes

For large networks, remove weakly connected nodes first:

```python
def filter_low_degree_nodes(G, min_degree=15):
    """
    Iteratively remove nodes with degree < min_degree.
    """
    while True:
        low_degree_nodes = [v for v, d in G.degree() if d < min_degree]

        if len(low_degree_nodes) == 0:
            break

        print(f"Removing {len(low_degree_nodes)} nodes with degree < {min_degree}")
        G.remove_nodes_from(low_degree_nodes)

    # Relabel nodes to consecutive integers
    G = nx.relabel.convert_node_labels_to_integers(G, first_label=0)

    return G

# Usage
G_filtered = filter_low_degree_nodes(G, min_degree=15)
print(f"Remaining nodes: {G_filtered.number_of_nodes()}")
```

### Community Size Distribution

```python
# Get community sizes
sizes = [len(group) for group in node_groups]

# Log-scale histogram for power-law distributions
bins = np.unique(np.round(np.logspace(0, np.log10(max(sizes)))))
hist, bin_edges = np.histogram(sizes, bins)

plt.figure(figsize=(10, 6))
plt.loglog(bin_edges[:-1], hist, '*:')
plt.xlabel('Community Size')
plt.ylabel('Count')
plt.title('Community Size Distribution')
plt.grid(True)
```

### Complete Community Detection Pipeline

```python
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load graph
edges = np.loadtxt('edges.csv', skiprows=1, delimiter=',', dtype=int)
G = nx.from_edgelist(edges)
print(f"Original: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Step 2: Filter low-degree nodes (optional, for large graphs)
min_degree = 15
while True:
    low_degree = [v for v, d in G.degree() if d < min_degree]
    if not low_degree:
        break
    G.remove_nodes_from(low_degree)
G = nx.relabel.convert_node_labels_to_integers(G)
print(f"Filtered: {G.number_of_nodes()} nodes")

# Step 3: Detect communities (try both methods)
# Method 1: Label Propagation (fast)
lpa_communities = list(nx.community.label_propagation.asyn_lpa_communities(G))
lpa_modularity = nx.community.modularity(G, lpa_communities)
print(f"Label Propagation: {len(lpa_communities)} communities, modularity={lpa_modularity:.4f}")

# Method 2: Louvain (better quality)
louvain_communities = list(nx.community.louvain.louvain_communities(G))
louvain_modularity = nx.community.modularity(G, louvain_communities)
print(f"Louvain: {len(louvain_communities)} communities, modularity={louvain_modularity:.4f}")

# Step 4: Use method with higher modularity
best_communities = louvain_communities if louvain_modularity > lpa_modularity else lpa_communities

# Step 5: Visualize
node_colors = [0] * G.number_of_nodes()
for idx, community in enumerate(best_communities):
    for node in community:
        node_colors[node] = idx

fig, ax = plt.subplots(figsize=(12, 12))
nx.draw_networkx(G, node_size=10, node_color=node_colors, cmap='tab20',
                 with_labels=False, ax=ax)
plt.title(f'Best: {len(best_communities)} communities (modularity={max(lpa_modularity, louvain_modularity):.4f})')
```

### Community Detection Algorithms Comparison

| Algorithm | Speed | Quality | Use Case |
|-----------|-------|---------|----------|
| **Label Propagation** | Very fast | Medium | Large networks, quick exploration |
| **Louvain** | Fast | High | Default choice, good balance |
| **Girvan-Newman** | Very slow | High | Small networks, hierarchical |
| **Spectral** | Medium | High | When you need k communities |

### When to Use Community Detection vs Clustering

```
Data is a graph/network (nodes + edges)?
├── Yes → Community Detection (NetworkX)
│   ├── Fast + large → Label Propagation
│   └── Quality matters → Louvain
└── No (feature vectors)?
    └── Regular Clustering (K-Means, DBSCAN, etc.)
```

---

## 15. Graph Layouts and Visualization

### Layout Algorithms

```python
import networkx as nx
import matplotlib.pyplot as plt

# Load graph from edge list
edges_df = pd.read_csv('edges.mtx', sep=' ', header=None,
                       names=['source', 'target'], skiprows=2)
G = nx.from_pandas_edgelist(edges_df, 'source', 'target')

# Different layout algorithms
layouts = {
    'spring': nx.spring_layout(G, scale=100, k=6, seed=42, iterations=1000),
    'kamada_kawai': nx.kamada_kawai_layout(G),
    'circular': nx.circular_layout(G),
    'random': nx.random_layout(G, seed=42)
}

# Visualize with chosen layout
fig, ax = plt.subplots(figsize=(10, 6))
nx.draw(G, pos=layouts['kamada_kawai'],
        with_labels=False,
        node_color='skyblue',
        edge_color='gray',
        node_size=100)
plt.title('Kamada-Kawai Layout')
```

### Layout Comparison

| Layout | Description | Use Case |
|--------|-------------|----------|
| **spring_layout** | Force-directed (nodes repel, edges attract) | General purpose |
| **kamada_kawai** | Minimizes energy based on graph distance | Small-medium graphs |
| **circular** | Nodes on a circle | Show overall connectivity |
| **spectral** | Uses eigenvectors of Laplacian | Reveal clusters |

### Filtering and Subgraph Extraction

```python
# Detect communities
communities = list(nx.community.label_propagation_communities(G))

# Filter to keep only large communities (>7 nodes)
large_communities = [c for c in communities if len(c) > 7]
nodes_to_keep = [node for community in large_communities for node in community]

# Create subgraph
G_filtered = G.subgraph(nodes_to_keep)

# Assign colors by community
community_colors = {}
for i, community in enumerate(large_communities):
    for node in community:
        community_colors[node] = i

colors = [community_colors[node] for node in G_filtered.nodes()]

# Visualize
fig, ax = plt.subplots(figsize=(12, 8))
pos = nx.spring_layout(G_filtered, scale=10, k=4, seed=42, iterations=1000)
nx.draw(G_filtered, pos=pos, node_color=colors, edge_color='gray',
        node_size=100, cmap=plt.cm.tab20, with_labels=False)
plt.title(f'{len(large_communities)} Large Communities')
```

---

## 16. RFM Customer Segmentation

### What is RFM?

RFM (Recency, Frequency, Monetary) is a classic customer segmentation technique:

| Metric | Definition | Business Meaning |
|--------|------------|------------------|
| **Recency** | Days since last purchase | How recently did they buy? |
| **Frequency** | Number of purchases | How often do they buy? |
| **Monetary** | Total spend | How much do they spend? |

### Data Preparation

```python
import pandas as pd
import numpy as np

# Load retail data
df = pd.read_excel('Online Retail.xlsx', engine='openpyxl')

# Clean data
df.dropna(subset=['CustomerID'], inplace=True)
df['CustomerID'] = df['CustomerID'].astype(int)
df = df[df['Quantity'] > 0]  # Remove returns

# Calculate total price per line
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# Parse dates
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
```

### Calculate RFM Metrics

```python
# Reference date (day after last transaction)
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

# Aggregate by customer
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,  # Recency
    'InvoiceNo': 'nunique',                                   # Frequency
    'TotalPrice': 'sum'                                       # Monetary
}).rename(columns={
    'InvoiceDate': 'Recency',
    'InvoiceNo': 'Frequency',
    'TotalPrice': 'Monetary'
})

print(rfm.head())
#              Recency  Frequency  Monetary
# CustomerID
# 12346              326         1     77183.60
# 12347               2        182      4310.00
# 12348               75        31      1797.24
```

### Normalize and Cluster

```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Standardize features
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# K-Means clustering
kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
```

### Log Transformation for Skewed Data

RFM data is often highly skewed (few big spenders, many small ones):

```python
# Apply log transformation
rfm_log = rfm[['Recency', 'Frequency', 'Monetary']].copy()
rfm_log['Recency'] = np.log1p(rfm_log['Recency'])
rfm_log['Frequency'] = np.log1p(rfm_log['Frequency'])
rfm_log['Monetary'] = np.log1p(rfm_log['Monetary'])

# Cluster on log-transformed data (often better results)
kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
rfm_log['Cluster'] = kmeans.fit_predict(rfm_log)
```

### 3D Visualization

```python
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(
    rfm['Recency'],
    rfm['Frequency'],
    rfm['Monetary'],
    c=rfm['Cluster'],
    cmap='tab10',
    s=40
)

ax.set_xlabel('Recency (days)')
ax.set_ylabel('Frequency (orders)')
ax.set_zlabel('Monetary ($)')
ax.set_title('RFM Customer Segments')

legend = ax.legend(*scatter.legend_elements(), title='Cluster')
ax.add_artist(legend)
```

### Interpreting RFM Segments

| Cluster | R | F | M | Customer Type | Action |
|---------|---|---|---|---------------|--------|
| 0 | Low | High | High | **Champions** | Reward them, upsell |
| 1 | High | Low | Low | **At Risk** | Win-back campaigns |
| 2 | Low | Low | Low | **New Customers** | Onboarding, first offer |
| 3 | Medium | Medium | Medium | **Potential Loyalists** | Loyalty program |

### Complete RFM Pipeline

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Step 1: Load and clean
df = pd.read_excel('Online Retail.xlsx', engine='openpyxl')
df.dropna(subset=['CustomerID'], inplace=True)
df['CustomerID'] = df['CustomerID'].astype(int)
df = df[df['Quantity'] > 0]
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# Step 2: Calculate RFM
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalPrice': 'sum'
}).rename(columns={
    'InvoiceDate': 'Recency',
    'InvoiceNo': 'Frequency',
    'TotalPrice': 'Monetary'
})

# Step 3: Log transform (for skewed data)
rfm_log = np.log1p(rfm)

# Step 4: Standardize
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

# Step 5: Find optimal K
inertias = []
for k in range(2, 10):
    km = KMeans(n_clusters=k, random_state=42, n_init='auto')
    km.fit(rfm_scaled)
    inertias.append(km.inertia_)

plt.plot(range(2, 10), inertias, 'o-')
plt.xlabel('K')
plt.ylabel('Inertia')
plt.title('Elbow Method')

# Step 6: Final clustering
best_k = 4
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init='auto')
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Step 7: Analyze segments
print(rfm.groupby('Cluster').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': ['mean', 'count']
}))
```

---

## 17. GeoPandas for Spatial Data

### Installation

```bash
pip install geopandas shapely
```

### Loading Shapefiles and GeoJSON

```python
import geopandas as gpd

# Load from URL (NYC boroughs)
NYC_shapefile_url = 'https://data.cityofnewyork.us/resource/9nt8-h7nd.geojson'
boroughs = gpd.read_file(NYC_shapefile_url)

# Plot boundaries
ax = boroughs.plot(
    linewidth=0.5,
    color='white',
    edgecolor='black',
    figsize=(15, 10)
)
```

### Creating GeoDataFrame from Coordinates

```python
from shapely.geometry import Point

# Filter data
coords_filter = df['number_of_pedestrians_injured'] > 0
coords = df.loc[coords_filter, ['longitude', 'latitude']]

# Create Point geometries
geometry = [Point(xy) for xy in zip(coords['longitude'], coords['latitude'])]

# Create GeoDataFrame
gdf = gpd.GeoDataFrame(
    df.loc[coords_filter],
    geometry=geometry,
    crs="EPSG:4326"  # WGS 84 - standard GPS coordinates
)
```

### Plotting Points on Map

```python
fig, ax = plt.subplots(figsize=(15, 10))

# Plot base map (borough boundaries)
boroughs.plot(ax=ax, color='white', edgecolor='black')

# Plot points on top
gdf.plot(
    ax=ax,
    markersize=25,
    alpha=0.8,
    edgecolor='darkred',
    color='red'
)

ax.set_title('Pedestrian Injuries in NYC')
```

### Bounding Box Filter

```python
# NYC bounding box
nyc_lat_min, nyc_lat_max = 40.4774, 40.9176
nyc_lon_min, nyc_lon_max = -74.2591, -73.7004

# Filter to NYC bounds
df_nyc = df[
    (df['latitude'] >= nyc_lat_min) &
    (df['latitude'] <= nyc_lat_max) &
    (df['longitude'] >= nyc_lon_min) &
    (df['longitude'] <= nyc_lon_max)
]
```

---

## 18. Density Plots for Geospatial Data

### KDE (Kernel Density Estimation) on Maps

```python
import seaborn as sns
import geopandas as gpd

fig, ax = plt.subplots(figsize=(15, 10))

# Plot base map
boroughs.plot(ax=ax, color='white', edgecolor='black')

# Density plot overlay
sns.kdeplot(
    data=gdf,
    x='longitude',
    y='latitude',
    fill=True,
    cmap='Reds',
    alpha=0.6,
    bw_adjust=0.4,  # Bandwidth adjustment (lower = more detail)
    ax=ax
)

ax.set_title('Pedestrian Fatality Density in NYC')
```

### When to Use Density vs Scatter

| Data Size | Visualization |
|-----------|---------------|
| < 1,000 points | Scatter plot |
| 1,000 - 10,000 | Scatter with transparency |
| > 10,000 | Density plot (KDE) |

---

## 19. Hierarchical DBSCAN (Two-Stage Clustering)

### The Problem with Varying Density

Standard DBSCAN with one epsilon struggles when:
- Urban areas have very dense points
- Suburban areas have sparse points
- One giant cluster absorbs most points

### Solution: Two-Stage DBSCAN

```python
from sklearn.cluster import DBSCAN
import numpy as np

# Stage 1: Initial DBSCAN with larger epsilon
coords = df[['longitude', 'latitude']].values
coords_rad = np.radians(coords)

earth_radius = 6371000  # meters
cluster_size_meters = 350
eps = cluster_size_meters / earth_radius

db1 = DBSCAN(eps=eps, min_samples=100, metric='haversine')
labels1 = db1.fit_predict(coords_rad)

print(f"Stage 1: {len(set(labels1)) - 1} clusters")
print(f"Largest cluster: {np.max(np.bincount(labels1[labels1 != -1]))} points")

# Stage 2: Re-cluster the largest cluster with smaller epsilon
largest_cluster_id = np.argmax(np.bincount(labels1[labels1 != -1]))
largest_mask = labels1 == largest_cluster_id
largest_coords = coords_rad[largest_mask]

# Smaller epsilon for denser area
cluster_size_meters_2 = 200
eps_2 = cluster_size_meters_2 / earth_radius

db2 = DBSCAN(eps=eps_2, min_samples=100, metric='haversine')
labels2 = db2.fit_predict(largest_coords)

print(f"Stage 2: {len(set(labels2)) - 1} sub-clusters in largest cluster")
```

### Visualizing Two-Stage Results

```python
fig, ax = plt.subplots(figsize=(15, 10))
boroughs.plot(ax=ax, color='white', edgecolor='black')

# Plot other clusters (from Stage 1)
other_mask = (labels1 != -1) & (labels1 != largest_cluster_id)
ax.scatter(
    coords[other_mask, 0],
    coords[other_mask, 1],
    c=labels1[other_mask],
    cmap='tab20',
    s=20,
    alpha=0.7,
    label='Stage 1 clusters'
)

# Plot sub-clusters (from Stage 2)
sub_clustered = labels2 != -1
ax.scatter(
    coords[largest_mask][sub_clustered, 0],
    coords[largest_mask][sub_clustered, 1],
    c=labels2[sub_clustered],
    cmap='viridis',
    s=20,
    alpha=0.7,
    marker='d',
    edgecolors='red',
    label='Stage 2 sub-clusters'
)

ax.legend()
ax.set_title('Hierarchical DBSCAN: 2-Stage Clustering')
```

### Complete NYC Pedestrian Safety Pipeline

```python
import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt

# Load data
df = pd.read_parquet('crashes.parquet')
df = df[~df['longitude'].isna() & ~df['latitude'].isna()]

# Filter to NYC bounds
nyc_bounds = {
    'lat': (40.4774, 40.9176),
    'lon': (-74.2591, -73.7004)
}
df = df[
    (df['latitude'].between(*nyc_bounds['lat'])) &
    (df['longitude'].between(*nyc_bounds['lon']))
]

# Filter to injuries only
injury_mask = df['number_of_pedestrians_injured'] > 0
coords = df.loc[injury_mask, ['longitude', 'latitude']].values
coords_rad = np.radians(coords)

# Stage 1 DBSCAN
earth_radius = 6371000
eps1 = 350 / earth_radius
db1 = DBSCAN(eps=eps1, min_samples=100, metric='haversine')
labels1 = db1.fit_predict(coords_rad)

# Stage 2 on largest cluster
largest_id = np.argmax(np.bincount(labels1[labels1 != -1]))
largest_mask = labels1 == largest_id

eps2 = 200 / earth_radius
db2 = DBSCAN(eps=eps2, min_samples=100, metric='haversine')
labels2 = db2.fit_predict(coords_rad[largest_mask])

# Create GeoDataFrame
geometry = [Point(xy) for xy in coords]
gdf = gpd.GeoDataFrame(df.loc[injury_mask].copy(), geometry=geometry, crs="EPSG:4326")
gdf['cluster'] = labels1
gdf.loc[largest_mask, 'sub_cluster'] = labels2

# Load NYC boundaries
boroughs = gpd.read_file('https://data.cityofnewyork.us/resource/9nt8-h7nd.geojson')

# Plot with ConvexHull boundaries
fig, ax = plt.subplots(figsize=(15, 10))
boroughs.plot(ax=ax, color='white', edgecolor='black')

# Draw cluster boundaries
for cluster_id in gdf['cluster'].unique():
    if cluster_id == -1:
        continue
    cluster_points = gdf[gdf['cluster'] == cluster_id][['longitude', 'latitude']].values
    if len(cluster_points) >= 3:
        try:
            hull = ConvexHull(cluster_points)
            hull_points = cluster_points[hull.vertices]
            hull_closed = np.vstack([hull_points, hull_points[0]])
            ax.plot(hull_closed[:, 0], hull_closed[:, 1], linewidth=2, alpha=0.8)
        except:
            pass

# Plot sample points
sample = gdf[gdf['cluster'] != -1].groupby('cluster').apply(
    lambda x: x.sample(n=min(100, len(x)), random_state=42)
).reset_index(drop=True)

ax.scatter(sample['longitude'], sample['latitude'],
           c=sample['cluster'], cmap='tab20', s=10, alpha=0.5)

ax.set_title('NYC Pedestrian Injury Hotspots (Hierarchical DBSCAN)')
plt.tight_layout()
```

### When to Use Hierarchical DBSCAN

| Scenario | Approach |
|----------|----------|
| Uniform density | Standard DBSCAN |
| Varying density (known) | HDBSCAN |
| Very large dense cluster | Hierarchical DBSCAN |
| Need interpretable sub-regions | Hierarchical DBSCAN |

---

## 20. Quick Reference

### DBSCAN

```python
from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.5, min_samples=5, metric='euclidean')
labels = db.fit_predict(X)

# Noise points have label -1
noise_mask = labels == -1
```

### Geospatial DBSCAN

```python
# Convert to radians
coords_rad = np.radians(df[['Latitude', 'Longitude']].values)

# Epsilon in km → radians
kms_per_radian = 6371.0088
eps = eps_km / kms_per_radian

db = DBSCAN(eps=eps, min_samples=20, metric='haversine', algorithm='ball_tree')
labels = db.fit_predict(coords_rad)
```

### K-Means

```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
labels = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_
```

### HDBSCAN

```python
from sklearn.cluster import HDBSCAN

hdb = HDBSCAN(min_cluster_size=20, min_samples=5)
labels = hdb.fit_predict(X)
```

### Hierarchical

```python
from sklearn.cluster import AgglomerativeClustering

agg = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels = agg.fit_predict(X)
```

### Evaluation

```python
from sklearn.metrics import silhouette_score, calinski_harabasz_score

sil = silhouette_score(X, labels)  # -1 to 1, higher better
ch = calinski_harabasz_score(X, labels)  # higher better
```

---

## See Also

**Prerequisites**
- [Classification Basics](../../ml-fundamentals/reference/classification_basics.md) - Supervised vs unsupervised classification; clustering is unsupervised classification without labels
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Scaling and normalization critical for distance-based clustering (K-Means, DBSCAN)

**Related Concepts**
- [Dimensionality Reduction](./dimensionality_reduction.md) - PCA before K-Means reduces curse of dimensionality; t-SNE/UMAP for visualizing clusters
- [Geospatial Analysis](./geospatial_analysis.md) - DBSCAN with Haversine metric for geographic clustering
- [Ensemble Methods](./ensemble_methods.md) - KNN distance metrics shared between clustering and KNN classification

**Advanced Topics**
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Clustering word vectors to find semantic groups; cosine distance for text clustering
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Clustering document embeddings for semantic grouping in RAG systems
