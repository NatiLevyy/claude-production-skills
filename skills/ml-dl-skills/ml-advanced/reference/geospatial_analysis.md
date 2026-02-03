# Geospatial Analysis Reference

> Complete guide to geospatial analysis for machine learning.

## Table of Contents
1. [Geospatial Fundamentals](#geospatial-fundamentals)
2. [Distance Calculations](#distance-calculations)
3. [Geometric Operations](#geometric-operations)
4. [Spatial Analysis](#spatial-analysis)
5. [Visualization](#visualization)
6. [ML with Geospatial Data](#ml-with-geospatial-data)

---

## Geospatial Fundamentals

### Coordinate Systems

```
Latitude and Longitude:
- Latitude: -90° to +90° (North-South)
- Longitude: -180° to +180° (East-West)
- Example: Jerusalem = (31.7683° N, 35.2137° E)

Common Coordinate Reference Systems (CRS):
- WGS 84 (EPSG:4326): GPS standard, lat/lon
- Web Mercator (EPSG:3857): Google Maps, OpenStreetMap
- UTM: Meters-based, zone-specific

Important:
- Always know your CRS
- Transform before calculating distances
- Lat/Lon order varies by library!
```

### Python Geospatial Libraries

```python
# Core libraries
import geopandas as gpd        # Spatial DataFrames
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union
import folium                   # Interactive maps
from geopy.distance import geodesic  # Distance calculations
import pyproj                   # Coordinate transformations

# Optional
import rasterio                # Raster data (images, elevation)
import osmnx                   # OpenStreetMap data
from sklearn.cluster import DBSCAN  # Spatial clustering
```

---

## Distance Calculations

### Haversine Formula

```python
import numpy as np

def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate great-circle distance between two points on Earth

    Returns distance in kilometers
    """
    R = 6371  # Earth's radius in km

    # Convert to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))

    return R * c

# Example
tel_aviv = (32.0853, 34.7818)
jerusalem = (31.7683, 35.2137)
distance = haversine(*tel_aviv, *jerusalem)
print(f"Distance: {distance:.2f} km")  # ~54 km
```

### Using Geopy

```python
from geopy.distance import geodesic, great_circle

# Geodesic distance (more accurate, accounts for Earth's ellipsoid)
point1 = (32.0853, 34.7818)  # Tel Aviv (lat, lon)
point2 = (31.7683, 35.2137)  # Jerusalem

distance = geodesic(point1, point2).kilometers
print(f"Geodesic distance: {distance:.2f} km")

# Great circle distance (spherical approximation, faster)
distance = great_circle(point1, point2).kilometers

# Other units
geodesic(point1, point2).miles
geodesic(point1, point2).meters
```

### Vectorized Distance Matrix

```python
from scipy.spatial.distance import cdist
import numpy as np

def haversine_matrix(coords1, coords2):
    """
    Calculate distance matrix between two sets of coordinates

    coords: array of (lat, lon) pairs
    Returns: distance matrix in km
    """
    R = 6371

    # Convert to radians
    coords1 = np.radians(coords1)
    coords2 = np.radians(coords2)

    # Reshape for broadcasting
    lat1 = coords1[:, 0:1]
    lon1 = coords1[:, 1:2]
    lat2 = coords2[:, 0:1].T
    lon2 = coords2[:, 1:2].T

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))

    return R * c

# Example
cities = np.array([
    [32.0853, 34.7818],  # Tel Aviv
    [31.7683, 35.2137],  # Jerusalem
    [32.7940, 34.9896],  # Haifa
])

distances = haversine_matrix(cities, cities)
print(distances)
```

---

## Geometric Operations

### Creating Geometries

```python
from shapely.geometry import Point, Polygon, LineString, MultiPoint

# Points
point = Point(34.7818, 32.0853)  # (lon, lat) for Shapely!

# Polygons
polygon = Polygon([
    (34.7, 32.0),
    (34.9, 32.0),
    (34.9, 32.2),
    (34.7, 32.2),
    (34.7, 32.0)  # Close the polygon
])

# LineStrings
line = LineString([(34.7, 32.0), (34.8, 32.1), (34.9, 32.0)])

# Check relationships
print(polygon.contains(point))  # Is point inside polygon?
print(polygon.area)  # Area in square degrees (not useful!)
print(line.length)   # Length in degrees (not useful!)
```

### Convex Hull

```python
from shapely.geometry import MultiPoint
from shapely.ops import unary_union
import geopandas as gpd

# Create convex hull from points
points = MultiPoint([
    (34.7, 32.0),
    (34.9, 32.1),
    (34.8, 32.2),
    (34.6, 32.1),
    (34.85, 32.05)
])

hull = points.convex_hull
print(f"Hull type: {hull.geom_type}")  # Polygon
print(f"Hull area: {hull.area}")

# With GeoDataFrame
gdf = gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in points.geoms])
convex_hull = gdf.unary_union.convex_hull
```

### Buffering and Spatial Operations

```python
# Buffer (create area around geometry)
point = Point(34.7818, 32.0853)
buffer = point.buffer(0.01)  # 0.01 degrees ~ 1km

# Union (combine geometries)
poly1 = Point(0, 0).buffer(1)
poly2 = Point(1, 0).buffer(1)
union = poly1.union(poly2)

# Intersection
intersection = poly1.intersection(poly2)

# Difference
difference = poly1.difference(poly2)

# Check containment
print(poly1.contains(Point(0.5, 0)))  # True
print(poly1.intersects(poly2))  # True
```

### GeoDataFrame Operations

```python
import geopandas as gpd
import pandas as pd

# Create GeoDataFrame
data = {
    'name': ['Tel Aviv', 'Jerusalem', 'Haifa'],
    'population': [460000, 950000, 280000],
    'lat': [32.0853, 31.7683, 32.7940],
    'lon': [34.7818, 35.2137, 34.9896]
}

df = pd.DataFrame(data)
geometry = [Point(lon, lat) for lon, lat in zip(df.lon, df.lat)]
gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

# Spatial operations
gdf_buffered = gdf.copy()
gdf_buffered['geometry'] = gdf.buffer(0.1)

# Spatial join
gdf1.sjoin(gdf2, how='inner', predicate='within')

# Dissolve (aggregate by attribute)
gdf.dissolve(by='region')
```

---

## Spatial Analysis

### K-Nearest Neighbors

```python
from sklearn.neighbors import BallTree
import numpy as np

def find_nearest_locations(query_coords, all_coords, k=5):
    """
    Find k nearest locations using BallTree for efficiency
    """
    # Convert to radians for haversine metric
    all_coords_rad = np.radians(all_coords)
    query_coords_rad = np.radians(query_coords)

    tree = BallTree(all_coords_rad, metric='haversine')

    # Query
    distances, indices = tree.query(query_coords_rad, k=k)

    # Convert distances to km (haversine returns radians)
    distances_km = distances * 6371

    return distances_km, indices

# Example
all_locations = np.array([[32.0853, 34.7818], [31.7683, 35.2137], [32.7940, 34.9896]])
query = np.array([[32.0, 34.8]])

distances, indices = find_nearest_locations(query, all_locations, k=2)
print(f"Nearest indices: {indices}")
print(f"Distances (km): {distances}")
```

### DBSCAN Spatial Clustering

```python
from sklearn.cluster import DBSCAN
import numpy as np

def spatial_clustering(coords, eps_km=1, min_samples=3):
    """
    Cluster locations using DBSCAN

    eps_km: Maximum distance between points in cluster (km)
    min_samples: Minimum points to form cluster
    """
    # Convert to radians
    coords_rad = np.radians(coords)

    # eps in radians (km / Earth radius)
    eps_rad = eps_km / 6371

    # DBSCAN with haversine metric
    clustering = DBSCAN(
        eps=eps_rad,
        min_samples=min_samples,
        metric='haversine'
    ).fit(coords_rad)

    return clustering.labels_

# Example
locations = np.array([
    [32.08, 34.78], [32.085, 34.782], [32.083, 34.779],  # Cluster 1
    [31.77, 35.21], [31.768, 35.215],  # Cluster 2
    [32.79, 34.99]  # Noise
])

labels = spatial_clustering(locations, eps_km=2, min_samples=2)
print(f"Cluster labels: {labels}")
```

### Kernel Density Estimation (KDE)

```python
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt

def kde_density_map(coords, grid_size=100):
    """
    Create density map from point locations
    """
    lats, lons = coords[:, 0], coords[:, 1]

    # Create grid
    lat_grid = np.linspace(lats.min(), lats.max(), grid_size)
    lon_grid = np.linspace(lons.min(), lons.max(), grid_size)
    lat_mesh, lon_mesh = np.meshgrid(lat_grid, lon_grid)
    positions = np.vstack([lat_mesh.ravel(), lon_mesh.ravel()])

    # Fit KDE
    kernel = stats.gaussian_kde(np.vstack([lats, lons]))
    density = kernel(positions).reshape(grid_size, grid_size)

    return lat_grid, lon_grid, density

# Visualization
lat_grid, lon_grid, density = kde_density_map(locations)
plt.contourf(lon_grid, lat_grid, density.T, levels=20, cmap='hot')
plt.colorbar(label='Density')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Location Density')
plt.show()
```

---

## Visualization

### Folium Interactive Maps

```python
import folium

# Create base map
m = folium.Map(location=[32.0853, 34.7818], zoom_start=10)

# Add markers
folium.Marker(
    [32.0853, 34.7818],
    popup='Tel Aviv',
    icon=folium.Icon(color='blue', icon='info-sign')
).add_to(m)

folium.Marker(
    [31.7683, 35.2137],
    popup='Jerusalem',
    icon=folium.Icon(color='red', icon='star')
).add_to(m)

# Add circle
folium.Circle(
    [32.0853, 34.7818],
    radius=5000,  # meters
    color='blue',
    fill=True,
    popup='5km radius'
).add_to(m)

# Add heatmap
from folium.plugins import HeatMap
heat_data = [[lat, lon] for lat, lon in locations]
HeatMap(heat_data).add_to(m)

# Save
m.save('map.html')
```

### Matplotlib Static Maps

```python
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Point

# Create GeoDataFrame
gdf = gpd.GeoDataFrame(
    {'name': ['A', 'B', 'C'], 'value': [10, 20, 30]},
    geometry=[Point(34.78, 32.08), Point(35.21, 31.77), Point(34.99, 32.79)],
    crs="EPSG:4326"
)

# Plot
fig, ax = plt.subplots(figsize=(10, 8))
gdf.plot(ax=ax, column='value', cmap='YlOrRd', legend=True,
         markersize=100, edgecolor='black')

ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.set_title('Point Values')
plt.show()
```

---

## ML with Geospatial Data

### Feature Engineering

```python
import numpy as np
import pandas as pd

def add_spatial_features(df, lat_col='lat', lon_col='lon'):
    """
    Add spatial features for ML
    """
    # Reference point (e.g., city center)
    ref_lat, ref_lon = 32.0853, 34.7818

    # Distance to reference
    df['dist_to_center'] = haversine(
        df[lat_col], df[lon_col], ref_lat, ref_lon
    )

    # Directional features
    df['bearing'] = np.arctan2(
        np.sin(np.radians(df[lon_col] - ref_lon)),
        np.cos(np.radians(ref_lat)) * np.tan(np.radians(df[lat_col])) -
        np.sin(np.radians(ref_lat)) * np.cos(np.radians(df[lon_col] - ref_lon))
    )

    # Cluster-based features
    from sklearn.cluster import KMeans
    coords = df[[lat_col, lon_col]].values
    kmeans = KMeans(n_clusters=5, random_state=42)
    df['geo_cluster'] = kmeans.fit_predict(coords)

    # Density features
    from sklearn.neighbors import KernelDensity
    kde = KernelDensity(bandwidth=0.01)
    kde.fit(coords)
    df['local_density'] = np.exp(kde.score_samples(coords))

    return df
```

### Location-Based Predictions

```python
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

# Prepare features
X = df[['lat', 'lon', 'dist_to_center', 'local_density', 'geo_cluster']]
y = df['target']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = GradientBoostingRegressor()
model.fit(X_train, y_train)

# Evaluate
score = model.score(X_test, y_test)
print(f"R² Score: {score:.4f}")

# Feature importance
importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(importance)
```

### Spatial Cross-Validation

```python
from sklearn.model_selection import GroupKFold
import numpy as np

def spatial_cv(X, y, coords, n_splits=5):
    """
    Spatial cross-validation using geographic clusters
    """
    from sklearn.cluster import KMeans

    # Create spatial folds
    kmeans = KMeans(n_clusters=n_splits, random_state=42)
    spatial_groups = kmeans.fit_predict(coords)

    # Use GroupKFold
    group_kfold = GroupKFold(n_splits=n_splits)

    for train_idx, test_idx in group_kfold.split(X, y, groups=spatial_groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        yield X_train, X_test, y_train, y_test
```

---

## See Also

**Prerequisites**
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Distance-based features, spatial encoding, and coordinate transformations

**Related Concepts**
- [Clustering Algorithms](./clustering_algorithms.md) - DBSCAN with Haversine metric for geospatial clustering; hierarchical DBSCAN for varying density
- [Dimensionality Reduction](./dimensionality_reduction.md) - Visualizing high-dimensional geospatial features with PCA/t-SNE

**Advanced Topics**
- [Ensemble Methods](./ensemble_methods.md) - Gradient boosting (XGBoost, CatBoost) for location-based predictions
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Loading and preprocessing geospatial datasets; handling coordinate formats
