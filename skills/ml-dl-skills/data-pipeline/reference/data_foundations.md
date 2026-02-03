# Data Science Foundations

> NumPy, Pandas, SQL, and EDA - the foundation for every ML project.
>
> <!-- Hebrew: NumPy, Pandas, SQL, ו-EDA - הבסיס לכל פרויקט ML. -->

---

## Table of Contents

1. [AI Evolution Timeline](#1-ai-evolution-timeline)
2. [CRISP-DM Process](#2-crisp-dm-process)
3. [ML Tasks Overview](#3-ml-tasks-overview)
4. [Data Types](#4-data-types)
5. [Python Foundations](#5-python-foundations)
6. [NumPy Essentials](#6-numpy-essentials)
7. [Pandas Essentials](#7-pandas-essentials)
8. [SQL with Python](#8-sql-with-python)
9. [Exploratory Data Analysis (EDA)](#9-exploratory-data-analysis-eda)
10. [Integration Workflow](#10-integration-workflow)
11. [SQLite Key-Value Storage](#11-sqlite-key-value-storage-sqlitedict)
12. [Image/Video Preprocessing](#12-imagevideo-preprocessing)
13. [Quick Reference](#quick-reference)

---

## 1. AI Evolution Timeline

| Era | Years | Focus | Example |
|-----|-------|-------|---------|
| **Data Analysis** | 2005-2010 | Descriptive stats, dashboards | BI reports |
| **Machine Learning** | 2010-2015 | Predictive modeling | Forecasting |
| **Deep Learning** | 2015-2021 | Neural networks | Image/Text |
| **Generative AI** | 2022-2024 | Content creation | GPT, DALL-E |
| **AI Agents/MCP** | 2024-Now | Autonomous tasks | Multi-agent systems |

---

## 2. CRISP-DM Process

```
Cross Industry Standard Process for Data Mining

    +------------------+
    |  1. Business     |
    |   Understanding  |
    +--------+---------+
             |
    +--------v---------+
    |  2. Data         |
    |   Understanding  |
    +--------+---------+
             |
    +--------v---------+
    |  3. Data         | <-- Most time spent here!
    |   Preparation    |
    +--------+---------+
             |
    +--------v---------+
    |  4. Modeling     |
    +--------+---------+
             |
    +--------v---------+
    |  5. Evaluation   |
    +--------+---------+
             |
    +--------v---------+
    |  6. Deployment   |
    +------------------+
```

**Key Points:**
- Not a software project - outcomes are uncertain
- Iterative process - prepare sufficient resources
- Intensive data preparation stage
- Different skill set than programmers

---

## 3. ML Tasks Overview

### Supervised Learning (has target)
<!-- Hebrew: יש target -->

| Task | Description | Example |
|------|-------------|---------|
| **Classification** | Predict category | Spam/Not spam |
| **Regression** | Predict numeric value | House price |

### Unsupervised Learning (no target)
<!-- Hebrew: אין target -->

| Task | Description | Example |
|------|-------------|---------|
| **Clustering** | Group similar items | Customer segments |
| **Data Reduction** | Reduce dimensions | PCA |
| **Similarity Matching** | Find similar items | Recommendations |
| **Co-occurrence** | Find associations | Market basket |

### Decision Tree: Supervised vs Unsupervised

```
Is there a target variable?
+-- Yes -> Supervised
|   +-- Target is category? -> Classification
|   +-- Target is numeric? -> Regression
+-- No -> Unsupervised
    +-- Want groups? -> Clustering
    +-- Want patterns? -> Association/Reduction
```

---

## 4. Data Types

| Type | Description | Examples |
|------|-------------|----------|
| **Structured** | Pre-defined schema | SQL tables, CSV |
| **Unstructured** | No schema | Text, Images, Audio |
| **Semi-structured** | Inferable schema | JSON, XML |

---

## 5. Python Foundations

### Mutable vs Immutable

```python
# IMMUTABLE: Numbers, Strings, Tuples
a = 3
b = a
a = 4
print(b)  # Still 3! Numbers are immutable

# MUTABLE: Lists, Dicts, Sets
a = [1, 2, 3]
b = a           # b points to SAME list!
b[0] = 'X'
print(a)  # ['X', 2, 3] - a changed too!

# To copy a list:
b = a.copy()    # Or: b = list(a) or b = a[:]
```

### Collections

```python
# List - ordered, mutable, allows duplicates
basket = ['apple', 'orange', 'apple']

# Set - unordered, unique values
basket_set = set(basket)  # {'apple', 'orange'}

# Tuple - ordered, immutable
point = (10, 20)
# point[0] = 5  # ERROR! Tuples are immutable

# Dictionary - key-value pairs
tel = {'jack': 4098, 'sape': 4139}
tel['new'] = 1234
```

### List Comprehension

```python
# Instead of:
squares = []
for x in range(10):
    squares.append(x**2)

# Use:
squares = [x**2 for x in range(10)]

# With condition:
evens = [x for x in range(20) if x % 2 == 0]
```

### Strings

```python
s = 'Hello World'
s[1]        # 'e' - indexing
s * 2       # 'Hello WorldHello World'
s.lower()   # 'hello world'
s.upper()   # 'HELLO WORLD'
s.split()   # ['Hello', 'World']
','.join(['a', 'b', 'c'])  # 'a,b,c'

# F-strings (formatted)
name = "Nati"
print(f"Hello {name}")  # Hello Nati

# Raw strings (no escape)
path = r"C:\Users\name\folder"
```

---

## 6. NumPy Essentials

### Why NumPy?

```python
import numpy as np
import time

lst = list(range(1_000_000))
arr = np.array(lst)

# Python list: ~3ms
t0 = time.time()
sum(lst)
print(f"List: {time.time()-t0:.4f}s")

# NumPy array: ~0.7ms (4x faster!)
t0 = time.time()
arr.sum()
print(f"NumPy: {time.time()-t0:.4f}s")
```

### Array Creation

```python
import numpy as np

np.array([1, 2, 3])           # From list
np.arange(0, 10, 2)           # [0, 2, 4, 6, 8]
np.linspace(0, 1, 5)          # [0, 0.25, 0.5, 0.75, 1]
np.zeros((2, 3))              # 2x3 of zeros
np.ones((3, 3))               # 3x3 of ones
np.random.randint(1, 10, (3, 3))  # Random integers
np.random.randn(3, 3)         # Random normal
```

### Shape and Reshape

```python
arr = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
arr.shape  # (2, 4)

# Reshape
arr = np.arange(15)
arr.reshape(5, 3)   # 5 rows, 3 cols
arr.reshape(-1, 3)  # Auto-calculate rows
```

### Broadcasting

```python
# Operations between different shapes - NumPy "broadcasts"
sales = np.array([[10, 20, 30],
                  [5, 15, 25]])
discount = np.array([0.9, 0.8, 0.95])  # Per column

result = sales * discount
# [[ 9.  16.  28.5]
#  [ 4.5 12.  23.75]]
```

### Vectorized Operations

```python
arr = np.array([1, 2, 3, 4, 5])

arr.sum()       # 15
arr.mean()      # 3.0
arr.std()       # Standard deviation
arr.min()       # 1
arr.max()       # 5
arr.argmax()    # Index of max (4)

# Element-wise
np.sqrt(arr)    # Square root of each
np.exp(arr)     # e^x of each
np.log(arr)     # ln of each

# Matrix operations
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])
np.dot(a, b)    # Matrix multiplication
a @ b           # Same as np.dot
```

---

## 7. Pandas Essentials

### Data Structures

```python
import pandas as pd
import numpy as np

# Series - 1D labeled array
s = pd.Series([1, 2, 3], index=['a', 'b', 'c'])
s['a']  # 1

# DataFrame - 2D labeled table
df = pd.DataFrame({
    'col1': [1, 2, 3],
    'col2': [4, 5, 6]
})
```

### Basic Operations

```python
df.shape        # (rows, cols)
df.head()       # First 5 rows
df.tail()       # Last 5 rows
df.info()       # Column types, non-null counts
df.describe()   # Statistics

df.columns      # Column names
df.index        # Row indices
df.dtypes       # Data types
```

### Indexing and Selection

```python
# Column selection
df['col1']              # Single column -> Series
df[['col1', 'col2']]    # Multiple columns -> DataFrame

# Row selection with loc (by label)
df.loc[0]               # Row with index 0
df.loc[0, 'col1']       # Specific cell
df.loc[:, 'col1']       # All rows, one column

# Row selection with iloc (by position)
df.iloc[0]              # First row
df.iloc[0, 1]           # First row, second column
df.iloc[:3]             # First 3 rows

# Boolean filtering
df[df['col1'] > 2]                    # Rows where col1 > 2
df.loc[df['col1'] > 2, ['col1']]     # Specific columns
df[~df['col1'].isna()]               # Non-null rows
```

### Data Manipulation

```python
# Missing values
df.isna()               # Boolean mask
df.isna().sum()         # Count per column
df.fillna(0)            # Fill with value
df.dropna()             # Drop rows with NaN

# Apply functions
df['col1'].apply(lambda x: x * 2)
df.apply(np.sum, axis=0)  # Sum columns
df.apply(np.sum, axis=1)  # Sum rows

# GroupBy
df.groupby('category')['value'].mean()
df.groupby('category').agg({'value': ['mean', 'sum', 'count']})

# Sorting
df.sort_values('col1', ascending=False)
df.sort_index()
```

### Categorical Encoding

```python
# One-Hot Encoding
pd.get_dummies(df['category'], prefix='cat')

# Dummy Encoding (drop first to avoid multicollinearity)
pd.get_dummies(df['category'], drop_first=True)

# Concatenate with original
dummies = pd.get_dummies(df['category'], prefix='cat')
df = pd.concat([df, dummies], axis=1)
```

---

## 8. SQL with Python

### Why SQL for Data Science?

- Most data lives in relational databases
- SQL queries are optimized for performance
- Works seamlessly with Python/Pandas

### Basic SQL

```sql
-- Create table
CREATE TABLE users (
    user_id INT PRIMARY KEY,
    name VARCHAR(50),
    age INT
);

-- Insert data
INSERT INTO users (user_id, name, age)
VALUES (1, 'Alice', 28), (2, 'Bob', 35);

-- Select all
SELECT * FROM users;

-- Filter
SELECT * FROM users WHERE age > 25;

-- Sort
SELECT * FROM users ORDER BY age DESC;

-- Aggregate
SELECT product, SUM(quantity * price) AS revenue
FROM transactions
GROUP BY product
ORDER BY revenue DESC
LIMIT 5;
```

### Python MySQL Connector

```python
import mysql.connector
import pandas as pd

# Connect
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="password",
    database="my_database"
)

# Or use SQLite (no server needed)
import sqlite3
conn = sqlite3.connect("database.db")
# conn = sqlite3.connect(":memory:")  # In-memory

# Create cursor and execute
cur = conn.cursor()
cur.execute("""
    CREATE TABLE IF NOT EXISTS transactions (
        id INT PRIMARY KEY,
        product VARCHAR(50),
        quantity INT,
        price DECIMAL(10,2)
    )
""")

# Insert many rows
rows = [("A", 1, 10.0), ("B", 2, 25.0)]
cur.executemany(
    "INSERT INTO transactions (product, quantity, price) VALUES (%s, %s, %s)",
    rows
)
conn.commit()

# Read into Pandas
df = pd.read_sql("SELECT * FROM transactions", conn)

# Query with Pandas
df_result = pd.read_sql_query("""
    SELECT product, SUM(quantity * price) AS revenue
    FROM transactions
    GROUP BY product
""", conn)

conn.close()
```

---

## 9. Exploratory Data Analysis (EDA)

### Purpose

- Understand data distributions
- Identify patterns and relationships
- Find missing values and outliers
- Guide feature engineering

### Manual EDA

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Basic stats
df.describe()
df.info()
df.isnull().sum()

# Distribution
df['column'].hist(bins=30)
df['column'].value_counts().plot(kind='bar')

# Correlation
df.corr()
sns.heatmap(df.corr(), annot=True)

# Scatter plot
plt.scatter(df['x'], df['y'])

# Box plot (outliers)
df.boxplot(column='value', by='category')
```

### Common Plot Types

| Plot | Use Case | Code |
|------|----------|------|
| **Histogram** | Distribution | `df['col'].hist()` |
| **Bar** | Categories | `df['col'].value_counts().plot(kind='bar')` |
| **Scatter** | Relationships | `plt.scatter(df['x'], df['y'])` |
| **Line** | Time series | `df.plot(x='date', y='value')` |
| **Heatmap** | Correlations | `sns.heatmap(df.corr())` |
| **Box** | Outliers | `df.boxplot()` |
| **Pie** | Proportions | `df['col'].value_counts().plot(kind='pie')` |

### Advanced EDA Techniques

**Pearson Correlation:**
```python
# Single pair
corr = df['x'].corr(df['y'])

# Full matrix
corr_matrix = df.corr(numeric_only=True)

# Seaborn heatmap
import seaborn as sns
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap')
plt.show()
```

**Standard Error of Mean (SEM):**
```python
import math

def SEM(x):
    """Standard Error of Mean = std / sqrt(n)"""
    if len(x) == 0:
        return 0
    return x.std() / math.sqrt(len(x))

# Use with groupby
stats = df.groupby('category').agg({
    'value': ['mean', 'std', SEM]
})

# Plot with error bars
stats.plot(y=('value', 'mean'), yerr=stats[('value', 'SEM')])
```

**Binning Data:**
```python
# Equal-width bins (cut)
categories, bins = pd.cut(df['value'], bins=10, retbins=True)

# Equal-frequency bins (qcut) - better for skewed data!
categories, bins = pd.qcut(df['value'], q=10, retbins=True)

# Aggregate by bins
binned_stats = df.groupby(categories).agg({
    'price': ['mean', 'std'],
    'quantity': 'sum'
})
```

**Time Series Resampling:**
```python
# Set datetime index
df['date'] = pd.to_datetime(df['date'])
ts = df.set_index('date')['revenue']

# Resample by day/week/month
daily = ts.resample('D').sum()
weekly = ts.resample('W').mean()
monthly = ts.resample('ME').sum()

# Rolling statistics
rolling_mean = ts.rolling(7).mean()  # 7-day rolling average
rolling_std = ts.rolling(7).std()

# Plot trend with rolling mean
ts.plot(label='Daily')
rolling_mean.plot(label='7-day MA')
plt.legend()
```

### Automatic EDA Tools

```python
# YData Profiling (formerly pandas-profiling)
from ydata_profiling import ProfileReport
profile = ProfileReport(df, title="EDA Report")
profile.to_file("report.html")

# Sweetviz
import sweetviz as sv
report = sv.analyze(df)
report.show_html("sweetviz_report.html")

# D-Tale (interactive)
import dtale
dtale.show(df)

# AutoViz
from autoviz.AutoViz_Class import AutoViz_Class
AV = AutoViz_Class()
AV.AutoViz("data.csv")
```

### Manual vs Automatic EDA

| Manual EDA | Automatic EDA |
|------------|---------------|
| Custom, deep insights | Quick overview |
| Flexible, domain-driven | Standardized |
| Slower, more control | Faster, less flexible |
| Best for fine-tuning | Best for first look |

---

## 10. Integration Workflow

**Complete Data Science Pipeline:**

```
Database -> Pandas -> EDA -> NumPy -> Modeling
```

**Example: E-commerce Analytics**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Extract from SQL
df = pd.read_sql_query("""
    SELECT product, quantity, price, discount, date
    FROM transactions
""", conn)

# 2. Transform with Pandas
df['date'] = pd.to_datetime(df['date'])
df['Revenue'] = df['quantity'] * df['price'] * (1 - df['discount'])

# 3. EDA
df['Revenue'].hist(bins=20)
plt.title('Revenue Distribution')
plt.show()

# 4. NumPy for advanced math
arr = df[['quantity', 'price', 'Revenue']].to_numpy(dtype=float)

# Normalization (avoid divide by zero)
norms = np.linalg.norm(arr, axis=0, keepdims=True)
norms[norms == 0] = 1.0
arr_normalized = arr / norms

# Covariance matrix
cov_matrix = np.cov(arr_normalized.T)
print("Covariance Matrix:\n", cov_matrix)
```

---

## 11. SQLite Key-Value Storage (sqlitedict)

### Why is this useful for ML?
<!-- Hebrew: למה זה שימושי ב-ML? -->

`sqlitedict` turns SQLite into a simple dictionary for storing:
- **Model checkpoints** - saving tensors mid-training
- **Hyperparameters** - documenting experiments
- **Cached embeddings** - no need to recompute each time
- **Intermediate results** - don't lose work

### Installation

```bash
pip install sqlitedict
```

### Basic Usage

```python
from sqlitedict import SqliteDict
import numpy as np
import torch

file_name = 'experiment_cache.sqlite'

# Writing - commit() is required!
with SqliteDict(file_name) as repo:
    repo['hyperparams'] = {'lr': 0.001, 'epochs': 100}
    repo['embeddings'] = np.random.rand(1000, 768)  # numpy array
    repo['model_weights'] = torch.rand(512, 512)   # PyTorch tensor
    repo.commit()  # Required! Without this nothing is saved!

# Reading
with SqliteDict(file_name) as repo:
    print(repo['hyperparams'])
    embeddings = repo['embeddings']  # Returns as numpy array
```

### Critical: commit() Required!

```python
# Common mistake:
with SqliteDict(file_name) as repo:
    repo['data'] = expensive_computation()
    # Didn't call commit() -> everything is lost!

# Correct:
with SqliteDict(file_name) as repo:
    repo['data'] = expensive_computation()
    repo.commit()  # Now it's saved
```

### Autocommit Mode

Simpler but **less efficient** (each operation writes to disk):

```python
# Autocommit - good for individual values
with SqliteDict(file_name, autocommit=True) as repo:
    for i in range(100):
        repo[f'result_{i}'] = compute(i)  # Saved immediately
    # No commit() needed

# Manual commit - good for many small values
with SqliteDict(file_name) as repo:
    for i in range(100):
        repo[f'result_{i}'] = compute(i)
    repo.commit()  # Single efficient write
```

### Important Limitations
<!-- Hebrew: מגבלות חשובות -->

| Limitation | Details |
|-----------|---------|
| **No multiprocessing support** | Don't open from multiple processes simultaneously |
| **Not for very large data** | Better to use HDF5 or Parquet for large datasets |
| **Pickle-able only** | Only objects that can be pickled |

### In-Memory Database

```python
# Regular SQLite - DB in RAM (very fast, not persistent)
import sqlite3
conn = sqlite3.connect(':memory:')

# With sqlitedict this doesn't work - requires a file
```

### Use Case: Caching Embeddings

```python
from sqlitedict import SqliteDict
from sentence_transformers import SentenceTransformer

CACHE_FILE = 'embeddings_cache.sqlite'

def get_embedding(text, model):
    """Returns embedding with caching"""
    with SqliteDict(CACHE_FILE) as cache:
        if text in cache:
            return cache[text]

    # Not in cache - compute
    embedding = model.encode(text)

    with SqliteDict(CACHE_FILE) as cache:
        cache[text] = embedding
        cache.commit()

    return embedding
```

---

## 12. Image/Video Preprocessing

### Extracting GIF Frames
<!-- Hebrew: פירוק GIF לפריימים -->

```python
import imageio
import os

# Setup
gif_path = 'animation.gif'
output_folder = 'frames'
os.makedirs(output_folder, exist_ok=True)

# Extract frames
reader = imageio.get_reader(gif_path)
for i, frame in enumerate(reader):
    output_path = os.path.join(output_folder, f'{i:03d}.png')
    imageio.imwrite(output_path, frame)

print(f"Extracted {i+1} frames")
```

### Creating GIF from Images
<!-- Hebrew: הרכבת תמונות ל-GIF -->

```python
import imageio
import glob

# Read all frames
frames = []
for path in sorted(glob.glob('frames/*.png')):
    frames.append(imageio.imread(path))

# Create GIF
imageio.mimsave('output.gif', frames, fps=10)
```

### Why is this important for DL?
<!-- Hebrew: למה זה חשוב ל-DL? -->

| Use Case | Details |
|----------|---------|
| **Video Classification** | Breaking video into frames for CNN training |
| **Data Augmentation** | Creating variations on animations |
| **GAN Output** | Assembling generated frames into video |
| **Visualization** | Creating animations of training progress |

---

## Quick Reference

### NumPy Cheat Sheet

```python
import numpy as np
np.array([1,2,3])     # Create
arr.shape             # Dimensions
arr.reshape(2,3)      # Reshape
arr.sum(), arr.mean() # Aggregate
arr * 2               # Vectorized ops
np.dot(a, b)          # Matrix multiply
```

### Pandas Cheat Sheet

```python
import pandas as pd
df = pd.read_csv('file.csv')      # Read
df.head(), df.info()              # Inspect
df['col'], df.loc[], df.iloc[]    # Select
df[df['col'] > 5]                 # Filter
df.groupby('col').mean()          # Aggregate
df.apply(func)                    # Transform
pd.get_dummies(df['col'])         # Encode
```

### SQL Cheat Sheet

```sql
SELECT col FROM table WHERE condition
GROUP BY col HAVING condition
ORDER BY col DESC LIMIT n
JOIN table2 ON table1.id = table2.id
```

---

## Related Files

- `llm_api_setup.md` - LLM API configuration
- `pdf_extraction.md` - PDF parsing with pdfplumber, PyMuPDF, OCR
- `chunking_strategies.md` - Document chunking for LLMs
- `function_calling.md` - Function calling and tools
- `structured_output.md` - Pydantic validation and JSON output

---

## See Also

### Prerequisites
- [Tensors & Operations](../../pytorch-mastery/reference/tensors_operations.md) - NumPy arrays translate directly to PyTorch tensors for deep learning

### Related Concepts
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Transforming raw data into ML-ready features using Pandas/NumPy
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Specialized data preparation for text/NLP tasks
- [Image Preprocessing](../../cnn-vision/reference/image_preprocessing.md) - Loading and transforming image data for computer vision
- [Regression Models](../../ml-fundamentals/reference/regression_models.md) - Apply EDA insights to build predictive regression models

### Advanced Topics
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Using prepared data in the training loop
- [Geospatial Analysis](../../ml-advanced/reference/geospatial_analysis.md) - Working with spatial data in Pandas/NumPy
- [Vector Stores](../../rag-retrieval/reference/vector_stores.md) - SQL and data management concepts extend to embedding storage

---

## Changelog

- **2026-01**: Initial version from Hebrew University AI Engineering Course
