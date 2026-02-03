# PyTorch Tensors and Broadcasting Operations
<!-- Source: pytorch_tensors.md - Hebrew University Course Material -->
<!-- Hebrew content preserved with comments for context -->

## Table of Contents

1. [When to Use](#when-to-use)
2. [Decision Logic](#decision-logic)
3. [Implementation Steps](#implementation-steps)
4. [Code Template](#code-template)
5. [Key Parameters](#key-parameters)
6. [Troubleshooting](#troubleshooting)
7. [Optimization Tricks](#optimization-tricks)
8. [Dtype Mixing Rules](#dtype-mixing-rules)
9. [Tensor API Duality](#tensor-api-duality)
10. [Data Export and Interoperability](#data-export--interoperability)
11. [Slicing and Manual Mutation](#slicing--manual-mutation)
12. [Critical Pitfalls](#critical-pitfalls)
13. [vs Alternatives](#vs-alternatives)
14. [Real Example from Course](#real-example-from-course)
15. [Quick Checklist](#quick-checklist)
16. [Broadcasting Rules](#broadcasting-rules)
17. [Tensor Serialization](#tensor-serialization)
18. [Advanced: Storage, Views and Memory Management](#advanced-storage-views--memory-management)
19. [GPU Memory Management](#gpu-memory-management)

---

<!-- Hebrew: ניהול טנסורים ו-Broadcasting ב-PyTorch -->
# Tensor Management and Broadcasting in PyTorch

## When to Use
Use when:
<!-- Hebrew: נדרש עיבוד נומרי כבד (Heavy Numerical Computation) שרשימות Python לא יכולות להתמודד איתו ביעילות -->
- Heavy Numerical Computation is required that Python lists cannot handle efficiently.
<!-- Hebrew: נדרשת תמיכה בהאצת חומרה (GPU) או חישוב גרדיאנטים (Autograd) -->
- Hardware acceleration (GPU) or gradient computation (Autograd) is needed.
<!-- Hebrew: מבצעים פעולות על קבוצות נתונים (Batches) במקביל -->
- Processing data in batches in parallel (e.g., processing 64 images at once).

Don't use when:
<!-- Hebrew: הנתונים מכילים סוגים מעורבים (מחרוזות ומספרים יחד) – טנסורים דורשים טיפוס אחיד -->
- Data contains mixed types (strings and numbers together) - tensors require homogeneous types.
<!-- Hebrew: הלוגיקה היא סדרתית לחלוטין (Sequential) ואינה ניתנת לוקטוריזציה -->
- Logic is completely sequential and cannot be vectorized.

## Decision Logic
<!-- Hebrew: כיצד לנהל זיכרון וביצועים בפעולות מתמטיות? -->
Problem: How to manage memory and performance in mathematical operations?
```
├─ If [simple computation without memory constraints] → Use regular syntax `z = x + y`.
├─ If [critical memory constraints] → Use In-place operation `x.add_(y)`.
├─ If [target tensor already allocated] → Use `out` parameter: `torch.add(x, y, out=z)`.
└─ If [Python loops too slow] → Consider Numba (for CPU) or CuPy (for GPU) before switching to full C.
```

## Implementation Steps
<!-- Hebrew: המר תמיד רשימות Python ל-Tensor מיד בהתחלה כדי לנצל זיכרון רציף -->
1. **Create Data:** Always convert Python lists to Tensor immediately at the start to utilize contiguous memory.
<!-- Hebrew: ודא שהנתונים מסודרים בפורמט Batch x Channels x Rows x Cols (NCHW) -->
2. **Dimension Layout:** Ensure data is arranged in **`Batch x Channels x Rows x Cols`** format (NCHW). **Common Mistake:** Using `H x W x C` format common in regular image processing - in PyTorch channels come **before** height and width!
<!-- Hebrew: השתמש ב-unsqueeze(0) כדי להוסיף מימד Batch גם לתמונה בודדת -->
3. **Add Batch Dimension:** Use `unsqueeze(0)` to add a Batch dimension even for a single image, so code remains consistent.
<!-- Hebrew: לפני פעולה בין שני טנסורים, ודא שהמימדים תואמים מימין לשמאל -->
4. **Dimension Alignment (Broadcasting):** Before operations between two tensors, ensure dimensions match right-to-left by adding missing dimensions.
<!-- Hebrew: השתמש באינדקסים שליליים כדי לתמוך גם בתמונה בודדת וגם ב-Batch -->
5. **Aggregation:** Use negative indices to support both single images and batches.

## Code Template
```python
import torch

# 0. Creating tensors - the correct way!
# WRONG: torch.Tensor(3,2) - creates "junk" from memory!
# CORRECT:
zeros_t = torch.zeros(3, 2)      # zeros
ones_t = torch.ones(3, 2)        # ones
random_t = torch.randn(3, 2)     # standard normal

# 1. Creating image tensor - NCHW format!
# Single image: [Channels, Height, Width]
img_single = torch.randn(3, 5, 5)
# Batch: [Batch, Channels, Height, Width]
img_batch = torch.randn(2, 3, 5, 5)  # 2 images, 3 channels, 5x5

# 2. Adding Batch dimension to single image
img_with_batch = img_single.unsqueeze(0)  # [3,5,5] -> [1,3,5,5]

# 3. Creating weights (e.g., for Grayscale conversion)
weights = torch.tensor([0.2126, 0.7152, 0.0722])

# 4. Critical dimension alignment (Unsqueeze)
# Converts [3] -> [3,1,1] to match [...,3,H,W]
weights_broadcast = weights.unsqueeze(1).unsqueeze(1)

# 5. Performing computation (Broadcasting + Sum)
# dim=-3 works on single image [C,H,W] and also batch [N,C,H,W]
grayscale = (img_batch * weights_broadcast).sum(dim=-3)

# 6. Advanced Indexing - duplication/shuffling
points = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
shuffled = points[[1, 0, 1]]  # returns rows 1, 0, 1 (automatic duplication!)

# 7. Alpha parameter optimization
x = torch.randn(3, 3)
y = torch.randn(3, 3)
# Slower: result = x + 0.1 * y  (creates temp tensor)
# Faster:
result = torch.add(x, y, alpha=0.1)  # x + 0.1*y in one operation

# 8. Type Casting Shortcuts
x_float32 = torch.randn(3, 2)
x_float64 = x_float32.double()  # shortcut for .to(torch.float64)
x_back = x_float64.float()      # back to float32

# 9. Slicing (identical to NumPy)
points = torch.randn(5, 3)
row_0 = points[0, :]         # full row 0
col_1 = points[:, 1]         # full column 1
subset = points[0:2, 1:3]    # rows 0-1, columns 1-2
specific = points[0, [0, 2]] # row 0, columns 0 and 2

# 10. Manual Mutation (in-place changes)
zeros = torch.zeros(3, 3)
zeros[0, 0] = 5.0            # modify single element
zeros[1, :] = 1.0            # fill entire row
# Warning: This modifies the source! For copy: zeros.clone()

# 11. Data Export (extracting from PyTorch)
t = torch.tensor([1.0, 2.0, 3.0])
np_array = t.numpy()         # -> NumPy array
py_list = t.tolist()         # -> [1.0, 2.0, 3.0]
scalar = t[0].item()         # -> 1.0 (Python float)
```

## Key Parameters
| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `dtype` | `torch.float32`, `torch.float64`, `torch.int64` | Use `float64` (double) for maximum precision, `float32` for standard DL performance, `int64` for indices. **Default in NumPy is float64 - wasteful in DL!** |
| `out` | Tensor object | When you want to avoid new memory allocation ("Garbage") and write to existing memory. |
| `dim` | index (positive or negative) | Use **negative** values (e.g., `-3` for channels) so code works identically on single images and batches. Positive depends on batch size! |
| `alpha` | number (float) | In `torch.add(x, y, alpha=a)`, performs $x + a \cdot y$ efficiently without creating temporary tensor. |

## Troubleshooting
**Problem:** `RuntimeError: The size of tensor a (8) must match the size of tensor b (5)...`
<!-- Hebrew: ניסיון לבצע Broadcasting כשמימדים לא תואמים (ואף אחד מהם אינו 1) -->
- **Cause:** Attempting Broadcasting when dimensions don't match (and neither is 1).
- **Fix:** Check `shape` and use `unsqueeze` to add missing dimensions (dimensions of 1) to the smaller tensor.

**Problem:** Python loop runs very slowly on data.
<!-- Hebrew: שימוש בגישה עקיפה לזיכרון (Pointers) ובאובייקטים של Python במקום זיכרון רציף -->
- **Cause:** Using indirect memory access (Pointers) and Python objects instead of contiguous memory.
- **Fix:** Replace loops with tensor operations (Vectorization) or use `numba.jit`.

## Optimization Tricks
<!-- Hebrew: In-place Operations: פונקציות עם סיומת _ מהירות יותר וחוסכות זיכרון כי הן לא יוצרות עותק חדש -->
- **In-place Operations:** Functions with `_` suffix (like `x.add_(y)`) are faster and save memory because they don't create a new copy.
- **Using out:** `torch.add(x, y, out=z)` saves memory allocation if `z` already exists.
- **Alpha parameter:** Use `torch.add(x, y, alpha=0.1)` instead of `x + 0.1*y` to avoid creating a temporary tensor for the multiplication result. Performs $x + \alpha \cdot y$ efficiently.
- **Batch Processing:** Always write code that works on batches. PyTorch operations are optimized to work on an additional dimension without code changes (e.g., `mean(-3)` works on `[C,H,W]` and `[N,C,H,W]`).
- **Advanced Indexing with Lists:** Can use a list for extraction/duplication/reordering in one operation. Example: `points[[1,0,1]]` extracts element 1, then 0, then 1 again - efficient for shuffling without loops.
- **Numba for CPU Speed:** For accelerating Python loops on CPU:
  - `@jit(nopython=True)`: Forces compilation to Machine Code without Python object dependencies.
  - `@njit(parallel=True)`: Enables automatic parallel computation (Multithreading) for loops.
- **Type Casting Shortcuts:** Instead of `x.to(torch.float64)` use: `x.double()` (-> float64) or `x.float()` (-> float32).

## Dtype Mixing Rules

```python
# Lower precision is automatically upcast to higher
a = torch.randn(4, 3, dtype=torch.float32)
b = torch.randn(4, 3, dtype=torch.float64)
(a * b).dtype  # -> torch.float64 (upcasted!)

# Integers follow same rule
a = torch.randint(0, 10, (4, 3), dtype=torch.int32)
b = torch.randint(0, 10, (4, 3), dtype=torch.int64)
(a * b).dtype  # -> torch.int64

# Float + Int -> Float (always)
a = torch.randn(4, 3, dtype=torch.float32)
b = torch.randint(0, 10, (4, 3), dtype=torch.int64)
(a * b).dtype  # -> torch.float32
```

### Dtype Quick Reference

| Dtype | Shortcut | Size | Use Case |
|-------|----------|------|----------|
| `torch.float32` | `.float()` | 4 bytes | Default for DL |
| `torch.float64` | `.double()` | 8 bytes | Scientific computing |
| `torch.int16` | `.short()` | 2 bytes | Memory-constrained |
| `torch.int32` | `.int()` | 4 bytes | Integer operations |
| `torch.int64` | `.long()` | 8 bytes | Indices, labels |

## Tensor API Duality

Most functions work both as `torch.func()` and `tensor.func()`:

```python
a = torch.randn(4, 3)

# These are equivalent:
torch.transpose(a, 0, 1)  # torch API
a.transpose(0, 1)          # tensor method

# In-place version (modifies original!)
a.transpose_(0, 1)         # Note the underscore!
print(a.shape)             # Shape changed!
```

## Data Export & Interoperability
<!-- Hebrew: כשצריך לצאת מ-PyTorch (לגרפים, שמירה, או עיבוד נוסף) -->
When you need to exit PyTorch (for graphs, saving, or additional processing):

**To NumPy:**
```python
tensor.numpy()  # Converts to NumPy array (keeps shared memory!)
```
**Warning:** If tensor is on GPU, must move to CPU first: `tensor.cpu().numpy()`

**To Python list:**
```python
tensor.tolist()  # Returns regular list (useful for JSON/logs)
```

**Differences:**
- `.item()` -> single **scalar** value (Python float/int)
- `.numpy()` -> NumPy array (any size, shared memory)
- `.tolist()` -> Python list (any size, separate copy)

## Slicing & Manual Mutation
**Slicing (identical to NumPy):**
```python
points = torch.randn(5, 3)
points[0, 0:2]       # row 0, columns 0-2 (not including 2)
points[:, 1]         # all rows, column 1
points[0, [0, 2]]    # row 0, columns 0 and 2 specifically
```

**Manual Mutation (tensors are mutable):**
```python
# Modify single value
points[0, 0] = 4.0   # modifies the original tensor!

# Manual fill
zeros = torch.zeros(3, 2)
zeros[0, :] = 1.0    # fill first row
```
<!-- Hebrew: זכור: שינוי טנסור משנה את המקור, לא יוצר עותק. לעותק משתמש ב-.clone() -->
**Remember:** Modifying a tensor **changes the source**, doesn't create a copy. For a copy use `.clone()`.

## Critical Pitfalls

<!-- Hebrew: "Junk Tensors" - בנאי לא נכון -->
**"Junk Tensors" - Wrong Constructor:**
- Why it happens: Using `torch.Tensor(3,2)` allocates memory without initialization.
- Result: Tensor with "garbage" from memory (numbers like `2.14e+37` or `1.45e-42`).
- How to avoid: Always use `torch.zeros()`, `torch.ones()`, or `torch.randn()` unless you intend to overwrite the data immediately.

**GPU->CPU before .numpy():**
- Why it happens: `.numpy()` doesn't work on GPU tensors.
- Result: `RuntimeError: Can't call numpy() on Tensor that requires grad`.
- How to avoid: Always use `.cpu().numpy()` (or `.detach().cpu().numpy()` if there are gradients).

<!-- Hebrew: Slices Share Memory (קריטי!) -->
**Slices Share Memory (Critical!):**
- Why it happens: Extracting part of a tensor (`x[1]` or `x[:, 0]`) doesn't create a copy.
- Result: Modifying the slice changes the original tensor!
- How to avoid: Use `.clone()` if you need an independent copy.

**NumPy Shared Memory:**
- Why it happens: `torch.from_numpy()` and `.numpy()` share memory!
- Result: Changes in NumPy change the tensor and vice versa.
- How to avoid: Use `.clone()` or `torch.Tensor(np_array)` (creates a copy).

**view() Requires Contiguous:**
- Why it happens: `view()` doesn't work on non-contiguous tensors (after transpose).
- Result: `RuntimeError: view size is not compatible with input tensor's size and stride`.
- How to avoid: Use `.reshape()` (may copy) or `.contiguous().view()`.

**Operations on Different Devices:**
- Why it happens: Attempting operation between CPU tensor and GPU tensor.
- Result: `RuntimeError: Expected all tensors to be on the same device`.
- How to avoid: Move to same device: `x.to(device='cuda')` or `y.to(device='cpu')`.

**Mutation vs Clone:**
- Why it happens: Modifying a tensor (`x[0] = 5`) changes the source, doesn't create a copy.
- Result: Changes affect all references to the tensor.
- How to avoid: If you need an independent copy, use `.clone()` before modifications.

<!-- Hebrew: התעלמות ממימד ה-Batch (Batch Dimension Confusion) -->
**Batch Dimension Confusion:**
- Why it happens: Computing `mean(0)` on a single image averages channels, but on a batch it averages images together!
- Result: Serious logical error - results completely change based on number of images.
- How to avoid: Always use **negative** indices (`mean(-3)` for channels) so code is consistent on both single images and batches.

**Image Layout (NCHW vs HWC):**
- Why it happens: Regular image processing uses `Height x Width x Channels`, but PyTorch requires `Channels x Height x Width`.
- Result: Broadcasting errors or incorrect results.
- How to avoid: Always arrange data as `[Batch, Channels, Height, Width]` before entering the model.

**Scalar vs Tensor:** Extracting a single element (`x[0]`) returns a 0-D tensor, not a number. To use the value in Python logic (like `if` or clean printing), must use `.item()`.

**Mixed Precision Upcasting:** Performing operation between `float32` and `float64` will cause entire tensor to upcast to `float64` and use 2x memory unknowingly. Mixing rule: `float32 + int64 -> float32` (integers convert to Float).

<!-- Hebrew: שכפול מימדים מיותר -->
**Unnecessary Dimension Duplication:** Don't use `reshape` if you only need to add a dimension of 1 for Broadcasting; use `unsqueeze` which is more semantically clear.

## vs Alternatives
| This | Alternative | Prefer This When | Prefer Alt When |
|------|-------------|------------------|-----------------|
| **PyTorch Tensor** | **Python List** | Numerical processing, matrices, GPU | Heterogeneous data, short simple lists |
| **PyTorch Tensor** | **NumPy Array** | Need GPU or gradient computation | Working in CPU-only environment or legacy libraries |
| **CuPy** | **PyTorch** | Complex GPU-specific computations without DL | Building neural networks (DL Framework) |
| **float32** | **float64** | Training neural networks (default and fast) | Extreme scientific numerical precision needed (rare in DL) |
| **unsqueeze(0)** | **view(1, ...)** | Adding specific dimension in readable way | General tensor shape change (Flattening) |
| **.view()** | **.reshape()** | Tensor is contiguous (no copy) | After transpose (may need copy) |
| **.clone()** | **slicing** | Need independent copy | Just reading values |
| **torch.from_numpy()** | **torch.Tensor()** | Want shared memory (efficient) | Want independent copy |

## Real Example from Course
<!-- Hebrew: המרת תמונה צבעונית (RGB) לגווני אפור (Grayscale) באמצעות נוסחה משוקללת -->
**Assignment:** Converting a color image (RGB) to grayscale using a weighted formula.
- **Approach:** Instead of looping over pixels, created a weight vector `[0.21, 0.71, 0.07]`.
- **Result:** Direct multiplication failed due to dimension mismatch between `(3, H, W)` and `(3)`.
- **Lesson:** Using `weights.unsqueeze(1).unsqueeze(1)` converted the weights to `(3, 1, 1)`, enabling efficient Broadcasting and summing into a flat image.

## Quick Checklist
- [ ] Did you use `torch.zeros/ones/randn` instead of `torch.Tensor()` (to prevent junk)?
- [ ] Is data arranged in **NCHW** format (Batch, Channels, Height, Width)?
- [ ] Did you add Batch dimension (`unsqueeze(0)`) to single image before entering model?
- [ ] Is Dtype `float32`? (unless dealing with indices)
- [ ] Did you check `shape` before mathematical operations between two tensors?
- [ ] Did you use **negative** indices (`dim=-3`) so code works on single and batch?
- [ ] Did you use `.item()` for scalars, `.numpy()` for arrays, `.tolist()` for lists?
- [ ] Did you verify data types (`dtype`) match to prevent unnecessary upcasting?
- [ ] Did you consider `alpha` parameter or Advanced Indexing instead of multiple operations?
- [ ] If modifying tensor manually - did you intend to change the source or need `.clone()`?

---

## Broadcasting Rules
<!-- Hebrew: מהמחברת של הפרופסור -->
(From the professor's notebook)

**Conditions for valid Broadcasting:**
When going through dimensions **right-to-left**, for each pair of dimensions:
1. **Equal** -> element-wise operation
2. **One of them is 1** -> singleton dimension is duplicated to match
3. **One doesn't exist** -> dimension of 1 is added on left (`unsqueeze(0)`)

```python
# Valid examples:
a = torch.randn(5, 7, 1, 8, 3)
b = torch.randn(8, 3)        # b becomes (1,1,1,8,3)
(a * b).shape                 # -> (5, 7, 1, 8, 3)

# Invalid examples:
a = torch.randn(5, 7, 1, 8, 1)
b = torch.randn(7, 3, 8, 5)
# Error! dimension 7 doesn't match 1 and isn't equal to 7 (from correct direction)
```

### Mean on Different Dimensions (Critical to Understand!)

batch dimensions: `[Batch, Channels, Rows, Cols]`

```python
batch_t = torch.randn(2, 3, 5, 5)  # 2 images, 3 channels, 5x5

print(f"original: {batch_t.shape}")           # [2, 3, 5, 5]
print(f"mean(0): {batch_t.mean(0).shape}")    # [3, 5, 5] - average across images
print(f"mean(1): {batch_t.mean(1).shape}")    # [2, 5, 5] - average across channels
print(f"mean(2): {batch_t.mean(2).shape}")    # [2, 3, 5] - average across rows
print(f"mean(3): {batch_t.mean(3).shape}")    # [2, 3, 5] - average across cols

# CRITICAL: Use NEGATIVE indices for batch-agnostic code!
img_t = torch.randn(3, 5, 5)       # Single image
batch_t = torch.randn(2, 3, 5, 5)  # Batch

# Both work identically:
img_t.mean(-3)     # Average over channels -> [5, 5]
batch_t.mean(-3)   # Average over channels -> [2, 5, 5]
```

---

## Tensor Serialization

<!-- Hebrew: שמירה וטעינה -->
(Saving and Loading)

### Measuring Tensor Size in Memory

```python
data = torch.randint(1000, (200, 1000, 1000))
size_gb = (data.nelement() * data.element_size()) / 1024**3
print(f"Size: {size_gb:.2f} GB")
```

### 1. PyTorch Native (Recommended!)

```python
# Save
torch.save(tensor, 'data.pt')
torch.save(tensor, 'data.t')  # any extension works

# Load
tensor = torch.load('data.pt')
```

### 2. Pickle

```python
import pickle

# Regular pickle
with open('data.pickle', 'wb') as f:
    pickle.dump(tensor, f, protocol=pickle.HIGHEST_PROTOCOL)

with open('data.pickle', 'rb') as f:
    tensor = pickle.load(f)

# GZIP compressed (slow but small)
import gzip
with gzip.open('data.pickle.gz', 'wb') as f:
    pickle.dump(tensor, f, protocol=pickle.HIGHEST_PROTOCOL)

# BZ2 compressed (more compact than gzip)
import bz2
with bz2.BZ2File('data.pickle.bz2', 'wb') as f:
    pickle.dump(tensor, f, protocol=pickle.HIGHEST_PROTOCOL)
```

### 3. NumPy Format

```python
import numpy as np

# Binary (fast, uncompressed)
np.save('data.npy', tensor.numpy())
tensor = torch.from_numpy(np.load('data.npy'))

# Compressed (npz) - can save multiple tensors!
np.savez_compressed('data.npz', data=tensor.numpy())
npz = np.load('data.npz')
tensor = torch.from_numpy(npz[list(npz.keys())[0]])
```

### 4. HDF5 (For Very Large Data)

```bash
pip install h5py
```

```python
import h5py

# Save
with h5py.File('data.hdf5', 'w') as f:
    f.create_dataset('data', data=tensor.numpy())

# Load - advantage: can load partial data!
with h5py.File('data.hdf5', 'r') as f:
    dset = f['data']  # Data stays on disk!
    tensor = torch.tensor(dset)  # Load all
    partial = torch.tensor(dset[1, 10:20, 40:50])  # Load subset!
```

### 5. SQLite (For Structured Data)

```python
import sqlite3

# Create table
with sqlite3.connect('db.sqlite') as conn:
    conn.execute('''
        CREATE TABLE IF NOT EXISTS features (
            id INT PRIMARY KEY,
            value1 REAL,
            value2 REAL
        )
    ''')

# Insert data
with sqlite3.connect('db.sqlite') as conn:
    for i, row in enumerate(data):
        conn.execute(f"INSERT INTO features VALUES ({i}, {row[0]}, {row[1]})")

# Query
with sqlite3.connect('db.sqlite') as conn:
    cursor = conn.execute("SELECT * FROM features WHERE id < 10")
    for row in cursor:
        print(row)
```

### 6. SqliteDict (Key-Value Storage)

```bash
pip install sqlitedict
```

```python
from sqlitedict import SqliteDict
import numpy as np
import torch

# Save (MUST call commit!)
with SqliteDict('storage.sqlite') as db:
    db['model_weights'] = torch.randn(100, 100)
    db['hyperparams'] = {'lr': 0.001, 'epochs': 50}
    db['features'] = np.random.rand(1000, 10)
    db.commit()  # CRITICAL: Without this, nothing is saved!

# Load
with SqliteDict('storage.sqlite') as db:
    weights = db['model_weights']
    params = db['hyperparams']

# Autocommit mode (simpler but less efficient)
with SqliteDict('storage.sqlite', autocommit=True) as db:
    db['counter'] = 0
    # No need to call commit()
```

**Warning:** `SqliteDict` does NOT support multiprocessing!

### Format Comparison

| Format | Speed | Size | Partial Load | Multi-Tensor | Notes |
|--------|-------|------|--------------|--------------|-------|
| `torch.save` | Fast | Large | No | Yes | Best for models |
| `pickle` | Fast | Large | No | No | Standard Python |
| `pickle+gzip` | Slow | Small | No | No | Good compression |
| `pickle+bz2` | Slowest | Smallest | No | No | Best compression |
| `np.save` | Fast | Large | No | No | NumPy native |
| `np.savez_compressed` | Medium | Medium | No | Yes | Multiple arrays |
| **HDF5** | Medium | Large | Yes | Yes | Best for huge data |
| SQLite | Slow | Large | Yes | Yes | Structured queries |

### JSON is NOT an option for tensors!

```python
# DON'T DO THIS - extremely slow and huge files!
import json
with open('data.json', 'w') as f:
    json.dump(tensor.tolist(), f)  # Terrible idea!
```

---

## Advanced: Storage, Views & Memory Management

### Understanding Storage

Every tensor is a **view** into a contiguous 1D storage:

```python
a = torch.arange(12, dtype=torch.int16)
# tensor([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11])

a.storage()           # The underlying 1D array
a.storage().size()    # 12 elements
a.storage().element_size()  # 2 bytes (int16)
```

### Tensor Metadata: stride, offset

```python
points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
# Shape: [3, 2]

points.stride()         # (2, 1) - jump 2 to next row, 1 to next col
points.storage_offset() # 0 - starts at beginning of storage

# Get second row
second_point = points[1]
second_point.storage_offset()  # 2 - starts at index 2 in storage
second_point.stride()          # (1,) - contiguous elements

# Column slice
x = points[:, 1]
x.stride()  # (2,) - elements are 2 apart in storage!
```

### CRITICAL: Slices Share Memory!

```python
points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])

second_point = points[1]
second_point[0] = -5  # MODIFIES ORIGINAL!

print(points)
# tensor([[ 4.,  1.],
#         [-5.,  3.],  <- Changed!
#         [ 2.,  1.]])
```

**To create independent copy:**
```python
second_point_copy = points[1].clone()  # New storage!
second_point_copy[0] = 99
print(points[1])  # Still [-5., 3.] - unchanged
```

### Transpose: .t() vs .transpose() vs .permute()

```python
# 2D: .t() shortcut
points = torch.randn(3, 2)
points_t = points.t()  # Same as transpose(0, 1)

# CRITICAL: Same storage!
points.storage().data_ptr() == points_t.storage().data_ptr()  # True!
points.stride()    # (2, 1)
points_t.stride()  # (1, 2) - just changed interpretation!

# ND: .transpose(dim1, dim2)
some_t = torch.randn(3, 4, 5)
transposed = some_t.transpose(0, 2)  # Swap dims 0 and 2
# Shape: [5, 4, 3]

# Multiple swaps: .permute()
some_t.permute(2, 0, 1)  # [3,4,5] -> [5,3,4]
```

### Contiguous Memory

**Definition:** Tensor is contiguous if values are stored right-to-left in memory (stride is descending).

```python
some_t = torch.randn(3, 4, 5)
some_t.stride()        # (20, 5, 1) - descending -> contiguous
some_t.is_contiguous() # True

transposed = some_t.transpose(0, 2)
transposed.stride()        # (1, 5, 20) - NOT descending!
transposed.is_contiguous() # False
```

**Why it matters:** Some operations require contiguous memory!

```python
# Make contiguous (creates new storage if needed)
transposed_contig = transposed.contiguous()
transposed_contig.is_contiguous()  # True

# Different memory now!
some_t.data_ptr() != transposed_contig.data_ptr()  # True
```

### view vs reshape

| Operation | Contiguous Required? | May Copy? |
|-----------|---------------------|-----------|
| `.view()` | Yes | Never |
| `.reshape()` | No | If needed |

```python
some_t = torch.randn(3, 4, 5)

# view: only works on contiguous tensors
some_t.view(12, 5)      # OK - contiguous
some_t.view(-1, 4)      # OK - -1 infers dimension

transposed = some_t.transpose(0, 1)  # Not contiguous!
# transposed.view(-1, 4)  # ERROR!

# reshape: works on non-contiguous (may copy!)
transposed.reshape(-1, 4)  # OK - makes copy internally

# Check if memory changed:
some_t.storage().data_ptr()                    # Same
some_t.view(12, 5).storage().data_ptr()        # Same
transposed.reshape(-1, 4).storage().data_ptr() # DIFFERENT! (copied)
```

### NumPy <-> PyTorch: Shared Memory!

```python
import numpy as np

# Tensor -> NumPy (SHARED memory!)
data_t = torch.linspace(0, 100, 11)
data_n = data_t.numpy()

data_n[0] = 88  # Modifies BOTH!
print(data_t[0])  # 88.0

# NumPy -> Tensor (SHARED memory!)
data_n = np.linspace(0, 100, 11)
data_t = torch.from_numpy(data_n)  # <- Use this!

data_t[0] = 45  # Modifies BOTH!
print(data_n[0])  # 45.0

# torch.Tensor() creates COPY (different memory!)
data_t2 = torch.Tensor(data_n)  # New storage!
data_t2[0] = 999
print(data_n[0])  # Still 45.0

# Verify memory addresses:
data_n.__array_interface__['data']  # NumPy address
data_t.data_ptr()                    # PyTorch address
# Same when using from_numpy()!
```

---

## GPU Memory Management

### Check System Configuration

```python
torch.cuda.is_available()      # True/False
torch.cuda.device_count()      # Number of GPUs

if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Properties: {torch.cuda.get_device_properties(0)}")
```

### Device Selection Pattern

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using: {device}')
```

### Create Tensor on GPU

```python
# Direct creation on GPU
points_gpu = torch.tensor([[4.0, 1.0], [5.0, 3.0]], device="cuda")
points_gpu = torch.tensor([[4.0, 1.0], [5.0, 3.0]], device="cuda:0")  # Specific GPU

# Move from CPU to GPU
points_gpu = points.to(device="cuda")
points_gpu = points.to(device="cuda", dtype=torch.float64)  # Also convert type
```

### CRITICAL: Operations Must Be on Same Device!

```python
points_cpu = torch.randn(3, 2)
points_gpu = points_cpu.to(device='cuda')

# ERROR: Different devices!
try:
    result = points_gpu * points_cpu
except RuntimeError as e:
    print(e)  # "Expected all tensors to be on the same device"

# Fix: Move to same device
result = points_gpu * points_cpu.to(device='cuda')  # Both on GPU
result = points_gpu.to(device='cpu') * points_cpu   # Both on CPU
```

### GPU Memory Types

| Type | Meaning |
|------|---------|
| **allocated** | Memory actually used by tensors |
| **reserved** | allocated + pre-cached (for performance) |

```python
torch.cuda.memory_allocated(0)  # Bytes used
torch.cuda.memory_reserved(0)   # Bytes reserved

# Human readable
print(f"Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
print(f"Reserved: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")

# Detailed summary
print(torch.cuda.memory_summary())
```

### Free Unused GPU Memory

```python
# Release cached memory (not used by tensors)
torch.cuda.empty_cache()

# Reset peak stats (for monitoring)
torch.cuda.reset_peak_memory_stats()

# Full stats
torch.cuda.memory_stats()
```

### GPU Memory Debugging Pattern

```python
def print_gpu_memory(tag=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        print(f"{tag} - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")

print_gpu_memory("Before")
x = torch.randn(10000, 10000, device='cuda')
print_gpu_memory("After tensor creation")
del x
torch.cuda.empty_cache()
print_gpu_memory("After cleanup")
```

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core training concepts (gradient descent, loss functions) that tensors are used to implement
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Data loading and preprocessing workflows that produce tensors for training

**Related Concepts**
- [Training Patterns](./training_patterns.md) - How to use tensors in complete training loops with DataLoader and optimization
- [Memory Management](./memory_management.md) - Deep dive into tensor storage, contiguity, and GPU memory management
- [Image Preprocessing](../../cnn-vision/reference/image_preprocessing.md) - Tensor operations for image data (NCHW format, normalization)

**Advanced Topics**
- [Debugging Tips](./debugging_tips.md) - Troubleshooting shape mismatches, device errors, and NaN values in tensor operations
- [Convolution Basics](../../cnn-vision/reference/convolution_basics.md) - Specialized tensor operations for convolutional neural networks
