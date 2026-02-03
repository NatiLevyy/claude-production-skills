# PyTorch Tensor Internals & Memory Management
<!-- Source: pytorch_memory.md - Hebrew University Course Material -->
<!-- Hebrew content preserved with comments for context -->

## Table of Contents

1. [When to Use](#when-to-use)
2. [Decision Logic](#decision-logic)
3. [Implementation Steps](#implementation-steps)
4. [Code Template](#code-template)
5. [Key Parameters](#key-parameters)
6. [Troubleshooting](#troubleshooting)
7. [Optimization Tricks](#optimization-tricks)
8. [Advanced Debugging Tools](#advanced-debugging-tools)
9. [Profiling and Hardware Introspection](#profiling--hardware-introspection)
10. [Critical Pitfalls](#critical-pitfalls)
11. [vs Alternatives](#vs-alternatives)
12. [Real Example from Course](#real-example-from-course)
13. [Quick Checklist](#quick-checklist)
14. [GPU Performance Benchmarking](#gpu-performance-benchmarking-course-pattern)
15. [Large CSV Processing in Chunks](#large-csv-processing-in-chunks-memory-efficient)

---

## When to Use
Use when:
<!-- Hebrew: אתה צריך לבצע מניפולציות מורכבות על מימדים -->
- You need to perform complex manipulations on dimensions (`permute`, `transpose`, `reshape`).
<!-- Hebrew: אתה עובד עם דאטה-סטים גדולים וצריך לחסוך בזיכרון -->
- You're working with large datasets and need to save memory (Zero-copy operations).
<!-- Hebrew: אתה נתקל בשגיאות RuntimeError הקשורות ל-Device או Shape -->
- You encounter `RuntimeError` errors related to Device or Shape.

Don't use when:
<!-- Hebrew: אתה משתמש בשכבות סטנדרטיות שמנהלות את זה אוטומטית -->
- You're using standard layers (`nn.Linear`, `nn.Conv2d`) that manage this automatically (unless debugging).

## Decision Logic
<!-- Hebrew: כיצד לשנות צורה של טנסור או להמיר מ-Numpy? -->
Problem: How to reshape a tensor or convert from Numpy?
```
├─ If [Tensor is Contiguous] -> Use `.view()` (fast, no copy).
├─ If [Tensor is NOT Contiguous] -> Use `.reshape()` (safe, copies if needed) or `.contiguous().view()`.
├─ If [Need Numpy to Tensor (Shared Memory)] -> Use `torch.from_numpy()`.
└─ If [Need Numpy to Tensor (Clean Copy)] -> Use `torch.tensor()` (lowercase 't').
```

## Implementation Steps
<!-- Hebrew: בדיקת חומרה -->
1. **Hardware Check:** Verify GPU availability before allocating resources to prevent crashes in portable code.
<!-- Hebrew: ניהול זיכרון ידני -->
2. **Manual Memory Management:** If you perform `slice` or `transpose`, remember you're sharing memory. If you need a separate object - use `clone()`.
<!-- Hebrew: ניקוי -->
3. **Cleanup:** At the end of heavy processing, release "reserved" (Cached) memory on GPU with `torch.cuda.empty_cache()`.

## Code Template
```python
import torch
import numpy as np

# 1. GPU Setup & Memory Check
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    allocated = torch.cuda.memory_allocated(0) / (1024**3)  # GB
    cached = torch.cuda.memory_reserved(0) / (1024**3)      # GB
    print(f"Allocated: {allocated:.2f} GB")
    print(f"Cached: {cached:.2f} GB")

    # Reset stats before measuring specific operation
    torch.cuda.reset_peak_memory_stats(0)

# 2. Efficient Numpy Conversion (Zero-Copy)
data_np = np.linspace(0, 100, 11)
data_shared = torch.from_numpy(data_np)  # Shared memory - changes affect both!

# Verify shared memory
data_np[0] = 999
print(data_shared[0])  # Will print 999!

# For independent copy
data_copy = torch.tensor(data_np)  # Clean copy

# 3. Handling Contiguity & Reshaping
t = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
t_transposed = t.transpose(0, 1)  # Not contiguous anymore!

print(f"Is contiguous: {t_transposed.is_contiguous()}")  # False

if not t_transposed.is_contiguous():
    # Option 1: reshape (safe, copies if needed)
    t_reshaped = t_transposed.reshape(-1, 4)

    # Option 2: make contiguous then view (explicit copy)
    t_fixed = t_transposed.contiguous().view(-1, 4)

    # This would fail:
    # t_transposed.view(-1, 4)  # RuntimeError!

# 4. Moving Between Devices
t_cpu = torch.randn(3, 3)
t_gpu = t_cpu.to(device=device)  # Move to GPU if available

# Mixed device operation - FAILS
try:
    result = t_gpu * t_cpu  # RuntimeError!
except RuntimeError as e:
    print(f"Device mismatch error: {e}")

# Correct way
result = t_gpu * t_cpu.to(device)

# 5. Memory Cleanup
if torch.cuda.is_available():
    torch.cuda.empty_cache()  # Release cached memory

# 6. Advanced Debugging - Verify shared memory
data_np = np.array([1.0, 2.0, 3.0])
data_torch = torch.from_numpy(data_np)

# Prove they share memory
addr_np = data_np.__array_interface__['data'][0]
addr_torch = data_torch.data_ptr()
print(f"Shared memory: {addr_np == addr_torch}")  # Should be True

# Test it
data_np[0] = 999
print(data_torch[0])  # Will print 999!

# 7. Memory calculations
model_params = torch.randn(1000, 1000)
bytes_per_element = model_params.element_size()  # 4 for float32
total_params = model_params.numel()
total_mb = (total_params * bytes_per_element) / (1024**2)
print(f"Model size: {total_mb:.2f} MB")

# 8. Storage access (new API)
t = torch.randn(3, 3)
storage = t.untyped_storage()  # Correct (not .storage()!)
print(f"Storage length: {len(storage)}")
```

## Key Parameters
| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `device` | `'cpu'`, `'cuda'`, `'cuda:0'`, `'cuda:1'` | Must change before performing mathematical operations between two tensors. Multi-GPU: specify specific GPU number. |
| `dtype` | `torch.float32`, `torch.int16`, etc. | When converting to GPU or loading data (e.g., `to(..., dtype=...)`). |
| `memory_format` | `torch.contiguous_format`, `torch.channels_last` | For CNN optimization (channels_last is faster on certain GPUs). |
| `non_blocking` | `True` / `False` | In `.to(device, non_blocking=True)`, enables asynchronous data transfer parallel to computation (Async transfer). |

## Troubleshooting

**Problem:** `RuntimeError: Expected all tensors to be on the same device`
<!-- Hebrew: ניסיון לבצע פעולה (כפל/חיבור) בין טנסור ב-CPU לטנסור ב-GPU -->
- **Cause:** Attempting operation (multiply/add) between CPU tensor and GPU tensor.
- **Fix:** Use `.to(device)` on the mismatched tensor or move everything to the same device at the start of the code.

**Problem:** `RuntimeError: view size is not compatible with input tensor's size and stride`
<!-- Hebrew: הטנסור אינו "רציף" (Contiguous) בזיכרון, לרוב אחרי transpose או permute -->
- **Cause:** Tensor is not "contiguous" in memory, usually after `transpose` or `permute`.
- **Fix:** Replace `.view()` with `.reshape()` (automatic) or add `.contiguous()` before view (explicit).

**Problem:** Changing value in one tensor unexpectedly changes another tensor.
<!-- Hebrew: הטנסורים הם Views שמצביעים לאותו Storage פיזי -->
- **Cause:** Tensors are Views pointing to the same physical `Storage` (happens in Slicing or `from_numpy`).
- **Fix:** Use `.clone()` to create an independent memory copy.

**Problem:** `RuntimeError: CUDA out of memory` despite seemingly having free memory.
<!-- Hebrew: זיכרון "שמור" (Cached/Reserved) שלא שוחרר -->
- **Cause:** "Reserved" (Cached) memory that wasn't released.
- **Fix:** Run `torch.cuda.empty_cache()` and check again. If that doesn't help - reduce batch size.

## Optimization Tricks
<!-- Hebrew: Zero-Copy with Numpy -->
- **Zero-Copy with Numpy:** Use `torch.from_numpy()` instead of `torch.tensor()` to avoid unnecessary duplication of large datasets in RAM. Note: changes affect both!
<!-- Hebrew: Memory Stats Reset -->
- **Memory Stats Reset:** Use `reset_peak_memory_stats()` before running heavy functions to measure exactly how much memory they consume ("Peak Usage").
<!-- Hebrew: Empty Cache -->
- **Empty Cache:** Run `torch.cuda.empty_cache()` if you get OOM (Out Of Memory) errors on GPU despite seemingly having space. This doesn't release occupied memory - only cached.
<!-- Hebrew: Pinned Memory for DataLoader -->
- **Pinned Memory for DataLoader:** Use `pin_memory=True` in DataLoader for faster CPU->GPU transfer.
<!-- Hebrew: Avoid Fragmentation -->
- **Avoid Fragmentation:** Avoid creating many small tensors (under 2MB) on GPU; delete them (`del`) immediately when done. Fragmentation causes OOM even when there's free memory.
- **Pre-allocation & Memory Analysis:** Use `torch.cuda.memory_summary()` to understand memory distribution (Large/Small pool) and detect leaks:
  ```python
  print(torch.cuda.memory_summary(device=0, abbreviated=True))
  ```
- **Async Transfer:** Use `tensor.to(device, non_blocking=True)` to transfer data parallel to computation (requires `pin_memory=True` in DataLoader).

## Advanced Debugging Tools

**Manual Storage Index Calculation (Educational):**
<!-- Hebrew: פונקציה שממחישה איך PyTorch מחשב כתובת זיכרון - שימושי להבנה עמוקה או כתיבת CUDA kernels -->
Function that illustrates how PyTorch calculates memory address - useful for deep understanding or writing CUDA kernels:
```python
def compute_storage_index(tensor, i, j):
    """Calculate physical storage location for 2D tensor element"""
    # Offset + (Row * Row_Stride) + (Col * Col_Stride)
    return (tensor.storage_offset() +
            tensor.stride(0) * i +
            tensor.stride(1) * j)

# Validation - verify calculation matches actual access
points = torch.tensor([[1, 2], [3, 4], [5, 6]])
idx = compute_storage_index(points, 2, 1)
assert points.untyped_storage()[idx] == points[2, 1]
```

**Verify Shared Memory (Deep Debugging):**
<!-- Hebrew: הוכחה סופית ש-NumPy ו-Torch חולקים זיכרון פיזי -->
Final proof that NumPy and Torch share physical memory:
```python
import numpy as np

data_np = np.linspace(0, 100, 11)
data_torch = torch.from_numpy(data_np)

# Compare physical memory addresses
address_numpy = data_np.__array_interface__['data'][0]
address_torch = data_torch.data_ptr()

print(f"NumPy address:  {address_numpy}")
print(f"Torch address:  {address_torch}")
print(f"Same memory:    {address_numpy == address_torch}")  # Should be True!
```

**Element Size for Memory Calculations:**
```python
t = torch.randn(1000, 1000)
print(f"Element size: {t.element_size()} bytes")  # 4 for float32, 8 for float64

# Calculate total memory usage
total_bytes = t.numel() * t.element_size()
total_mb = total_bytes / (1024**2)
print(f"Total memory: {total_mb:.2f} MB")
```

## Profiling & Hardware Introspection

<!-- Hebrew: איפוס סטטיסטיקות לטובת מדידת מקטע קוד -->
**1. Resetting Statistics for Measuring Code Segments (Profiling Specific Code Segments):**
When you want to measure how much memory a specific function or single training loop consumed, without "background noise" from run history:
```python
# Reset peak memory usage counter
torch.cuda.reset_peak_memory_stats()

# ... run your code ...
model_output = model(batch)
loss = criterion(model_output, labels)
loss.backward()

# Now data refers only to the last segment
print(torch.cuda.memory_summary())

# Or for numeric value:
peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
print(f"Peak memory for this segment: {peak_mb:.2f} MB")
```

<!-- Hebrew: שליפת מפרט חומרה דרך קוד -->
**2. Getting Hardware Specs Through Code (Hardware Introspection):**
Critical for writing scalable code (e.g., "if less than 16GB, reduce Batch Size"):
```python
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"Device: {props.name}")
    print(f"Total Memory: {props.total_memory / 1024**3:.1f} GB")
    print(f"Compute Capability: {props.major}.{props.minor}")

    # Adaptive batch size example
    total_gb = props.total_memory / 1024**3
    if total_gb < 8:
        batch_size = 16
    elif total_gb < 16:
        batch_size = 32
    else:
        batch_size = 64
    print(f"Selected batch size: {batch_size}")
```

<!-- Hebrew: חישוב ידני של נפח זיכרון מראש -->
**3. Manual Memory Volume Calculation in Advance (Pre-allocation Sizing):**
Allows calculating in advance whether a huge tensor will fit in memory **before** creating it and causing a crash.

**Formula:** `Memory (Bytes) = NumElements x ElementSize`

```python
# Check element size by dtype
def get_element_size(dtype):
    """Get bytes per element for a dtype without creating a tensor"""
    return torch.tensor([], dtype=dtype).element_size()

# Common size table:
# float32 = 4 bytes, float64 = 8 bytes
# int32 = 4 bytes, int64 = 8 bytes
# float16 = 2 bytes, bfloat16 = 2 bytes

# Calculate required memory before creation
def estimate_tensor_memory(shape, dtype=torch.float32):
    """Estimate memory in MB before creating tensor"""
    num_elements = 1
    for dim in shape:
        num_elements *= dim
    bytes_per_element = get_element_size(dtype)
    total_bytes = num_elements * bytes_per_element
    return total_bytes / (1024**2)  # MB

# Example: Do I have room for a 10000x10000 tensor?
required_mb = estimate_tensor_memory((10000, 10000), torch.float32)
print(f"Required memory: {required_mb:.1f} MB")

if torch.cuda.is_available():
    free_memory = torch.cuda.mem_get_info()[0] / (1024**2)
    print(f"Free GPU memory: {free_memory:.1f} MB")
    if required_mb > free_memory * 0.9:  # 90% threshold
        print("Warning: Tensor may cause OOM!")
```

**Quick Reference - Element Sizes:**
| dtype | Bytes | Use Case |
|-------|-------|----------|
| `float16` / `bfloat16` | 2 | Mixed precision training |
| `float32` | 4 | Default for DL |
| `float64` | 8 | Scientific computing |
| `int32` | 4 | Indices (small datasets) |
| `int64` | 8 | Indices (default) |

**Storage Access (Deprecation Note):**
**Important:** `.storage()` is deprecated. Use `.untyped_storage()` instead:
```python
# Old (deprecated):
# t.storage()[0]

# New (correct):
t.untyped_storage()[0]
```

## Critical Pitfalls

<!-- Hebrew: העתקה סמויה בבנאי -->
**Hidden Copy in Constructor:** `torch.Tensor(numpy_array)` (with capital T) **always copies** memory. This is slow and wasteful if unintended. Use `torch.from_numpy()` or `torch.tensor()` (lowercase).

<!-- Hebrew: תופעות לוואי ב-Slicing -->
**Side Effects in Slicing:** Slicing like `x = tensor[:, 1]` doesn't create new memory. Changes in `x` will change the original `tensor`. This also applies to `transpose()`, `permute()`, and indexing.

<!-- Hebrew: from_numpy Shared Memory -->
**from_numpy Shared Memory:** `torch.from_numpy(arr)` creates **shared memory**. Changes in NumPy array will change the tensor and vice versa! If you don't want this - use `.clone()` immediately. Use `data_ptr()` and `__array_interface__['data']` to verify.

<!-- Hebrew: Deprecated .storage() -->
**Deprecated .storage():** Using `.storage()` is deprecated! Always use `.untyped_storage()` instead. Old code will throw warnings and fail in future versions.

<!-- Hebrew: Device Mismatch Silent Failures -->
**Device Mismatch Silent Failures:** Operations between CPU and GPU always fail with an error, but sometimes the bug is deep in the code. Keep a global `device` variable and use it consistently.

<!-- Hebrew: Transpose .t() רק ל-2D -->
**Transpose .t() only for 2D:** The `.t()` command works **only** on two-dimensional tensors. For multi-dimensional tensors (like batched images with shape `[N,C,H,W]`) you must use `.permute(dims)` or `.transpose(dim0, dim1)`. Using `.t()` on a 3D+ tensor will throw an error.

<!-- Hebrew: empty_cache() אינו משחרר זיכרון תפוס -->
**empty_cache() doesn't release occupied memory:** `torch.cuda.empty_cache()` releases only **cached** memory not in use. If you have tensors still alive - memory won't be released. Need `del tensor` then `empty_cache()`.

## vs Alternatives
| This | Alternative | Prefer This When | Prefer Alt When |
|------|-------------|------------------|-----------------|
| `reshape()` | `view()` | When tensor may be non-contiguous (safer) | When maximum performance needed and tensor is known to be contiguous |
| `from_numpy()` | `tensor()` | When you want to save memory and share data (shared memory) | When you need a clean, independent copy from Numpy |
| `permute()` | `transpose()` | When changing more than 2 dimensions or general order | For simple swap of 2 dimensions (like a matrix) |
| `.to(device)` | `.cuda()` | Portable code that runs on CPU too | When always running on GPU (less common) |
| `torch.save()` | `pickle.dump()` | When saving PyTorch models/tensors (faster, optimized) | When needing compatibility with other non-PyTorch Python libraries |
| `.clone()` | Assignment (`b = a`) | When you want to modify `b` without affecting `a` | When you want just another reference to the same data to save memory |

## Real Example from Course
<!-- Hebrew: ניסיון להכפיל טנסור שנמצא ב-GPU בטנסור שנמצא ב-CPU -->
**Scenario:** Attempting to multiply a GPU tensor by a CPU tensor.
- **Approach:** `points_gpu * points` (where `points` is on CPU).
- **Result:** `RuntimeError: ... found at least two devices, cuda:0 and cpu!`.
- **Lesson:** PyTorch doesn't automatically transfer data between devices. Must compare locations manually: `points_gpu * points.to(device='cuda')`. Tip: Define `device` once and use it consistently.

## Quick Checklist
- [ ] Check `torch.cuda.is_available()` at start of script and define `device`.
- [ ] Use `torch.from_numpy()` for initial data loading (zero-copy).
- [ ] Check `is_contiguous()` before complex `view` operations.
- [ ] Perform `.to(device)` on all tensors before entering model computation.
- [ ] If modifying a tensor created from slicing/indexing/transpose - consider if `.clone()` is needed.
- [ ] Before measuring memory - run `reset_peak_memory_stats()`.
- [ ] If OOM on GPU - try `empty_cache()` and `del` for unused tensors.
- [ ] Use `.untyped_storage()` (not `.storage()` - deprecated!).
- [ ] For debugging shared memory - compare `data_ptr()` with `__array_interface__['data']`.
- [ ] For memory calculations - use `element_size()` * `numel()`.
- [ ] For swapping dimensions in multi-dimensional tensor (3D+) - use `permute()` not `.t()`.

---

## GPU Performance Benchmarking (Course Pattern)

### Critical: GPU Warmup and Synchronization!

**GPU operations are ASYNCHRONOUS!** Without proper synchronization, timing is wrong:

```python
import torch
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using: {device}")

# WARMUP - Must do before timing!
# First GPU operation has overhead (kernel loading, etc.)
torch.sum(torch.rand([100, 100], device=device))  # Warmup!
torch.cuda.synchronize()  # Wait for warmup to complete

# CORRECT timing pattern
start_time = time.time()

# ... your GPU operations here ...
result = torch.mm(torch.randn(1000, 1000, device=device),
                  torch.randn(1000, 1000, device=device))

torch.cuda.synchronize()  # CRITICAL! Wait for GPU to finish
end_time = time.time()

print(f"Time: {end_time - start_time:.4f} seconds")
```

**Without `synchronize()`, timing shows when operations were QUEUED, not COMPLETED!**

### Complete GPU Benchmark Function

```python
import torch
import time
from functools import partial

def test_gpu_performance(computation, gpu_cycles, cpu_cycles, description):
    """
    Compare GPU vs CPU performance for any operation.

    Args:
        computation: Function that takes device='cuda' or 'cpu'
        gpu_cycles: Number of iterations on GPU
        cpu_cycles: Number of iterations on CPU (fewer, it's slower!)
        description: What we're testing

    Returns:
        Dict with benchmarks for both devices
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    benchmarks = {}

    for device in ['cuda', 'cpu']:
        # GPU warmup
        if device == 'cuda':
            torch.sum(torch.rand([100, 100], device='cuda'))
            torch.cuda.synchronize()

        iterations = gpu_cycles if device == 'cuda' else cpu_cycles

        start_time = time.time()
        for i in range(iterations):
            computation(device=device)

        # Must synchronize for accurate GPU timing!
        if device == 'cuda':
            torch.cuda.synchronize()

        end_time = time.time()

        benchmarks[device] = {
            'time': end_time - start_time,
            'iterations': iterations,
            'iterations_per_second': iterations / (end_time - start_time + 1e-8)
        }

        print(f"{description} on {device}:")
        print(f"\t{benchmarks[device]['iterations_per_second']:.2f} iter/sec "
              f"({benchmarks[device]['time']:.2f} sec)")

    speedup = benchmarks['cuda']['iterations_per_second'] / benchmarks['cpu']['iterations_per_second']
    print(f"Speedup: {speedup:.2f}x")

    return benchmarks

# Usage examples:
def matrix_multiplication(size, device):
    a = torch.randn(size, device=device)
    b = torch.randn(size, device=device)
    return torch.mm(a, b)

def convolution_operation(image_size, device):
    image = torch.rand(image_size, device=device)
    kernel = torch.ones(1, 1, 3, 3, device=device)
    return torch.conv2d(image, kernel)

# Run benchmarks
test_gpu_performance(
    computation=partial(matrix_multiplication, size=[1000, 1000]),
    gpu_cycles=10000,
    cpu_cycles=100,  # Fewer for CPU!
    description="Matrix multiplication 1000x1000"
)
```

### GPU Speedup Reference (from course)

| Operation | Size | GPU Speedup |
|-----------|------|-------------|
| Random number generation | 1B elements | **66x** |
| Matrix multiplication | 1000x1000 | **102x** |
| 2D Convolution | 10x1x1000x1000 | **67x** |

**Key insight:** Matrix multiplication sees highest speedup due to parallelism!

### Simple Iteration Benchmark Pattern

```python
def compute(size, iterations, device):
    """Simple benchmark: accumulate random numbers"""
    result = torch.zeros(size, dtype=torch.float32, device=device)
    for i in range(iterations):
        result += torch.rand(size, device=device)
    return result

# CPU
start = time.time()
compute([100, 100, 100], 1000, device="cpu")
cpu_time = time.time() - start

# GPU
torch.cuda.synchronize()  # Warmup sync
start = time.time()
compute([100, 100, 100], 1000000, device="cuda")  # 1000x more iterations!
torch.cuda.synchronize()  # Critical!
gpu_time = time.time() - start

print(f"CPU: {1000/cpu_time:.2f} iter/sec")
print(f"GPU: {1000000/gpu_time:.2f} iter/sec")
```

---

## Large CSV Processing in Chunks (Memory-Efficient)

### Pattern: Filter While Reading

**Problem:** Loading a 10GB CSV crashes with OOM.
**Solution:** Read in chunks, filter, concatenate.

```python
import pandas as pd
import os
from tqdm.auto import tqdm

# Configuration
data_folder = './local_data'
target_file = os.path.join(data_folder, 'filtered_data.csv.zip')
chunk_size = 100000  # Rows per chunk

# Column names (if no header in CSV)
column_names = ['ID', 'UserID', 'Date', 'Value', 'Text']

# Target filter
target_id = 218620

# Check if already processed (caching!)
if not os.path.isfile(target_file):
    filtered_chunks = []

    # chunksize returns an ITERATOR, not a DataFrame!
    reader = pd.read_csv(
        os.path.join(data_folder, 'huge_file.csv.zip'),
        header=None,
        names=column_names,
        low_memory=False,  # More memory but faster
        delimiter='\t',
        chunksize=chunk_size  # <- Key parameter!
    )

    # Process chunks with progress bar
    for chunk in tqdm(reader):
        # Filter in each chunk
        filtered = chunk[chunk['ID'] == target_id]
        if len(filtered) > 0:
            filtered_chunks.append(filtered)

    # Combine all filtered chunks
    result = pd.concat(filtered_chunks)

    # Save for next time (caching)
    result.to_csv(target_file, index=None, compression='infer')
else:
    # Load from cache
    result = pd.read_csv(target_file)

print(f"Loaded {len(result)} rows")
```

### Key Points:

1. **`chunksize` returns iterator** - Loop over it, don't assign directly
2. **Filter INSIDE the loop** - Don't load everything then filter
3. **Cache results** - Check if file exists before processing
4. **tqdm on reader** - Shows progress through file
5. **`compression='infer'`** - Auto-detects .zip, .gz, etc.

### Memory Estimation

```python
# Estimate memory per row
sample_chunk = next(pd.read_csv('file.csv', chunksize=1000))
bytes_per_row = sample_chunk.memory_usage(deep=True).sum() / 1000

total_rows = 10_000_000  # Estimate
total_gb = (total_rows * bytes_per_row) / (1024**3)

print(f"Estimated total size: {total_gb:.2f} GB")

# Recommended chunk_size based on available RAM
available_ram_gb = 8
safe_chunk = int((available_ram_gb * 0.5 * 1024**3) / bytes_per_row)
print(f"Recommended chunk_size: {safe_chunk:,}")
```

---

## See Also

**Prerequisites**
- [Tensors Operations](./tensors_operations.md) - Tensor fundamentals (dtypes, storage, views) that memory management builds upon
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Data loading patterns and chunking strategies for large datasets

**Related Concepts**
- [Optimization](../../deep-learning-core/reference/optimization.md) - Batch size trade-offs and gradient accumulation interact with memory management
- [Training Patterns](./training_patterns.md) - How memory optimization fits into complete training loops
- [Debugging Tips](./debugging_tips.md) - Debugging OOM errors, memory leaks, and device mismatches

**Advanced Topics**
- [Transfer Learning](../../cnn-vision/reference/transfer_learning.md) - Memory-efficient fine-tuning of large pretrained models
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Memory considerations for attention mechanisms and large sequence lengths
- [Chunking Strategies](../../data-pipeline/reference/chunking_strategies.md) - Processing large documents and datasets in memory-efficient chunks
