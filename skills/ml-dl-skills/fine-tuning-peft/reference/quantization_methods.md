# Quantization Methods for LLMs

> Complete guide to model quantization: bitsandbytes, GPTQ, AWQ, GGUF, and when to use each method.

## Table of Contents
1. [Why Quantization?](#why-quantization)
2. [Quantization Fundamentals](#quantization-fundamentals)
3. [bitsandbytes (LLM.int8 and NF4)](#bitsandbytes)
4. [GPTQ: Post-Training Quantization](#gptq-post-training-quantization)
5. [AWQ: Activation-Aware Quantization](#awq-activation-aware-quantization)
6. [GGUF Format for llama.cpp](#gguf-format-for-llamacpp)
7. [Method Comparison](#method-comparison)
8. [VRAM Calculator](#vram-calculator)
9. [Quality vs Speed Tradeoffs](#quality-vs-speed-tradeoffs)
10. [Practical Workflows](#practical-workflows)

---

## Why Quantization?

### The Memory Problem

```
LLM Memory Requirements (fp16):

Model Size    | fp16 (2 bytes/param) | fp32 (4 bytes/param)
--------------|----------------------|---------------------
7B params     | 14 GB                | 28 GB
13B params    | 26 GB                | 52 GB
33B params    | 66 GB                | 132 GB
70B params    | 140 GB               | 280 GB

Consumer GPUs:
- RTX 3090:  24 GB    -> Can fit 7B fp16 (barely)
- RTX 4090:  24 GB    -> Same constraint
- A100:      80 GB    -> Can fit 33B fp16

Quantization lets us run LARGER models on SMALLER hardware!
```

### Quantization in One Sentence

```
Quantization = Reduce the precision of model weights
               from 16-bit floats to 8-bit or 4-bit integers

7B model at fp16:  14 GB  ->  7B at int8: 7 GB  ->  7B at int4: 3.5 GB
                               (2x smaller)           (4x smaller)
```

---

## Quantization Fundamentals

### How Quantization Works

```
Float16 Value:         Quantized INT8 Value:
  3.14159...       ->        3
  2.71828...       ->        3
  0.00012...       ->        0
  -1.4142...       ->       -1

Process:
1. Find min/max of weight group (e.g., block of 64 weights)
2. Map float range to integer range [0, 255] or [-128, 127]
3. Store scale and zero-point for dequantization
4. At inference: dequantize -> compute -> requantize

Formula:
  quantized = round((float_val - zero_point) / scale)
  dequantized = quantized * scale + zero_point
```

### Quantization Granularity

```
Per-Tensor:  One scale for entire weight matrix
             Least overhead, lowest precision

Per-Channel: One scale per output channel
             Good balance of overhead and precision

Per-Group:   One scale per group of N weights (e.g., 64 or 128)
             Highest precision, most overhead
             Used by GPTQ, AWQ, bitsandbytes
```

---

## bitsandbytes

### Overview

```
bitsandbytes (by Tim Dettmers):
- Integrated directly into HuggingFace Transformers
- No calibration data needed (zero-shot quantization)
- Two modes: LLM.int8() (8-bit) and NF4 (4-bit)
- Primary use: QLoRA fine-tuning and memory-efficient inference
- Simple to use: just add quantization_config to from_pretrained
```

### 8-bit Quantization (LLM.int8)

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# 8-bit loading -- simple and effective
bnb_config_8bit = BitsAndBytesConfig(
    load_in_8bit=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config_8bit,
    device_map="auto",
)
# VRAM: ~7 GB instead of ~14 GB
# Quality: Negligible degradation for most tasks
```

### 4-bit NF4 Quantization (for QLoRA)

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# 4-bit NF4 -- optimal for fine-tuning with QLoRA
bnb_config_4bit = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # NormalFloat4 (better than fp4)
    bnb_4bit_compute_dtype=torch.bfloat16, # Compute precision
    bnb_4bit_use_double_quant=True,        # Quantize the quantization constants
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config_4bit,
    device_map="auto",
)
# VRAM: ~4 GB base model
# Quality: Small degradation, excellent for QLoRA fine-tuning
```

### LLM.int8() Mixed-Precision Trick

```
Key Innovation: Not all weights are quantized the same way!

LLM.int8() detects outlier features (values > 6.0) in activations
and keeps them in fp16, while quantizing the rest to int8.

Without outlier handling:          With outlier handling (LLM.int8):
  All weights -> int8              Normal weights -> int8  (99.9%)
  Quality drops significantly      Outlier weights -> fp16 (0.1%)
                                   Quality preserved!
```

---

## GPTQ: Post-Training Quantization

### Overview

```
GPTQ (Frantar et al., 2022):
- Post-training quantization (no fine-tuning needed)
- Requires calibration data (128-256 samples typical)
- Produces static quantized model (fast inference)
- Best for: Pure inference, deployment
- Typically 3-bit or 4-bit quantization
- GPU-optimized kernels (ExLlama, Marlin)
```

### How GPTQ Works

```
GPTQ Algorithm:
1. Load pretrained model in fp16
2. Pass calibration data through each layer
3. For each layer, solve: "What int4 weights minimize output error?"
4. Use second-order information (Hessian) to quantize optimally
5. Process columns one at a time, compensating for errors

Column-by-column Quantization:
  Layer weights: [w1, w2, w3, ..., wN]

  Step 1: Quantize w1, measure error
  Step 2: Distribute w1's error to remaining columns
  Step 3: Quantize w2 (adjusted), measure error
  ...
  Result: Each column compensates for previous quantization errors
```

### GPTQ with AutoGPTQ

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

# Method 1: Load pre-quantized GPTQ model from Hub
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-GPTQ",     # Pre-quantized model
    device_map="auto",
)

# Method 2: Quantize your own model
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

# Prepare calibration data (128 samples recommended)
calibration_texts = [
    "The capital of France is Paris.",
    "Machine learning is a subset of AI.",
    # ... 126 more diverse examples ...
]
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
calibration_data = [
    tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
    for text in calibration_texts
]

# Configure quantization
quantize_config = BaseQuantizeConfig(
    bits=4,                 # 4-bit quantization
    group_size=128,         # Quantize in groups of 128 weights
    desc_act=True,          # Activation-order quantization (slower but better)
    damp_percent=0.01,      # Dampening for numerical stability
)

# Quantize
model = AutoGPTQForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantize_config=quantize_config,
)
model.quantize(calibration_data)
model.save_quantized("./llama-2-7b-gptq-4bit")
```

### Calibration Data Tips

```
Good Calibration Data:
- 128-256 samples from a diverse dataset
- WikiText-2 and C4 are common choices
- Should represent the domain you will use the model for
- Longer sequences (512-2048 tokens) capture more patterns

Bad Calibration Data:
- Too few samples (<64): Quantization quality drops
- All same domain: Poor generalization
- Very short sequences: Misses long-range patterns
- Training data only: May overfit quantization to training distribution
```

---

## AWQ: Activation-Aware Quantization

### Overview

```
AWQ (Lin et al., 2023):
- Key insight: Not all weights are equally important
- Protects weights that handle large activations
- No backpropagation needed (faster than GPTQ)
- Typically better quality than GPTQ at same bit-width
- Best for: High-quality inference, API serving
```

### How AWQ Differs from GPTQ

```
GPTQ: Minimize weight quantization error
  "Make quantized weights as close to original as possible"

AWQ: Minimize OUTPUT error by protecting important weights
  "Some weights matter more -- keep those accurate"

  Weight importance = magnitude of activations they process

  Example:
  Weight w1 processes small activations (avg 0.01) -> OK to quantize aggressively
  Weight w2 processes large activations (avg 5.0)  -> Keep this precise!

  AWQ scales up important weights before quantization,
  then scales down the output to compensate
```

### AWQ Implementation

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

# Load model for quantization
model_path = "meta-llama/Llama-2-7b-hf"
model = AutoAWQForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Configure AWQ
quant_config = {
    "zero_point": True,     # Use zero-point quantization
    "q_group_size": 128,    # Group size for quantization
    "w_bit": 4,             # 4-bit quantization
    "version": "GEMM",      # Kernel version (GEMM or GEMV)
}

# Quantize (uses calibration data internally)
model.quantize(
    tokenizer,
    quant_config=quant_config,
    calib_data="pileval",   # Built-in calibration dataset
    calib_nsamples=128,
    calib_seqlen=512,
)

# Save quantized model
model.save_quantized("./llama-2-7b-awq")
tokenizer.save_pretrained("./llama-2-7b-awq")
```

### Loading Pre-Quantized AWQ Models

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Many AWQ models available on HuggingFace Hub
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-AWQ",
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("TheBloke/Llama-2-7B-AWQ")

# Use like any other model
inputs = tokenizer("What is deep learning?", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## GGUF Format for llama.cpp

### Overview

```
GGUF (GPT-Generated Unified Format):
- File format designed for llama.cpp inference
- CPU-optimized (runs on laptops without GPU!)
- Various quantization levels in a single format
- Best for: Local/edge deployment, CPU inference, privacy
- Ecosystem: llama.cpp, Ollama, LM Studio, GPT4All
```

### GGUF Quantization Types

| Type | Bits/Weight | Size (7B) | Quality | Speed | Use Case |
|------|------------|-----------|---------|-------|----------|
| **Q2_K** | ~2.6 | ~2.8 GB | Poor | Fastest | Experimentation only |
| **Q3_K_M** | ~3.4 | ~3.5 GB | Acceptable | Fast | Tight memory, casual use |
| **Q4_K_M** | ~4.8 | ~4.4 GB | Good | Good | **Best balance (recommended)** |
| **Q5_K_M** | ~5.5 | ~5.0 GB | Very Good | Medium | Quality-focused |
| **Q6_K** | ~6.6 | ~5.9 GB | Excellent | Slower | Near-lossless |
| **Q8_0** | 8.0 | ~7.2 GB | Near-Perfect | Slowest | Maximum quality |
| **F16** | 16.0 | ~14 GB | Lossless | Baseline | Reference/conversion |

### Converting to GGUF

```python
# Step 1: Convert HuggingFace model to GGUF
# Uses llama.cpp's convert script

# From command line:
# python convert_hf_to_gguf.py ./my-merged-model --outfile model-f16.gguf --outtype f16

# Step 2: Quantize the GGUF file
# ./quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M
```

### Using GGUF Models

```python
# Option 1: llama-cpp-python
from llama_cpp import Llama

llm = Llama(
    model_path="./model-q4_k_m.gguf",
    n_ctx=4096,       # Context window
    n_gpu_layers=35,  # Offload layers to GPU (0 for CPU-only)
    n_threads=8,      # CPU threads
)

output = llm(
    "What is machine learning?",
    max_tokens=256,
    temperature=0.7,
    echo=False,
)
print(output["choices"][0]["text"])

# Option 2: Ollama (simplest)
# ollama run llama2:7b-q4_K_M
```

---

## Method Comparison

### Head-to-Head Comparison

```
+------------------------------------------------------------------+
|              QUANTIZATION METHOD DECISION MATRIX                  |
+------------------------------------------------------------------+
|                                                                    |
|  Need to fine-tune?                                                |
|     YES -> bitsandbytes (QLoRA)                                    |
|     NO  |                                                          |
|         v                                                          |
|  GPU inference or CPU inference?                                   |
|     CPU -> GGUF (llama.cpp / Ollama)                               |
|     GPU |                                                          |
|         v                                                          |
|  Throughput or quality priority?                                   |
|     Throughput -> GPTQ (ExLlama kernels)                           |
|     Quality   -> AWQ                                               |
|                                                                    |
+------------------------------------------------------------------+
```

### Detailed Comparison Table

| Feature | bitsandbytes | GPTQ | AWQ | GGUF |
|---------|-------------|------|-----|------|
| **Primary Use** | Fine-tuning (QLoRA) | GPU inference | GPU inference | CPU/hybrid inference |
| **Calibration** | Not needed | Required (128+ samples) | Required (128+ samples) | Not needed (post-convert) |
| **Quantize Speed** | Instant (on-load) | Slow (hours for 70B) | Medium (faster than GPTQ) | Medium |
| **Inference Speed** | Slower | Fast (ExLlama) | Fast (GEMM kernels) | CPU-optimized |
| **Quality (4-bit)** | Good (NF4) | Good | Best | Good (Q4_K_M) |
| **Fine-tuning** | Yes (primary use) | Limited | No | No |
| **Ecosystem** | HuggingFace | HuggingFace, vLLM | HuggingFace, vLLM | llama.cpp, Ollama |
| **Typical Format** | In-memory only | .safetensors | .safetensors | .gguf |

---

## VRAM Calculator

### Estimation Formulas

```python
def estimate_vram_inference(
    params_billions: float,
    bits: int = 16,
    context_length: int = 2048,
    batch_size: int = 1,
) -> dict:
    """
    Estimate VRAM for inference.

    Args:
        params_billions: Model size in billions of parameters
        bits: Quantization bit-width (4, 8, or 16)
        context_length: Maximum sequence length
        batch_size: Number of concurrent sequences
    """
    # Model weights
    bytes_per_param = bits / 8
    model_gb = params_billions * bytes_per_param

    # KV cache (approximate for transformer models)
    # KV cache per layer: 2 * hidden_dim * context_length * 2 bytes (fp16)
    # Assume hidden_dim ~ params_billions * 600 (rough heuristic)
    hidden_dim = int(params_billions * 600)
    num_layers = int(params_billions * 4.5)  # Rough heuristic
    kv_cache_gb = (2 * hidden_dim * context_length * num_layers * 2 * batch_size) / 1e9

    # Overhead (CUDA kernels, activations)
    overhead_gb = 0.5 + params_billions * 0.1

    total = model_gb + kv_cache_gb + overhead_gb

    return {
        "model_weights_gb": round(model_gb, 1),
        "kv_cache_gb": round(kv_cache_gb, 1),
        "overhead_gb": round(overhead_gb, 1),
        "total_gb": round(total, 1),
    }

# Examples:
print(estimate_vram_inference(7, bits=4))   # ~5-6 GB
print(estimate_vram_inference(7, bits=16))  # ~16-18 GB
print(estimate_vram_inference(70, bits=4))  # ~42-48 GB
```

### Quick Reference Table

| Model | FP16 | INT8 | INT4 (GPTQ/AWQ) | NF4 (QLoRA) |
|-------|------|------|------------------|-------------|
| **7B** | 14 GB | 7 GB | 4 GB | 5 GB* |
| **13B** | 26 GB | 13 GB | 7.5 GB | 9 GB* |
| **33B** | 66 GB | 33 GB | 18 GB | 22 GB* |
| **70B** | 140 GB | 70 GB | 38 GB | 45 GB* |

*QLoRA includes optimizer states and activations for training

---

## Quality vs Speed Tradeoffs

### Perplexity Impact by Method

```
Perplexity on WikiText-2 (lower is better):
Model: LLaMA-2-7B

Method              | Perplexity | Relative to FP16
--------------------|------------|------------------
FP16 (baseline)     | 5.47       | 0%
INT8 (bitsandbytes) | 5.48       | +0.2%
GPTQ-4bit           | 5.63       | +2.9%
AWQ-4bit            | 5.58       | +2.0%
GGUF Q4_K_M         | 5.61       | +2.6%
GGUF Q3_K_M         | 5.89       | +7.7%
GGUF Q2_K           | 6.71       | +22.7%

Takeaway:
- 8-bit: Nearly lossless
- 4-bit: 2-3% degradation (acceptable for most use cases)
- 3-bit: Noticeable degradation
- 2-bit: Significant quality loss (avoid for production)
```

### Inference Speed Comparison

```
Tokens per second on RTX 4090 (LLaMA-2-7B, batch=1):

Method              | Tokens/s  | Relative Speed
--------------------|-----------|----------------
FP16 (baseline)     | 45 t/s    | 1.0x
INT8 (bitsandbytes) | 38 t/s    | 0.84x (slower due to dequantize)
GPTQ-4bit (ExLlama) | 85 t/s    | 1.9x
AWQ-4bit (GEMM)     | 80 t/s    | 1.8x
GGUF Q4_K_M (GPU)   | 70 t/s    | 1.6x
GGUF Q4_K_M (CPU)   | 12 t/s    | 0.27x

Key Insights:
- bitsandbytes is SLOWER than fp16 (designed for training, not inference)
- GPTQ with ExLlama kernels is fastest for GPU inference
- GGUF is the only option for pure CPU inference
```

---

## Practical Workflows

### Workflow 1: Fine-Tune then Deploy

```
Step 1: Fine-tune with QLoRA (bitsandbytes NF4)
  -> Train on your data with 4-bit base model
  -> Save LoRA adapter (~100 MB)

Step 2: Merge adapter into base model
  -> Load base model in fp16
  -> Load and merge LoRA adapter
  -> Save merged model

Step 3: Quantize for deployment
  Option A: GPTQ for GPU serving (vLLM)
  Option B: AWQ for GPU serving (quality focus)
  Option C: GGUF for local/CPU deployment
```

### Workflow 2: Quick Local Deployment

```python
# Fastest path to local inference:
# 1. Find a pre-quantized model on HuggingFace
# 2. Download and run with Ollama or llama.cpp

# Using Ollama (simplest):
# ollama pull llama2:7b-q4_K_M
# ollama run llama2:7b-q4_K_M

# Using llama-cpp-python:
from llama_cpp import Llama

llm = Llama(
    model_path="./models/llama-2-7b.Q4_K_M.gguf",
    n_ctx=4096,
    n_gpu_layers=-1,  # -1 = offload all layers to GPU
)

response = llm.create_chat_completion(
    messages=[{"role": "user", "content": "Explain quantization"}],
    max_tokens=200,
)
print(response["choices"][0]["message"]["content"])
```

### Workflow 3: Production API Serving

```python
# vLLM with GPTQ or AWQ for high-throughput serving

# Start vLLM server:
# python -m vllm.entrypoints.openai.api_server \
#     --model TheBloke/Llama-2-7B-AWQ \
#     --quantization awq \
#     --max-model-len 4096 \
#     --gpu-memory-utilization 0.9

# Client code (OpenAI-compatible API):
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

response = client.chat.completions.create(
    model="TheBloke/Llama-2-7B-AWQ",
    messages=[{"role": "user", "content": "What is quantization?"}],
    max_tokens=200,
)
print(response.choices[0].message.content)
```

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core concepts of model precision and computation
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization fundamentals
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Understanding model layer structure

**Related Concepts**
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - Model landscape and deployment options
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Loading quantized models from the Hub

**Within This Skill**
- [LoRA & QLoRA](lora_qlora.md) - QLoRA fine-tuning uses bitsandbytes 4-bit
- [Dataset Preparation](dataset_preparation.md) - Calibration data for GPTQ/AWQ
- [Training Recipes](training_recipes.md) - End-to-end fine-tuning with quantized models
