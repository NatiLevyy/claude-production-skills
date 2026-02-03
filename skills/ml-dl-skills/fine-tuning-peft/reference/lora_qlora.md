# LoRA & QLoRA: Parameter-Efficient Fine-Tuning

> Deep dive into Low-Rank Adaptation and its quantized variant for efficient LLM fine-tuning.

## Table of Contents
1. [LoRA Architecture](#lora-architecture)
2. [Mathematical Intuition](#mathematical-intuition)
3. [Choosing Rank and Alpha](#choosing-rank-and-alpha)
4. [Target Modules by Architecture](#target-modules-by-architecture)
5. [QLoRA: Quantized LoRA](#qlora-quantized-lora)
6. [Implementation with PEFT](#implementation-with-peft)
7. [Merging Strategies](#merging-strategies)
8. [Multi-Adapter Serving](#multi-adapter-serving)
9. [Troubleshooting](#troubleshooting)

---

## LoRA Architecture

### The Core Idea

```
Full Fine-Tuning Problem:
- LLaMA-7B has ~7 billion parameters
- Full fine-tuning requires updating ALL of them
- Needs multiple copies of the model in memory
- Impractical for most hardware

LoRA Solution:
- Freeze the original pretrained weights
- Inject small trainable low-rank matrices
- Train only 0.1-1% of original parameters
- Same quality, fraction of the cost
```

### How LoRA Works

```
Standard Linear Layer:         LoRA-Augmented Layer:

     W (d x d)                    W (frozen) + BA
                                       |
Input ----> [W] ----> Output     Input --+--> [W (frozen)] --+--> Output
                                         |                    |
                                         +--> [A] -> [B] ----+
                                              r x d   d x r
                                              (trainable)

W_original stays frozen (no gradients)
A and B are small trainable matrices
Output = W*x + B*A*x
```

### LoRA Decomposition

```python
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    """
    LoRA-augmented linear layer.

    Instead of training W (d_in x d_out), we train:
    - A: (d_in x r)   -- down-projection
    - B: (r x d_out)  -- up-projection
    where r << min(d_in, d_out)

    Parameter savings:
    - Original: d_in * d_out (e.g., 4096 * 4096 = 16.7M)
    - LoRA: d_in * r + r * d_out (e.g., 4096 * 16 + 16 * 4096 = 131K)
    - Ratio: ~0.8% of original parameters!
    """
    def __init__(self, original_layer, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.original = original_layer
        self.original.weight.requires_grad = False  # Freeze

        d_in = original_layer.in_features
        d_out = original_layer.out_features

        # Low-rank matrices
        self.A = nn.Parameter(torch.randn(d_in, r) * 0.01)
        self.B = nn.Parameter(torch.zeros(r, d_out))  # Zero-init B

        # Scaling factor
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Original frozen path + LoRA path
        original_output = self.original(x)
        lora_output = self.dropout(x) @ self.A @ self.B * self.scaling
        return original_output + lora_output
```

---

## Mathematical Intuition

### Why Low-Rank Works

```
Key Insight (Aghajanyan et al., 2020):
- Pretrained models have LOW INTRINSIC DIMENSIONALITY
- Weight updates during fine-tuning live in a low-dimensional subspace
- We don't need the full d x d update matrix

Visualization:
  Full weight update (delta W):        Low-rank approximation:

  [x x x x x x x x]                   [a]
  [x x x x x x x x]                   [b]   [p q r s t u v w]
  [x x x x x x x x]     approx=       [c] @
  [x x x x x x x x]                   [d]
  [x x x x x x x x]
  [x x x x x x x x]                 (6x1) @ (1x8) = rank-1 approx

  36 parameters                        6 + 8 = 14 parameters
```

### Scaling Factor (alpha / r)

```
The scaling factor controls the magnitude of LoRA updates:

output = W*x + (alpha / r) * B*A*x
                 ^^^^^^^^^
                 scaling factor

Why scale?
- Without scaling, changing r changes the magnitude of updates
- alpha/r normalizes: doubling r halves per-element contribution
- Keeps learning dynamics stable across different r values

Rule of thumb:
- alpha = 2 * r is a common starting point
- alpha = r means scaling = 1 (no change)
- Higher alpha = stronger LoRA influence
```

---

## Choosing Rank and Alpha

### Rank (r) Selection Guide

| Rank (r) | Parameters (4096-dim) | Use Case | Quality |
|-----------|----------------------|----------|---------|
| **4** | ~33K per layer | Simple style transfer, chat format | Good for narrow tasks |
| **8** | ~66K per layer | Single-domain instruction tuning | Strong baseline |
| **16** | ~131K per layer | General instruction following | Recommended default |
| **32** | ~262K per layer | Complex reasoning, code generation | Near full fine-tune |
| **64** | ~524K per layer | Multi-task, large dataset | Diminishing returns |
| **128+** | ~1M+ per layer | Research only | Often overfits |

### Decision Framework

```
How to choose r:

1. Start with r=16 (safe default for most tasks)
2. If model underfits (training loss stays high):
   -> Increase r to 32 or 64
3. If model overfits (val loss diverges from train):
   -> Decrease r to 8 or 4
4. If dataset is small (<1K examples):
   -> Use r=8, higher dropout (0.1)
5. If dataset is large (>50K examples):
   -> r=32 is justified, lower dropout (0.05)
```

### Alpha Selection

```python
# Common alpha configurations:
configs = {
    "conservative": {"r": 16, "alpha": 16},   # scaling = 1.0
    "recommended":  {"r": 16, "alpha": 32},   # scaling = 2.0
    "aggressive":   {"r": 16, "alpha": 64},   # scaling = 4.0
}

# Best practice: set alpha = 2 * r, then tune learning rate
# Higher alpha + lower LR ~ Lower alpha + higher LR
```

---

## Target Modules by Architecture

### Which Layers to Apply LoRA

```
Not all layers benefit equally from LoRA.
Attention layers capture the most task-specific behavior.

Layer Priority (highest to lowest impact):
1. Query (q_proj) and Value (v_proj) projections  -- ALWAYS include
2. Key (k_proj) projection                        -- Usually include
3. Output projection (o_proj)                     -- Include if budget allows
4. MLP layers (gate_proj, up_proj, down_proj)     -- For complex tasks
5. Embedding layers                               -- Rarely needed
```

### Architecture-Specific Modules

```python
# LLaMA / LLaMA-2 / LLaMA-3
target_modules_llama = [
    "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
    "gate_proj", "up_proj", "down_proj",       # MLP (optional)
]

# Mistral / Mixtral
target_modules_mistral = [
    "q_proj", "k_proj", "v_proj", "o_proj",  # Same as LLaMA
    "gate_proj", "up_proj", "down_proj",
]

# GPT-2 / GPT-NeoX
target_modules_gpt = [
    "c_attn",      # Combined Q/K/V projection
    "c_proj",      # Output projection
    "c_fc",        # MLP (optional)
]

# Phi-2 / Phi-3
target_modules_phi = [
    "q_proj", "k_proj", "v_proj", "dense",   # Attention
    "fc1", "fc2",                              # MLP
]

# Gemma
target_modules_gemma = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
```

### Minimal vs Full LoRA

```python
from peft import LoraConfig

# Minimal: Attention only (fastest training, least params)
config_minimal = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

# Full: All linear layers (best quality, more params)
config_full = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules="all-linear",  # PEFT shortcut for all nn.Linear
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)
```

---

## QLoRA: Quantized LoRA

### What is QLoRA?

```
QLoRA (Dettmers et al., 2023) combines three innovations:

1. NF4 Quantization: Base model stored in 4-bit NormalFloat format
2. Double Quantization: Quantization constants are also quantized
3. Paged Optimizers: Graceful memory management with CPU offloading

Result: Fine-tune a 65B model on a single 48GB GPU!

Memory Comparison (LLaMA-7B):
+-------------------------------+----------------+
| Method                        | VRAM Required  |
+-------------------------------+----------------+
| Full Fine-Tuning (fp32)       | ~112 GB        |
| Full Fine-Tuning (fp16)       | ~56 GB         |
| LoRA (fp16 base)              | ~28 GB         |
| QLoRA (4-bit base + LoRA)     | ~6 GB          |
+-------------------------------+----------------+
```

### NF4 (NormalFloat 4-bit) Quantization

```
Why NF4 instead of regular INT4?

NF4 Insight: Neural network weights follow a normal distribution.
NF4 places quantization levels optimally for this distribution.

Regular INT4:    Evenly spaced bins (wastes precision in tails)
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  -8  -7  -6  -5  -4  -3  -2  -1   0   1   2   3   4   5   6   7

NF4:            Bins concentrated where most weights fall
  |--|-|-||||||||||-|-|--|
  More bins near zero (where most weights are)
  Fewer bins in tails (sparse region)

Result: Better precision per bit for neural network weights
```

### Double Quantization

```
Standard Quantization:
  - Each block of 64 weights shares a fp32 scaling constant
  - These constants add 0.5 bits per parameter overhead

Double Quantization:
  - Quantize the scaling constants themselves to 8-bit
  - Reduces overhead from 0.5 bits to 0.127 bits per parameter
  - Saves ~0.37 bits per parameter (3 GB for a 65B model!)
```

### QLoRA Implementation

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Step 1: Configure 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # NormalFloat 4-bit
    bnb_4bit_compute_dtype=torch.bfloat16, # Compute in bf16
    bnb_4bit_use_double_quant=True,       # Double quantization
)

# Step 2: Load quantized model
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

# Step 3: Prepare model for k-bit training
model = prepare_model_for_kbit_training(model)

# Step 4: Add LoRA adapters
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Output: trainable params: 33,554,432 || all params: 6,738,415,616 || 0.50%
```

---

## Implementation with PEFT

### Complete LoRA Setup

```python
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    TaskType,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load base model
model_name = "meta-llama/Llama-2-7b-hf"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# Configure LoRA
config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    modules_to_save=["lm_head"],  # Optionally train the head too
)

# Apply LoRA
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

### Saving and Loading LoRA Adapters

```python
# Save adapter (only the small LoRA weights, NOT the full model)
model.save_pretrained("./my-lora-adapter")
# This creates: adapter_config.json + adapter_model.safetensors (~50-200 MB)

# Load adapter onto base model
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, "./my-lora-adapter")

# Inference
model.eval()
inputs = tokenizer("What is machine learning?", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Merging Strategies

### Merge LoRA into Base Model

```python
# After training, merge LoRA weights permanently into the base model
# This eliminates the adapter overhead at inference time

# Method 1: merge_and_unload (recommended)
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged-model")
tokenizer.save_pretrained("./merged-model")
# Result: A full model with LoRA changes baked in, no PEFT dependency needed

# Method 2: Merge without unloading (keep PEFT wrapper)
model = model.merge_adapter()  # Merges but keeps adapter structure
```

### When to Merge vs Keep Separate

```
Keep Separate (adapter files):
- Serving multiple adapters from one base model
- Need to switch between tasks at runtime
- Storage-constrained (adapters are ~100MB vs 14GB full model)
- Want to easily remove or update fine-tuning

Merge into Base:
- Deploying single-purpose model
- Need maximum inference speed (no adapter overhead)
- Converting to GGUF/GPTQ for local inference
- Sharing a complete model on HuggingFace Hub
```

### Multi-LoRA Merging

```python
# Merge multiple LoRA adapters (e.g., combine skills)
# WARNING: Quality may degrade - always evaluate after merging

from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("base-model")

# Load first adapter
model = PeftModel.from_pretrained(base, "./lora-coding")
model = model.merge_and_unload()

# Load second adapter on top of merged model
model = PeftModel.from_pretrained(model, "./lora-math")
model = model.merge_and_unload()

# The model now has both coding and math capabilities (in theory)
# In practice, weighted merging (TIES, DARE) works better
```

---

## Multi-Adapter Serving

### Serving Multiple LoRA Adapters

```python
# Load base model once, swap adapters per request
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# Load multiple adapters
model = PeftModel.from_pretrained(base_model, "./lora-coding", adapter_name="coding")
model.load_adapter("./lora-medical", adapter_name="medical")
model.load_adapter("./lora-legal", adapter_name="legal")

# Switch between adapters at inference time
model.set_adapter("coding")
# ... generate coding response ...

model.set_adapter("medical")
# ... generate medical response ...
```

### Production Multi-Adapter Architecture

```
Multi-Adapter Serving Pattern:

                    +---> [LoRA: Coding]  --+
                    |                        |
User Request ---> Router ---> [LoRA: Medical] --+--> Response
                    |                        |
                    +---> [LoRA: Legal]   --+

                    Single Base Model in GPU Memory
                    Adapters: ~100MB each (hot-swappable)

Frameworks:
- vLLM: Native multi-LoRA support
- LoRAX: Specialized multi-adapter serving
- Text Generation Inference (TGI): HuggingFace's solution
```

---

## Troubleshooting

### Common Issues

| Problem | Cause | Solution |
|---------|-------|----------|
| Training loss not decreasing | r too small or LR too low | Increase r to 32, or increase LR by 2x |
| Model outputs gibberish | Tokenizer mismatch or no pad token | Set `tokenizer.pad_token = tokenizer.eos_token` |
| OOM during QLoRA | Batch size too large | Reduce batch to 1, use gradient accumulation |
| Merged model quality differs | Precision loss during merge | Merge in fp16/bf16, not fp32 |
| Adapter won't load | PEFT version mismatch | Ensure same PEFT version for save/load |

### VRAM Estimation Formula

```
QLoRA VRAM (approximate):
  Base model (4-bit): params_billions * 0.5 GB
  LoRA adapters:      params_billions * r/4096 * 0.01 GB
  Optimizer states:   ~2x LoRA size
  Activations:        batch_size * seq_len * hidden_dim * 2 bytes

Example (LLaMA-7B, r=16, batch=4, seq=2048):
  Base: 7 * 0.5 = 3.5 GB
  LoRA: ~0.1 GB
  Optimizer: ~0.2 GB
  Activations: ~2 GB
  Total: ~6 GB
```

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core training concepts underlying fine-tuning
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Understanding the layers LoRA modifies
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization fundamentals

**Related Concepts**
- [Optimization](../../deep-learning-core/reference/optimization.md) - Learning rate and optimizer strategies for LoRA training
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Loading and using pretrained models
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - Model landscape and selection

**Within This Skill**
- [Quantization Methods](quantization_methods.md) - Deep dive into 4-bit and 8-bit quantization
- [Dataset Preparation](dataset_preparation.md) - Preparing data for fine-tuning
- [Training Recipes](training_recipes.md) - End-to-end fine-tuning workflows
