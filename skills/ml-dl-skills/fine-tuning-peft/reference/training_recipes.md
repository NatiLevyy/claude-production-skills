# Training Recipes for LLM Fine-Tuning

> End-to-end fine-tuning recipes: SFT with TRL, Unsloth, Axolotl, and practical training configurations.

## Table of Contents
1. [SFT with TRL: Full Walkthrough](#sft-with-trl-full-walkthrough)
2. [Unsloth for 2x Speed](#unsloth-for-2x-speed)
3. [Axolotl Configuration](#axolotl-configuration)
4. [LoRA Training Tips](#lora-training-tips)
5. [Training Configs by Model Size](#training-configs-by-model-size)
6. [Loss Curve Interpretation](#loss-curve-interpretation)
7. [When to Stop Training](#when-to-stop-training)
8. [Common Failures and Fixes](#common-failures-and-fixes)
9. [Post-Training Evaluation](#post-training-evaluation)

---

## SFT with TRL: Full Walkthrough

### Complete QLoRA Fine-Tuning Recipe

```python
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

# ============================================================
# Step 1: Load and prepare the model
# ============================================================

model_name = "meta-llama/Llama-2-7b-hf"

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# Load model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    attn_implementation="flash_attention_2",  # Use Flash Attention if available
)
model = prepare_model_for_kbit_training(model)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ============================================================
# Step 2: Configure LoRA
# ============================================================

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

# ============================================================
# Step 3: Load and format dataset
# ============================================================

dataset = load_dataset("tatsu-lab/alpaca", split="train")

def format_instruction(sample):
    """Format dataset samples into instruction format."""
    if sample["input"].strip():
        text = f"""### Instruction:
{sample['instruction']}

### Input:
{sample['input']}

### Response:
{sample['output']}{tokenizer.eos_token}"""
    else:
        text = f"""### Instruction:
{sample['instruction']}

### Response:
{sample['output']}{tokenizer.eos_token}"""
    return {"text": text}

dataset = dataset.map(format_instruction)

# ============================================================
# Step 4: Configure training
# ============================================================

training_args = TrainingArguments(
    output_dir="./llama2-7b-alpaca-qlora",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,       # Effective batch = 4 * 4 = 16
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,                   # 5% warmup
    weight_decay=0.01,
    bf16=True,                           # Use bfloat16 mixed precision
    logging_steps=10,
    save_strategy="steps",
    save_steps=200,
    eval_strategy="steps",
    eval_steps=200,
    save_total_limit=3,                  # Keep only 3 checkpoints
    load_best_model_at_end=True,
    report_to="wandb",                   # Or "tensorboard"
    gradient_checkpointing=True,         # Saves VRAM
    optim="paged_adamw_8bit",            # Memory-efficient optimizer
    max_grad_norm=0.3,                   # Gradient clipping
)

# ============================================================
# Step 5: Create trainer and train
# ============================================================

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=lora_config,
    max_seq_length=2048,
    tokenizer=tokenizer,
    dataset_text_field="text",
    packing=True,                        # Pack short sequences together
)

# Train
trainer.train()

# Save adapter
trainer.save_model("./llama2-7b-alpaca-qlora/final")
tokenizer.save_pretrained("./llama2-7b-alpaca-qlora/final")
```

---

## Unsloth for 2x Speed

### Why Unsloth?

```
Unsloth optimizations:
- Custom CUDA kernels for LoRA forward/backward pass
- Fused operations (fewer memory copies)
- Optimized RoPE embeddings
- Automatic mixed precision tuning

Results:
- 2x faster training than standard HuggingFace + PEFT
- 60% less memory usage
- Zero loss in model quality
- Drop-in replacement (same API as HuggingFace)
```

### Unsloth Training Recipe

```python
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

# ============================================================
# Step 1: Load model with Unsloth (handles quantization automatically)
# ============================================================

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/llama-2-7b-bnb-4bit",  # Pre-quantized
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,           # Auto-detect (bf16 if supported)
)

# ============================================================
# Step 2: Add LoRA (Unsloth-optimized)
# ============================================================

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",  # Unsloth-optimized checkpointing
    random_state=42,
)

# ============================================================
# Step 3: Prepare dataset
# ============================================================

alpaca_template = """### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

def format_prompts(examples):
    texts = []
    for instruction, inp, output in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        text = alpaca_template.format(
            instruction=instruction,
            input=inp,
            output=output,
        ) + tokenizer.eos_token
        texts.append(text)
    return {"text": texts}

dataset = load_dataset("tatsu-lab/alpaca", split="train")
dataset = dataset.map(format_prompts, batched=True)

# ============================================================
# Step 4: Train (same API as standard SFTTrainer)
# ============================================================

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    packing=True,
    args=TrainingArguments(
        output_dir="./unsloth-output",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        bf16=True,
        logging_steps=10,
        save_steps=200,
        optim="adamw_8bit",
    ),
)

trainer.train()

# ============================================================
# Step 5: Save (multiple format options)
# ============================================================

# Save as LoRA adapter
model.save_pretrained("./my-model-lora")

# Save merged model (for deployment)
model.save_pretrained_merged("./my-model-merged", tokenizer)

# Save as GGUF (for llama.cpp / Ollama)
model.save_pretrained_gguf("./my-model-gguf", tokenizer, quantization_method="q4_k_m")
```

---

## Axolotl Configuration

### What is Axolotl?

```
Axolotl: A YAML-driven fine-tuning framework
- No code needed (everything configured via YAML)
- Supports LoRA, QLoRA, full fine-tuning
- Multi-GPU and DeepSpeed out of the box
- Built-in dataset format handling
- Popular for reproducible fine-tuning experiments
```

### Axolotl YAML Configuration

```yaml
# axolotl_config.yaml -- QLoRA fine-tuning example

# Model
base_model: meta-llama/Llama-2-7b-hf
model_type: LlamaForCausalLM
tokenizer_type: LlamaTokenizer

# Loading
load_in_4bit: true
adapter: qlora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
lora_target_linear: false

# Dataset
datasets:
  - path: tatsu-lab/alpaca
    type: alpaca
  # Multiple datasets can be combined:
  # - path: Open-Orca/OpenOrca
  #   type: sharegpt

# Training
sequence_len: 2048
sample_packing: true
pad_to_sequence_len: true

num_epochs: 3
micro_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 2e-4
lr_scheduler: cosine
warmup_steps: 100
optimizer: paged_adamw_8bit
weight_decay: 0.01
max_grad_norm: 0.3

# Precision
bf16: true
tf32: true

# Memory optimization
gradient_checkpointing: true
flash_attention: true

# Logging
logging_steps: 10
eval_steps: 200
save_steps: 200
save_total_limit: 3
wandb_project: my-finetune

# Output
output_dir: ./axolotl-output
```

### Running Axolotl

```
# Install
# pip install axolotl

# Train
# accelerate launch -m axolotl.cli.train axolotl_config.yaml

# Inference
# accelerate launch -m axolotl.cli.inference axolotl_config.yaml \
#   --lora_model_dir ./axolotl-output/checkpoint-final

# Merge adapter
# accelerate launch -m axolotl.cli.merge_lora axolotl_config.yaml \
#   --lora_model_dir ./axolotl-output/checkpoint-final \
#   --output_dir ./merged-model
```

---

## LoRA Training Tips

### Learning Rate

```
LoRA uses HIGHER learning rates than full fine-tuning.

Full fine-tuning: 1e-5 to 5e-5
LoRA fine-tuning: 1e-4 to 3e-4  (10x higher!)

Why? LoRA parameters are initialized near zero.
They need stronger gradients to move away from zero.

Scheduler recommendation:
- Cosine with warmup (best for most cases)
- Warmup: 3-10% of total steps
- No restarts needed for single-task fine-tuning
```

### Warmup Strategy

```python
# Warmup prevents early training instability
# The model needs a few steps to "calibrate" gradient magnitudes

# Option 1: Warmup ratio (percentage of total steps)
training_args = TrainingArguments(
    warmup_ratio=0.05,  # 5% of total steps for warmup
    # ...
)

# Option 2: Warmup steps (fixed number)
training_args = TrainingArguments(
    warmup_steps=100,   # First 100 steps are warmup
    # ...
)

# For small datasets: warmup_steps=50-100
# For large datasets: warmup_ratio=0.03-0.05
```

### Gradient Accumulation

```
Problem: GPU can only fit batch_size=1 or 2
Solution: Gradient accumulation simulates larger batches

Effective batch size = per_device_batch * num_gpus * gradient_accumulation

Example:
  per_device_train_batch_size = 2
  num_gpus = 1
  gradient_accumulation_steps = 8
  Effective batch size = 2 * 1 * 8 = 16

Recommended effective batch sizes:
  Small dataset (<1K):   8-16
  Medium dataset (1-50K): 16-32
  Large dataset (50K+):   32-64

WARNING: gradient_accumulation_steps > 1 means:
  - Logging shows per-microbatch loss (may look noisy)
  - Gradient norm is accumulated (adjust max_grad_norm accordingly)
```

### Evaluation Strategy

```python
# Always evaluate during training to detect overfitting early

training_args = TrainingArguments(
    # Evaluate every N steps
    eval_strategy="steps",
    eval_steps=200,           # Check every 200 steps

    # Save best model based on eval loss
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,  # Lower loss = better

    # Keep only top 3 checkpoints to save disk space
    save_total_limit=3,
    save_strategy="steps",
    save_steps=200,           # Must match eval_steps!
)
```

---

## Training Configs by Model Size

### 7B Model (Single GPU)

```python
# Hardware: 1x RTX 4090 (24 GB) or 1x A100 (40/80 GB)
# Method: QLoRA 4-bit

config_7b = {
    "quantization": "4bit-nf4",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_target": "all-linear",
    "per_device_batch_size": 4,
    "gradient_accumulation": 4,   # Effective batch = 16
    "learning_rate": 2e-4,
    "max_seq_length": 2048,
    "num_epochs": 3,
    "vram_usage": "~8 GB (4-bit) / ~18 GB (16-bit)",
}
```

### 13B Model (Single GPU)

```python
# Hardware: 1x A100 (80 GB) or 1x RTX 4090 (24 GB with 4-bit)
# Method: QLoRA 4-bit

config_13b = {
    "quantization": "4bit-nf4",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_target": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "per_device_batch_size": 2,
    "gradient_accumulation": 8,   # Effective batch = 16
    "learning_rate": 1e-4,        # Slightly lower for larger models
    "max_seq_length": 2048,
    "num_epochs": 2,              # Fewer epochs (more params, fewer needed)
    "vram_usage": "~14 GB (4-bit) / ~30 GB (16-bit)",
    "gradient_checkpointing": True,
}
```

### 70B Model (Multi-GPU)

```python
# Hardware: 2-4x A100 (80 GB each) or 4x RTX 4090
# Method: QLoRA 4-bit + DeepSpeed ZeRO-3

config_70b = {
    "quantization": "4bit-nf4",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_target": ["q_proj", "v_proj"],  # Minimal targets for memory
    "per_device_batch_size": 1,
    "gradient_accumulation": 16,  # Effective batch = 16 * num_gpus
    "learning_rate": 5e-5,        # Lower for very large models
    "max_seq_length": 1024,       # Shorter to save memory
    "num_epochs": 1,              # Single pass often sufficient
    "vram_usage": "~40 GB per GPU (4-bit, 2x A100)",
    "gradient_checkpointing": True,
    "deepspeed_stage": 3,
}

# DeepSpeed config for 70B:
# {
#     "bf16": {"enabled": true},
#     "zero_optimization": {
#         "stage": 3,
#         "offload_optimizer": {"device": "cpu"},
#         "offload_param": {"device": "cpu"}
#     }
# }
```

### Quick Config Reference

| Setting | 7B | 13B | 70B |
|---------|-----|------|------|
| **Batch size** | 4 | 2 | 1 |
| **Grad accum** | 4 | 8 | 16 |
| **Learning rate** | 2e-4 | 1e-4 | 5e-5 |
| **Epochs** | 3 | 2 | 1 |
| **LoRA r** | 16 | 16 | 16 |
| **Seq length** | 2048 | 2048 | 1024 |
| **Min VRAM** | 8 GB | 14 GB | 40 GB/GPU |

---

## Loss Curve Interpretation

### What a Good Loss Curve Looks Like

```
Loss
 |
 |  \.
 |    \.
 |      \.___
 |           \.__________
 |                        \.______________ (train)
 |                          \_______________ (eval -- slightly above train)
 |
 +-------------------------------------------------> Steps

Good Signs:
- Smooth, monotonic decrease
- Train and eval loss track each other closely
- Loss plateaus after sufficient training
- Eval loss stays close to or slightly above train loss
```

### Common Loss Patterns

```
Pattern 1: OVERFITTING
Loss
 |  \.
 |    \.
 |      \._______ (train keeps decreasing)
 |          .---'
 |      .---'     (eval starts INCREASING)
 |  .---'
 +------------------------------------------------->

Fix: More data, higher dropout, lower r, fewer epochs, early stopping


Pattern 2: UNDERFITTING
Loss
 |
 | _________________ (loss stays HIGH, barely moves)
 |
 +------------------------------------------------->

Fix: Higher learning rate, larger r, more target modules, check data format


Pattern 3: LOSS SPIKE
Loss
 |  \.          ^
 |    \.       / \
 |      \.____/   \.____ (recovers after spike)
 |
 +------------------------------------------------->

Fix: Lower learning rate, increase warmup, reduce max_grad_norm


Pattern 4: CATASTROPHIC FORGETTING
Loss
 |  \.
 |    \.
 |      \. (fine-tuning loss drops fast)
 |
 But: Model loses ability on OTHER tasks not in training data!

Fix: Lower learning rate, fewer epochs, mix in general-purpose data
```

### Monitoring with Weights & Biases

```python
import wandb

# Initialize W&B tracking
wandb.init(
    project="my-finetune",
    config={
        "model": "llama-2-7b",
        "r": 16,
        "alpha": 32,
        "lr": 2e-4,
        "epochs": 3,
        "dataset": "alpaca",
        "dataset_size": 52000,
    },
)

# TrainingArguments automatically logs to W&B
training_args = TrainingArguments(
    report_to="wandb",
    logging_steps=10,
    # ... other args ...
)

# Key metrics to watch:
# - train/loss: Should decrease smoothly
# - eval/loss: Should track train loss closely
# - train/learning_rate: Verify scheduler shape
# - train/grad_norm: Should be stable (spikes = instability)
```

---

## When to Stop Training

### Early Stopping Strategy

```
Rule of Thumb Stopping Criteria:

1. Eval loss has not improved for N evaluation steps
   (N = 3-5 evaluations = "patience")

2. Train loss is still decreasing but eval loss is rising
   (classic overfitting -- stop immediately)

3. Both losses have plateaued for 20%+ of training
   (diminishing returns -- stop to save compute)

4. Eval loss is within 5% of train loss and both are flat
   (model has converged -- safe to stop)
```

### Implementing Early Stopping

```python
from transformers import EarlyStoppingCallback

trainer = SFTTrainer(
    model=model,
    args=TrainingArguments(
        eval_strategy="steps",
        eval_steps=200,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # ...
    ),
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=3,     # Stop after 3 evals without improvement
            early_stopping_threshold=0.01, # Minimum improvement to count
        ),
    ],
    # ... other args ...
)
```

### Epoch Count Guidelines

```
How many epochs?

Dataset Size    | Recommended Epochs | Reasoning
----------------|-------------------|---------------------------
< 500 samples   | 5-10              | Small data needs more passes
500 - 5K        | 3-5               | Standard range
5K - 50K        | 2-3               | Large enough for fewer passes
50K - 500K      | 1-2               | Single pass often sufficient
500K+           | 1                 | Multiple epochs waste compute

WARNING: More epochs != better model!
After 3-5 epochs, most LoRA fine-tunes show diminishing returns.
Watch eval loss, not epoch count.
```

---

## Common Failures and Fixes

### Troubleshooting Guide

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Loss = NaN | Learning rate too high, or data issue | Lower LR to 1e-5, check for empty samples |
| Loss stuck at high value | Wrong data format, tokenizer mismatch | Verify formatted data looks correct |
| Loss drops then explodes | Gradient instability | Add gradient clipping (max_grad_norm=0.3) |
| OOM error | Batch/sequence too large | Reduce batch_size, enable gradient checkpointing |
| Model outputs gibberish | Missing EOS token, wrong chat template | Verify tokenizer setup, add EOS to training data |
| Model repeats itself | Overfitting or no repetition penalty | Add repetition_penalty=1.15 at inference |
| Model refuses to answer | Overly cautious safety data in training | Balance safety data with helpful examples |
| Training extremely slow | No Flash Attention, no bf16 | Enable flash_attention_2, set bf16=True |

### Debugging Checklist

```python
def debug_training_setup(model, tokenizer, dataset, sample_idx=0):
    """Run before training to verify everything is correct."""

    # 1. Check trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # 2. Check a formatted sample
    sample = dataset[sample_idx]
    text = sample["text"] if "text" in sample else str(sample)
    print(f"\nFormatted sample (first 500 chars):\n{text[:500]}")

    # 3. Check tokenization
    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
    print(f"\nToken count: {tokens['input_ids'].shape[1]}")
    print(f"Starts with BOS: {tokens['input_ids'][0][0].item() == tokenizer.bos_token_id}")

    # 4. Verify EOS token is present
    decoded = tokenizer.decode(tokens['input_ids'][0])
    has_eos = tokenizer.eos_token in decoded
    print(f"Contains EOS: {has_eos}")
    if not has_eos:
        print("WARNING: No EOS token found! Add tokenizer.eos_token to training data.")

    # 5. Check pad token
    print(f"\nPad token: '{tokenizer.pad_token}' (id={tokenizer.pad_token_id})")
    print(f"EOS token: '{tokenizer.eos_token}' (id={tokenizer.eos_token_id})")

    # 6. Quick forward pass
    with torch.no_grad():
        inputs = tokens.to(model.device)
        outputs = model(**inputs)
        print(f"\nForward pass output shape: {outputs.logits.shape}")
        print(f"Loss (untrained): {outputs.loss.item() if outputs.loss else 'N/A'}")
```

---

## Post-Training Evaluation

### Quick Quality Check

```python
def evaluate_model(model, tokenizer, test_prompts):
    """Quick qualitative evaluation after fine-tuning."""
    model.eval()

    for prompt in test_prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.15,
            )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"PROMPT: {prompt}")
        print(f"RESPONSE: {response}")
        print("-" * 60)

# Test with diverse prompts
test_prompts = [
    "### Instruction:\nExplain gradient descent in simple terms.\n\n### Response:",
    "### Instruction:\nWrite a Python function to calculate fibonacci numbers.\n\n### Response:",
    "### Instruction:\nWhat are the pros and cons of renewable energy?\n\n### Response:",
]
evaluate_model(model, tokenizer, test_prompts)
```

### Automated Evaluation with lm-eval

```
# Use EleutherAI's lm-evaluation-harness for standardized benchmarks

# Install: pip install lm-eval

# Run evaluation:
# lm_eval --model hf \
#     --model_args pretrained=./merged-model \
#     --tasks mmlu,hellaswag,arc_challenge,winogrande \
#     --batch_size 8

# Common benchmarks for fine-tuned models:
# - MMLU: General knowledge (5-shot)
# - HellaSwag: Common sense reasoning
# - ARC-Challenge: Science questions
# - TruthfulQA: Factual accuracy
# - HumanEval: Code generation
```

### Before vs After Comparison

```python
def compare_before_after(base_model_name, adapter_path, test_prompts, tokenizer):
    """Compare base model vs fine-tuned model on same prompts."""
    from peft import PeftModel

    # Load base model
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )

    # Load fine-tuned model
    finetuned = PeftModel.from_pretrained(base, adapter_path)

    for prompt in test_prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(base.device)

        # Base model output
        with torch.no_grad():
            base_out = base.generate(**inputs, max_new_tokens=150, temperature=0.7)
        base_text = tokenizer.decode(base_out[0], skip_special_tokens=True)

        # Fine-tuned output
        with torch.no_grad():
            ft_out = finetuned.generate(**inputs, max_new_tokens=150, temperature=0.7)
        ft_text = tokenizer.decode(ft_out[0], skip_special_tokens=True)

        print(f"PROMPT: {prompt[:100]}...")
        print(f"BASE:      {base_text[len(prompt):][:200]}")
        print(f"FINETUNED: {ft_text[len(prompt):][:200]}")
        print("=" * 70)
```

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core concepts of model training and optimization
- [Optimization](../../deep-learning-core/reference/optimization.md) - Learning rate schedulers and optimizer theory
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training loop patterns

**Related Concepts**
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization for large models
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - Model selection and landscape
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Working with the Transformers library

**Within This Skill**
- [LoRA & QLoRA](lora_qlora.md) - Adapter architecture and configuration
- [Quantization Methods](quantization_methods.md) - Model compression for training and deployment
- [Dataset Preparation](dataset_preparation.md) - Preparing and formatting training data
