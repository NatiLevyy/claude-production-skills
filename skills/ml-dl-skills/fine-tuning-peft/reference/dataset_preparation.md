# Dataset Preparation for Fine-Tuning

> Complete guide to preparing, formatting, and validating datasets for LLM fine-tuning.

## Table of Contents
1. [Instruction Formats](#instruction-formats)
2. [Data Quality Checklist](#data-quality-checklist)
3. [Deduplication](#deduplication)
4. [Tokenization Considerations](#tokenization-considerations)
5. [Max Sequence Length Selection](#max-sequence-length-selection)
6. [Completion-Only Training](#completion-only-training)
7. [Data Augmentation for Small Datasets](#data-augmentation-for-small-datasets)
8. [Preference Datasets for DPO](#preference-datasets-for-dpo)
9. [Dataset Loading Patterns](#dataset-loading-patterns)
10. [Validation and Testing](#validation-and-testing)

---

## Instruction Formats

### Overview of Common Formats

```
Fine-tuning datasets follow specific conversation templates.
The model learns to generate ONLY the assistant responses.

Three most common formats:
1. Alpaca:   Simple instruction/input/output
2. ShareGPT: Multi-turn conversations
3. ChatML:   OpenAI-style chat format

CRITICAL: The format must match what the model was pretrained with,
or you need to set the chat_template in the tokenizer.
```

### Alpaca Format

```json
{
  "instruction": "Summarize the following text in 2 sentences.",
  "input": "Machine learning is a subset of artificial intelligence that enables systems to learn from data. It uses algorithms to identify patterns and make decisions with minimal human intervention. ML has applications in healthcare, finance, and technology.",
  "output": "Machine learning is an AI subset that allows systems to learn from data using pattern-recognition algorithms. It is widely applied in healthcare, finance, and technology sectors."
}
```

```python
# Alpaca prompt template
ALPACA_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

# When there is no input field:
ALPACA_NO_INPUT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}"""

def format_alpaca(sample):
    """Format a single sample in Alpaca format."""
    if sample.get("input", "").strip():
        return ALPACA_TEMPLATE.format(**sample)
    return ALPACA_NO_INPUT.format(**sample)
```

### ShareGPT Format

```json
{
  "conversations": [
    {"from": "human", "value": "What is gradient descent?"},
    {"from": "gpt", "value": "Gradient descent is an optimization algorithm used to minimize the loss function in machine learning. It works by iteratively adjusting parameters in the direction of steepest descent of the loss."},
    {"from": "human", "value": "Can you give me the formula?"},
    {"from": "gpt", "value": "The update rule is: w = w - lr * dL/dw, where w is the weight, lr is the learning rate, and dL/dw is the gradient of the loss with respect to the weight."}
  ]
}
```

```python
# ShareGPT is the most common format for multi-turn conversations
# Used by: Vicuna, OpenHermes, many open-source datasets
# Role mapping: "human" -> user, "gpt" -> assistant

def sharegpt_to_messages(sample):
    """Convert ShareGPT format to HuggingFace messages format."""
    role_map = {"human": "user", "gpt": "assistant", "system": "system"}
    messages = []
    for turn in sample["conversations"]:
        messages.append({
            "role": role_map[turn["from"]],
            "content": turn["value"],
        })
    return {"messages": messages}
```

### ChatML Format

```
<|im_start|>system
You are a helpful AI assistant specializing in machine learning.<|im_end|>
<|im_start|>user
What is overfitting?<|im_end|>
<|im_start|>assistant
Overfitting occurs when a model learns the training data too well, including its noise and outliers, resulting in poor generalization to new data. Signs include high training accuracy but low validation accuracy.<|im_end|>
```

```python
# ChatML is used by OpenAI, Mistral, and many modern models
# The tokenizer.apply_chat_template() handles this automatically

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is overfitting?"},
    {"role": "assistant", "content": "Overfitting is when a model memorizes training data..."},
]

# Let the tokenizer format it correctly for the model
formatted = tokenizer.apply_chat_template(messages, tokenize=False)
print(formatted)
```

### Format Selection Guide

| Format | Best For | Models | Multi-turn? |
|--------|----------|--------|-------------|
| **Alpaca** | Simple instruction-following | LLaMA, generic | Limited |
| **ShareGPT** | Multi-turn conversations | Vicuna, OpenHermes | Yes |
| **ChatML** | Modern chat models | Mistral, OpenAI-style | Yes |

---

## Data Quality Checklist

### Before Training

```
Data Quality Checklist:

[ ] No empty or whitespace-only responses
[ ] No truncated responses (check for incomplete sentences)
[ ] Instructions are clear and unambiguous
[ ] Responses actually follow the instructions
[ ] No personally identifiable information (PII)
[ ] No harmful, toxic, or biased content
[ ] Consistent formatting across samples
[ ] No duplicates or near-duplicates
[ ] Balanced distribution across task types
[ ] Minimum 100 samples (500+ recommended for instruction tuning)
```

### Automated Quality Checks

```python
import re
from collections import Counter

def quality_audit(dataset):
    """Run automated quality checks on fine-tuning dataset."""
    issues = []

    for i, sample in enumerate(dataset):
        instruction = sample.get("instruction", "")
        output = sample.get("output", "")

        # Check 1: Empty fields
        if not instruction.strip():
            issues.append(f"Sample {i}: Empty instruction")
        if not output.strip():
            issues.append(f"Sample {i}: Empty output")

        # Check 2: Minimum length
        if len(output.split()) < 5:
            issues.append(f"Sample {i}: Output too short ({len(output.split())} words)")

        # Check 3: Truncation detection
        if output.rstrip()[-1] not in ".!?\"')]}":
            issues.append(f"Sample {i}: Possible truncation (ends with: '{output[-20:]}')")

        # Check 4: Repetition detection
        words = output.lower().split()
        if len(words) > 20:
            # Check for repeated phrases
            trigrams = [tuple(words[j:j+3]) for j in range(len(words)-2)]
            trigram_counts = Counter(trigrams)
            max_repeat = max(trigram_counts.values())
            if max_repeat > 3:
                issues.append(f"Sample {i}: Repetitive output (trigram repeated {max_repeat}x)")

        # Check 5: Language consistency (basic)
        if re.search(r'[^\x00-\x7F]', output) and not re.search(r'[^\x00-\x7F]', instruction):
            issues.append(f"Sample {i}: Mixed language detected")

    # Summary
    print(f"Total samples: {len(dataset)}")
    print(f"Issues found: {len(issues)}")
    for issue in issues[:20]:
        print(f"  - {issue}")

    return issues
```

### Response Length Distribution

```python
import numpy as np

def analyze_lengths(dataset, tokenizer):
    """Analyze token length distribution for max_seq_length selection."""
    lengths = []
    for sample in dataset:
        text = format_alpaca(sample)
        tokens = tokenizer(text, return_tensors="pt")["input_ids"]
        lengths.append(tokens.shape[1])

    lengths = np.array(lengths)
    print(f"Length Statistics:")
    print(f"  Min:    {lengths.min()}")
    print(f"  Max:    {lengths.max()}")
    print(f"  Mean:   {lengths.mean():.0f}")
    print(f"  Median: {np.median(lengths):.0f}")
    print(f"  P90:    {np.percentile(lengths, 90):.0f}")
    print(f"  P95:    {np.percentile(lengths, 95):.0f}")
    print(f"  P99:    {np.percentile(lengths, 99):.0f}")
    print(f"\nRecommended max_seq_length: {int(np.percentile(lengths, 95))}")

    return lengths
```

---

## Deduplication

### Why Deduplicate?

```
Duplicates in fine-tuning data cause:
1. Model memorizes specific examples (overfitting)
2. Biased evaluation (if duplicates leak to eval set)
3. Wasted compute on redundant samples
4. Model may repeat memorized outputs verbatim

Types of duplicates:
- Exact: Identical strings
- Near-duplicate: Minor formatting/whitespace differences
- Semantic: Same meaning, different wording (hardest to catch)
```

### Deduplication Implementation

```python
import hashlib
from difflib import SequenceMatcher

def exact_dedup(dataset, key="output"):
    """Remove exact duplicates based on a key field."""
    seen_hashes = set()
    unique = []

    for sample in dataset:
        text = sample[key].strip().lower()
        h = hashlib.md5(text.encode()).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique.append(sample)

    print(f"Exact dedup: {len(dataset)} -> {len(unique)} ({len(dataset)-len(unique)} removed)")
    return unique

def near_dedup(dataset, key="output", threshold=0.85):
    """Remove near-duplicates using sequence similarity."""
    unique = []
    unique_texts = []

    for sample in dataset:
        text = sample[key].strip().lower()
        is_dup = False

        for existing in unique_texts[-100:]:  # Check last 100 for efficiency
            similarity = SequenceMatcher(None, text, existing).ratio()
            if similarity > threshold:
                is_dup = True
                break

        if not is_dup:
            unique.append(sample)
            unique_texts.append(text)

    print(f"Near dedup: {len(dataset)} -> {len(unique)} ({len(dataset)-len(unique)} removed)")
    return unique

# For large datasets, use MinHash for scalable near-dedup:
# pip install datasketch
from datasketch import MinHash, MinHashLSH

def minhash_dedup(dataset, key="output", threshold=0.8):
    """Scalable deduplication using MinHash LSH."""
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    unique = []

    for i, sample in enumerate(dataset):
        text = sample[key].strip().lower()
        tokens = text.split()

        mh = MinHash(num_perm=128)
        for token in tokens:
            mh.update(token.encode("utf-8"))

        # Check if similar document exists
        if not lsh.query(mh):
            lsh.insert(f"doc_{i}", mh)
            unique.append(sample)

    print(f"MinHash dedup: {len(dataset)} -> {len(unique)}")
    return unique
```

---

## Tokenization Considerations

### Tokenizer Pitfalls

```
Critical Issues:

1. Pad Token: Many models (LLaMA, Mistral) have NO pad token by default
   Fix: tokenizer.pad_token = tokenizer.eos_token

2. Chat Template: Must match the model's expected format
   Fix: Use tokenizer.apply_chat_template()

3. Special Tokens: BOS/EOS must be handled correctly
   - Training: EOS at end of each response
   - Multi-turn: EOS between turns (model-specific)

4. Truncation: Long samples get silently truncated
   Fix: Log truncation stats, adjust max_seq_length
```

### Tokenizer Setup Pattern

```python
from transformers import AutoTokenizer

def setup_tokenizer(model_name):
    """Configure tokenizer for fine-tuning."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Fix 1: Ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Fix 2: Set padding side (LEFT for generation, RIGHT for training)
    tokenizer.padding_side = "right"  # For training

    # Fix 3: Verify chat template exists
    if tokenizer.chat_template is None:
        print("WARNING: No chat template found. Setting ChatML default.")
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
            "{% endfor %}"
        )

    return tokenizer
```

---

## Max Sequence Length Selection

### How to Choose

```
max_seq_length determines the maximum number of tokens per training sample.

Too short:
  - Responses get truncated (model learns incomplete answers)
  - Instruction part may consume all tokens

Too long:
  - Wastes GPU memory (quadratic attention cost)
  - Padding overhead for short samples
  - Slower training

Selection Strategy:
  1. Tokenize your entire dataset
  2. Find the 95th percentile of sequence lengths
  3. Round up to nearest power of 2 (or multiple of 64)
  4. Verify it fits in GPU memory
```

### Common Configurations

| Use Case | Recommended Length | Reason |
|----------|-------------------|--------|
| **Short Q&A** | 512 | Instruction + brief answer |
| **Instruction following** | 1024-2048 | Standard instruction + detailed response |
| **Multi-turn chat** | 2048-4096 | Multiple conversation turns |
| **Code generation** | 2048-4096 | Code can be lengthy |
| **Long-form writing** | 4096-8192 | Articles, essays, documentation |
| **RAG fine-tuning** | 4096+ | Context passages + response |

### Memory Impact of Sequence Length

```
VRAM usage scales with sequence length (roughly):

QLoRA 7B model, batch_size=4:
  seq_len=512:   ~6 GB
  seq_len=1024:  ~8 GB
  seq_len=2048:  ~12 GB
  seq_len=4096:  ~20 GB
  seq_len=8192:  ~36 GB

If you run out of memory:
  1. Reduce max_seq_length
  2. Reduce batch_size (compensate with gradient_accumulation_steps)
  3. Enable gradient checkpointing
```

---

## Completion-Only Training

### What is Completion-Only Training?

```
Standard training: Model learns to predict ALL tokens (instruction + response)
Completion-only:   Model only learns to predict RESPONSE tokens

Why completion-only?
- The model should not learn to generate instructions
- Loss on instruction tokens adds noise to training
- Faster convergence (fewer tokens to learn)
- Prevents the model from learning to parrot user inputs

How it works:
  Input:  [INSTRUCTION TOKENS] [RESPONSE TOKENS]
  Labels: [-100 -100 -100 ...]  [response token IDs]

  Labels = -100 tells PyTorch CrossEntropyLoss to IGNORE those positions
```

### Implementation with TRL

```python
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# Define the response template (text that appears right before the response)
response_template = "### Response:"

# The collator will mask everything before "### Response:" in the labels
collator = DataCollatorForCompletionOnlyLM(
    response_template=response_template,
    tokenizer=tokenizer,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    data_collator=collator,
    # ... other args ...
)
```

### Manual Completion Masking

```python
def create_completion_only_labels(input_ids, tokenizer, response_marker="### Response:"):
    """
    Create labels that only compute loss on the response portion.

    Args:
        input_ids: Full tokenized sequence
        tokenizer: The tokenizer used
        response_marker: Text that separates instruction from response
    """
    labels = input_ids.clone()

    # Find where the response starts
    marker_ids = tokenizer.encode(response_marker, add_special_tokens=False)
    marker_len = len(marker_ids)

    # Search for marker in input_ids
    for i in range(len(input_ids) - marker_len):
        if input_ids[i:i+marker_len].tolist() == marker_ids:
            # Mask everything before and including the marker
            labels[:i+marker_len] = -100
            break
    else:
        # Marker not found -- mask everything (skip this sample)
        labels[:] = -100

    return labels
```

---

## Data Augmentation for Small Datasets

### Strategies for Limited Data

```
When you have fewer than 1000 training examples:

1. Paraphrase Generation: Use an LLM to rephrase instructions/outputs
2. Back-Translation: Translate to another language and back
3. Instruction Variation: Generate multiple instruction phrasings
4. Difficulty Scaling: Create easy/medium/hard variants
5. Self-Instruct: Use a strong LLM to generate new examples
6. Evol-Instruct: Progressively increase instruction complexity
```

### LLM-Based Augmentation

```python
from openai import OpenAI

client = OpenAI()

def augment_instruction(original_instruction, original_output, n_variants=3):
    """Generate instruction variants using a strong LLM."""
    prompt = f"""Given this instruction-output pair, generate {n_variants} alternative instructions
that would produce the same or very similar output. Keep the meaning identical
but vary the phrasing, specificity, and style.

Original instruction: {original_instruction}
Original output: {original_output}

Generate {n_variants} alternative instructions (one per line, numbered):"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
    )

    variants = response.choices[0].message.content.strip().split("\n")
    # Clean up numbering
    variants = [v.lstrip("0123456789.) ").strip() for v in variants if v.strip()]

    return [
        {"instruction": v, "output": original_output}
        for v in variants[:n_variants]
    ]

def evol_instruct(instruction, output):
    """Create a harder version of the instruction (Evol-Instruct method)."""
    prompt = f"""Make this instruction more complex and challenging while keeping
the core task the same. Add constraints, require more detail, or combine
with related sub-tasks.

Original: {instruction}
More complex version:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    harder_instruction = response.choices[0].message.content.strip()

    # Generate new output for harder instruction
    output_response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": harder_instruction}],
        temperature=0.3,
    )

    return {
        "instruction": harder_instruction,
        "output": output_response.choices[0].message.content,
    }
```

### Small Dataset Training Tips

```
When dataset is small (<500 examples):

Training adjustments:
- Use lower r (8 instead of 16) to prevent overfitting
- Higher LoRA dropout (0.1 instead of 0.05)
- Fewer epochs (2-3 instead of 5+)
- Higher learning rate with warmup (2e-4 with 10% warmup)
- Watch val loss carefully for early stopping

Data adjustments:
- Augment to at least 500-1000 samples
- Ensure high diversity in instruction phrasing
- Use completion-only training (less to learn)
- Add a system prompt for consistent behavior
```

---

## Preference Datasets for DPO

### What is DPO?

```
Direct Preference Optimization (DPO):
- Alternative to RLHF (Reinforcement Learning from Human Feedback)
- Trains model to prefer "chosen" responses over "rejected" ones
- No reward model needed (simpler than RLHF)
- Requires paired preference data

Dataset format:
{
  "prompt": "What is the capital of France?",
  "chosen": "The capital of France is Paris, which is also the largest city...",
  "rejected": "I think it might be Lyon or maybe Paris, I'm not really sure..."
}
```

### Creating Preference Pairs

```python
def create_preference_pairs(prompts, model_a_outputs, model_b_outputs):
    """
    Create DPO pairs from two model outputs.

    Strategy 1: Use a strong LLM as judge
    Strategy 2: Use human annotation
    Strategy 3: Use factual correctness as signal
    """
    client = OpenAI()
    pairs = []

    for prompt, out_a, out_b in zip(prompts, model_a_outputs, model_b_outputs):
        # Use GPT-4 as judge
        judge_prompt = f"""Compare these two responses to the given prompt.
Which response is better? Consider accuracy, helpfulness, and clarity.

Prompt: {prompt}

Response A: {out_a}

Response B: {out_b}

Which is better? Reply with only "A" or "B"."""

        judgment = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0,
            max_tokens=1,
        )

        winner = judgment.choices[0].message.content.strip()

        if winner == "A":
            pairs.append({"prompt": prompt, "chosen": out_a, "rejected": out_b})
        else:
            pairs.append({"prompt": prompt, "chosen": out_b, "rejected": out_a})

    return pairs
```

### DPO Dataset from Existing Outputs

```python
# Common pattern: Generate multiple outputs, rank them

def generate_dpo_data(prompts, model, tokenizer, n_samples=4):
    """Generate DPO pairs by sampling multiple outputs and ranking."""
    pairs = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # Generate multiple completions with temperature sampling
        outputs = []
        for _ in range(n_samples):
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.9,
                do_sample=True,
            )
            text = tokenizer.decode(out[0], skip_special_tokens=True)
            outputs.append(text)

        # Score outputs (using perplexity, length, or external judge)
        scored = [(out, score_output(out, prompt)) for out in outputs]
        scored.sort(key=lambda x: x[1], reverse=True)

        # Best = chosen, worst = rejected
        pairs.append({
            "prompt": prompt,
            "chosen": scored[0][0],
            "rejected": scored[-1][0],
        })

    return pairs
```

---

## Dataset Loading Patterns

### From HuggingFace Hub

```python
from datasets import load_dataset

# Popular instruction datasets
dataset = load_dataset("tatsu-lab/alpaca")                  # 52K Alpaca
dataset = load_dataset("Open-Orca/OpenOrca")                # 1M+ multi-format
dataset = load_dataset("teknium/OpenHermes-2.5")            # 1M ChatML
dataset = load_dataset("HuggingFaceH4/ultrachat_200k")      # 200K multi-turn

# Load and format
def prepare_dataset(dataset_name, split="train", max_samples=None):
    ds = load_dataset(dataset_name, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds
```

### From Local JSON/JSONL

```python
from datasets import Dataset
import json

# Load from JSONL (one JSON object per line)
def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return Dataset.from_list(data)

dataset = load_jsonl("./my_training_data.jsonl")
print(f"Loaded {len(dataset)} samples")
print(f"Columns: {dataset.column_names}")
print(f"Sample: {dataset[0]}")
```

---

## Validation and Testing

### Train/Eval Split

```python
# Always hold out data for evaluation!
from datasets import Dataset

def split_dataset(dataset, eval_fraction=0.1, seed=42):
    """Split dataset into train and eval with reproducible seed."""
    split = dataset.train_test_split(test_size=eval_fraction, seed=seed)
    print(f"Train: {len(split['train'])}, Eval: {len(split['test'])}")
    return split["train"], split["test"]

train_ds, eval_ds = split_dataset(dataset, eval_fraction=0.1)
```

### Pre-Training Validation

```python
def validate_dataset(dataset, tokenizer, max_seq_length):
    """Final validation before training."""
    issues = 0
    truncated = 0

    for i, sample in enumerate(dataset):
        text = format_alpaca(sample)
        tokens = tokenizer(text, return_tensors="pt")
        length = tokens["input_ids"].shape[1]

        if length > max_seq_length:
            truncated += 1

        if length < 10:
            print(f"WARNING: Sample {i} has only {length} tokens")
            issues += 1

    print(f"\nValidation Results:")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Truncated (>{max_seq_length} tokens): {truncated} ({truncated/len(dataset)*100:.1f}%)")
    print(f"  Issues: {issues}")

    if truncated / len(dataset) > 0.1:
        print(f"  RECOMMENDATION: Increase max_seq_length (>10% truncated)")

    return issues == 0 and truncated / len(dataset) < 0.05
```

---

## See Also

**Prerequisites**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Text cleaning and normalization fundamentals
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Working with HuggingFace datasets and tokenizers
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Crafting effective instruction templates

**Related Concepts**
- [Chunking Strategies](../../data-pipeline/reference/chunking_strategies.md) - Splitting text for processing
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - General data preparation patterns
- [Text Vectorization](../../nlp-classical/reference/text_vectorization.md) - Tokenization foundations

**Within This Skill**
- [LoRA & QLoRA](lora_qlora.md) - The fine-tuning method that uses this data
- [Training Recipes](training_recipes.md) - End-to-end workflows using prepared datasets
- [Quantization Methods](quantization_methods.md) - Model compression for deployment
