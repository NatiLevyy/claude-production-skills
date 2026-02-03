# HuggingFace Transformers - Practical Guide

מדריך מעשי לשימוש בספריית HuggingFace Transformers: Fine-tuning, Embeddings, MLM ו-Zero-Shot.
<!-- Practical guide for using HuggingFace Transformers library: Fine-tuning, Embeddings, MLM and Zero-Shot -->

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Transformer Fine-Tuning for Classification](#1-transformer-fine-tuning-for-classification)
3. [Semantic Embeddings & Similarity Search](#2-semantic-embeddings--similarity-search)
4. [Masked Language Modeling (MLM) - Domain Adaptation](#3-masked-language-modeling-mlm---domain-adaptation)
5. [Zero-Shot Classification](#4-zero-shot-classification)
6. [Hybrid Classification (Embeddings + Sklearn)](#5-hybrid-classification-embeddings--sklearn)
7. [Specialized Pipelines (Translation & QA)](#6-specialized-pipelines-translation--qa)
8. [Advanced Evaluation Metrics](#7-advanced-evaluation-metrics)
9. [Debugging & Data Hygiene](#8-debugging--data-hygiene)
10. [Fine-Tuning Hyperparameters (Trainer)](#9-fine-tuning-hyperparameters-trainer)
11. [Manual Evaluation Logic (Non-Trainer)](#10-manual-evaluation-logic-non-trainer)
12. [Logging & Plotting (Trainer)](#11-logging--plotting-trainer)
13. [Zero-Shot Optimization (Embeddings vs NLI)](#12-zero-shot-optimization-embeddings-vs-nli)
14. [Advanced t-SNE Visualization](#13-advanced-t-sne-visualization)
15. [Modern Models Parameters](#14-modern-models-parameters)
16. [Bi-Encoders for Information Retrieval (MNRL)](#15-bi-encoders-for-information-retrieval-mnrl)
17. [Data Engineering for Retrieval](#16-data-engineering-for-retrieval)
18. [Production Optimization (Hidden Gems)](#17-production-optimization-hidden-gems)
19. [Master Checklist](#master-checklist)

---

## Quick Start

### Installation

```bash
pip install transformers sentence-transformers torch
pip install accelerate  # For training optimizations
```

### Method Selection (Decision Tree)

```
יש לי דאטה?
<!-- Do I have data? -->
├─ לא → Zero-Shot (§4)
│   └─ או Embeddings Similarity אם יש דוגמאות (§2)
│      <!-- or Embeddings Similarity if examples exist -->
│
└─ כן <!-- Yes -->
    ├─ מתויג (Labels)? → Fine-Tuning (§1) או Hybrid (§5)
    │  <!-- Labeled? -->
    └─ לא מתויג? → MLM Domain Adaptation (§3)
       <!-- Unlabeled? -->
```

### GPU Memory (Always First!)

```python
import gc, torch

def release_GPU_RAM():
    """Call before loading new models or after training"""
    gc.collect()
    torch.cuda.empty_cache()

release_GPU_RAM()  # Always run before loading models!
```

---

## 1. Transformer Fine-Tuning for Classification

### When to Use

**Use when:**
- יש דאטה מתויג (Labeled Data) למשימה ספציפית
  <!-- Have labeled data for specific task -->
- המודל ה-Pre-trained אינו מדויק מספיק ללא אימון נוסף
  <!-- Pre-trained model not accurate enough without further training -->

**Don't use when:**
- אין דאטה מתויג כלל → השתמש ב-Zero-Shot
  <!-- No labeled data at all → Use Zero-Shot -->
- המשימה גנרית והמודל כבר אומן עליה
  <!-- Task is generic and model already trained on it -->

### Decision Logic

```
Problem: בחירת ארכיטקטורת אימון
<!-- Problem: Choosing training architecture -->
├─ Binary Classification (0/1) → distilbert-base-uncased + num_labels=2
├─ Multi-class Classification → AutoModelForSequenceClassification + num_labels=N
└─ Custom Data Structure → יצירת Dataset class יורשת מ-torch.utils.data.Dataset
   <!-- Create Dataset class inheriting from torch.utils.data.Dataset -->
```

### Implementation Steps

1. **GPU Memory Management** - שחרר זיכרון לפני טעינת מודל חדש
   <!-- Release memory before loading new model -->
2. **Custom Dataset** - עטוף טקסט במחלקה שמחזירה `input_ids`, `attention_mask`, `labels`
   <!-- Wrap text in class returning `input_ids`, `attention_mask`, `labels` -->
3. **Training Loop** - לולאה ידנית עם `optim.zero_grad()` ו-`loss.backward()`
   <!-- Manual loop with `optim.zero_grad()` and `loss.backward()` -->

### Code Template

```python
import torch
import gc
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# GPU RAM Release Function - ALWAYS RUN BEFORE STARTING
def release_GPU_RAM():
    gc.collect()
    torch.cuda.empty_cache()

release_GPU_RAM()

# ========== HuggingFace Datasets Loading ==========
from datasets import load_dataset

# Load popular datasets directly
dataset = load_dataset("wikitext", "wikitext-103-raw-v1")
# dataset['train'], dataset['validation'], dataset['test']

# Load from CSV/JSON
dataset = load_dataset("csv", data_files="my_data.csv")
dataset = load_dataset("json", data_files="my_data.json")

# Access rows
texts = dataset['train']['text']  # List of texts
# ================================================

# Custom Dataset Class
class TokenizingDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.tokenizer = tokenizer
        self.texts = texts.tolist() if hasattr(texts, 'tolist') else texts
        self.labels = labels.tolist() if hasattr(labels, 'tolist') else labels

        # Tokenize upfront for efficiency
        tokens = tokenizer(self.texts, truncation=True, padding=True)
        self.tokens = []
        for idx in range(len(self.texts)):
            entry = {key: torch.tensor(tokens[key][idx]) for key in tokens.keys()}
            entry['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            self.tokens.append(entry)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.tokens[idx]

# Training Function
def apply_model(model, batch, device):
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels = batch['labels'].to(device)
    # Forward pass - loss calculated automatically when labels provided
    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
    return outputs

# Setup
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model_name = 'distilbert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
model.to(device)
optim = torch.optim.AdamW(model.parameters(), lr=5e-5)

# Training Loop
model.train()
for epoch in range(num_epochs):
    for batch in train_data_loader:
        optim.zero_grad()
        outputs = apply_model(model, batch, device)
        loss = outputs.loss  # Loss is in outputs object
        loss.backward()
        optim.step()
```

### Key Parameters

| Parameter | Default | When to Change |
|-----------|---------|----------------|
| `lr` | `5e-5` | הקטן אם Loss לא מתכנס <!-- Reduce if Loss doesn't converge --> |
| `batch_size` | 32 (train), 512 (eval) | הקטן ב-OOM errors <!-- Reduce on OOM errors --> |
| `num_labels` | 2 | שנה לפי מספר מחלקות <!-- Change according to number of classes --> |
| `epochs` | 1-4 | Binary: 1 מספיק, Multi-class: 3-4 <!-- Binary: 1 sufficient --> |

### Binary Classification Labels Format

```python
# HuggingFace expects labels as (batch, num_labels) format for binary classification
# Convert single column (0/1) to two columns:

def apply_model_binary(model, batch, device):
    """Apply model with binary classification labels conversion."""
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels = batch['labels'].to(device)  # Shape: (batch,)

    # ⚠️ CRITICAL: Convert to two columns [P(negative), P(positive)]
    labels_dummy = torch.vstack((1-labels, labels)).T  # Shape: (batch, 2)

    outputs = model(input_ids, attention_mask=attention_mask, labels=labels_dummy)

    # Check if prediction matches label
    is_correct = (outputs.logits[:, 1] > 0) == (labels > 0)
    return outputs, is_correct
```

### Evaluation with Subset Sampling (Speed Optimization)

```python
def evaluate_model(model, ds, batch_size, sample_size, device):
    """
    Evaluate model on a SUBSET of data for faster feedback.

    Args:
        sample_size: Max samples to evaluate (e.g., 1000)
    """
    model.eval()
    with torch.no_grad():
        # ⚠️ CRITICAL: Use Subset for faster evaluation during training
        ds_subset = torch.utils.data.Subset(ds, range(min(sample_size, len(ds))))
        data_loader = torch.utils.data.DataLoader(
            ds_subset, batch_size=batch_size, shuffle=True, drop_last=False
        )

        loss_sum, total_samples, correct = 0.0, 0, 0
        for batch in data_loader:
            outputs, is_correct = apply_model(model, batch, device)
            loss_sum += outputs.loss.item()
            total_samples += len(is_correct)
            correct += is_correct.sum().item()

    return loss_sum / total_samples, correct / total_samples

# ========== Baseline Before Training ==========
# Always test before training to establish baseline!
train_loss, train_acc = evaluate_model(model, train_ds, batch_size=512, sample_size=1000, device=device)
val_loss, val_acc = evaluate_model(model, val_ds, batch_size=512, sample_size=1000, device=device)
print(f"Epoch -1 (baseline): Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f}, Val Loss: {val_loss:.4f}, Acc: {val_acc:.3f}")

# Then start training loop...
```

### Multi-class Dataset with One-Hot Encoding

```python
class TokenizingMulticlassDataset(torch.utils.data.Dataset):
    """
    Dataset for multi-class classification with one-hot encoding.
    """
    def __init__(self, texts, classes, class_names, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.texts = texts.tolist() if hasattr(texts, 'tolist') else texts

        # Create class name → index mapping
        self.classnames = {name: idx for idx, name in enumerate(class_names)}

        # ⚠️ CRITICAL: One-hot encode using pd.get_dummies
        if classes is not None:
            classes_list = classes.tolist() if hasattr(classes, 'tolist') else classes
            self.classes = pd.get_dummies(
                classes_list,
                columns=class_names,
                sparse=False,
                drop_first=False  # Keep all columns for classification!
            ).values
            self.classes = torch.tensor(self.classes, dtype=torch.float32)
        else:
            self.classes = None

        # Tokenize all texts
        tokens = tokenizer(self.texts, truncation=True, padding=True)
        self.tokens = []
        for idx in range(len(self.texts)):
            entry = {key: torch.tensor(tokens[key][idx]) for key in tokens.keys()}
            if self.classes is not None:
                entry['labels'] = self.classes[idx]
            self.tokens.append(entry)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.tokens[idx]

# Usage:
ds = TokenizingMulticlassDataset(
    texts=data['complaint'],
    classes=data['Product'],
    class_names=data['Product'].unique(),
    tokenizer=tokenizer
)
```

### Critical Pitfalls

⚠️ **Labels Format**:
- Binary: תווית בודדת (0/1) <!-- Single label -->
- Multi-class: `pd.get_dummies` → float tensors

⚠️ **Loss Calculation**: HuggingFace מחשב Loss אוטומטית כשמעבירים `labels` - לא צריך loss function נפרד
<!-- HuggingFace calculates Loss automatically when passing `labels` - no separate loss function needed -->

⚠️ **GPU OOM**: תמיד הרץ `release_GPU_RAM()` לפני טעינת מודל חדש
<!-- Always run `release_GPU_RAM()` before loading new model -->

### Results from Course

**IMDB Binary Classification:**
- Model: DistilBERT, 1 epoch, lr=5e-5
- Result: 90% accuracy

**Consumer Complaints Multi-class (16 classes):**
- Model: DistilBERT, 4 epochs
- Result: 89% train, 69% test accuracy

---

## 2. Semantic Embeddings & Similarity Search

### When to Use

**Use when:**
- מציאת דמיון סמנטי בין טקסטים <!-- Finding semantic similarity between texts -->
- Clustering של טקסטים <!-- Clustering texts -->
- Retrieval/Search ולא סיווג קלאסי <!-- Retrieval/Search not classic classification -->

**Don't use when:**
- סיווג לקטגוריות מוגדרות עם דאטה מתויג רב → Fine-tuning עדיף
  <!-- Classification to defined categories with lots of labeled data → Fine-tuning preferred -->

### Model Selection

```
Problem: בחירת מודל Embeddings
<!-- Problem: Choosing Embeddings model -->
├─ General Purpose → sentence-transformers/all-mpnet-base-v2
├─ Fast/Lightweight → paraphrase-MiniLM-L6-v2
└─ High Performance → Alibaba-NLP/gte-large-en-v1.5 (trust_remote_code=True)
```

### Code Template

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity
import pandas as pd
from tqdm.auto import tqdm

# Load Model
model_name = "sentence-transformers/all-mpnet-base-v2"
model = SentenceTransformer(model_name)

# Encode Sentences (Batch processing)
tqdm.pandas()
df['embeddings'] = df['text'].progress_apply(model.encode)

# Calculate Distance between pairs
df['distance'] = df.progress_apply(
    lambda row: cosine_distances([row['emb_1']], [row['emb_2']])[0][0],
    axis=1
)

# Alternative: Similarity instead of distance
similarity = cosine_similarity([emb1], [emb2])[0][0]
```

### Optimization Tricks

**t-SNE Visualization:**
```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

tsne = TSNE(n_components=2, random_state=42)
embeddings_2d = tsne.fit_transform(embeddings_array)
plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=labels)
```

**Embeddings as Features for Classification:**
```python
from sklearn.linear_model import LogisticRegression

# Use embeddings as features for simple classifier
clf = LogisticRegression()
clf.fit(X_embeddings_train, y_train)
# Result: 91.5% accuracy on animal families classification
```

### Critical Pitfalls

⚠️ **Normalization**: בחישוב קוסינוס, לעיתים נדרש L2 normalization של הוקטורים
<!-- When calculating cosine, sometimes L2 normalization of vectors is required -->

⚠️ **Performance**: השתמש ב-GPU (`device='cuda'`) ובפונקציות sklearn וקטוריות
<!-- Use GPU and sklearn vector functions -->

### Results from Course

**Quora Question Pairs:**
- Task: זיהוי שאלות כפולות <!-- Identifying duplicate questions -->
- Correlation: -0.48 (מרחק vs. is_duplicate) <!-- distance vs. is_duplicate -->
- ROC AUC: 0.83 (לעומת 0.74 ב-Doc2Vec) <!-- compared to 0.74 in Doc2Vec -->

---

## 3. Masked Language Modeling (MLM) - Domain Adaptation

### When to Use

**Use when:**
- יש טקסטים מתחום ספציפי (פיננסי, רפואי, משפטי)
  <!-- Have texts from specific domain (financial, medical, legal) -->
- המודל הגנרי לא "מבין" את השפה המקצועית
  <!-- Generic model doesn't "understand" professional language -->
- יש הרבה טקסט גולמי ללא תוויות (Unlabeled Data)
  <!-- Have lots of raw text without labels -->

### Implementation Steps

1. **Data Preparation** - פיצול לחלקים באורך 512 tokens
   <!-- Split to parts of 512 tokens length -->
2. **Data Collator** - מבצע Masking דינמי בכל Batch
   <!-- Performs dynamic Masking in each Batch -->
3. **Trainer** - שימוש ב-HuggingFace Trainer לניהול האימון
   <!-- Using HuggingFace Trainer for training management -->

### Code Template

```python
import transformers
import torch

# Load Model & Tokenizer
model_name = "answerdotai/ModernBERT-base"  # or 'bert-base-uncased'
tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
model = transformers.AutoModelForMaskedLM.from_pretrained(model_name)

# Simple Dataset (Tokenization only, no masking)
class TokenizingDataset(torch.utils.data.Dataset):
    def __init__(self, texts, tokenizer, max_length=512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }

# Data Collator - Handles masking automatically
data_collator = transformers.DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15  # Standard 15% masking
)

# Training Arguments
training_args = transformers.TrainingArguments(
    output_dir='./mlm_model',
    num_train_epochs=1,  # Usually 1 is enough to avoid catastrophic forgetting
    per_device_train_batch_size=8,
    save_steps=1000,
    report_to=None
)

# Train
trainer = transformers.Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
    tokenizer=tokenizer
)
trainer.train()
```

### Key Parameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `mlm_probability` | 0.15 | סטנדרט בתעשייה, אל תשנה <!-- Industry standard, don't change --> |
| `per_device_train_batch_size` | 8 | MLM צורך הרבה זיכרון <!-- MLM consumes lots of memory --> |
| `num_train_epochs` | 1 | מונע Catastrophic Forgetting <!-- Prevents Catastrophic Forgetting --> |

### Critical Pitfalls

⚠️ **Static vs Dynamic Masking**: השתמש ב-DataCollator ולא במסכה סטטית ב-Dataset
<!-- Use DataCollator not static mask in Dataset -->

⚠️ **Special Tokens**: אל תסתיר `[CLS]`, `[SEP]`, `[MASK]` - הקוד הידני מחריג אותם:
<!-- Don't mask [CLS], [SEP], [MASK] - manual code excludes them: -->
```python
mask = (input_ids != tokenizer.cls_token_id) & (input_ids != tokenizer.sep_token_id)
```

### Manual MLM Dataset (For Understanding)

```python
import random
import torch

class MLMDataset(torch.utils.data.Dataset):
    """
    Manual MLM implementation showing the 80/10/10 masking strategy.
    Use this for learning; in production use DataCollatorForLanguageModeling.

    BERT Masking Strategy:
    - 80% → Replace with [MASK]
    - 10% → Replace with random token
    - 10% → Keep original token
    """
    def __init__(self, texts, tokenizer, max_length=512, mlm_probability=0.15):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mlm_probability = mlm_probability

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].flatten()
        attention_mask = encoding['attention_mask'].flatten()

        # Labels = copy of input (for loss calculation)
        labels = input_ids.clone()

        # Random mask selection (15% of tokens)
        rand = torch.rand(input_ids.shape)

        # ⚠️ CRITICAL: Don't mask special tokens!
        mask_arr = (rand < self.mlm_probability) & \
                   (input_ids != self.tokenizer.pad_token_id) & \
                   (input_ids != self.tokenizer.cls_token_id) & \
                   (input_ids != self.tokenizer.sep_token_id)

        # Apply 80/10/10 strategy
        for i in range(input_ids.shape[0]):
            if mask_arr[i]:
                prob = random.random()
                if prob < 0.8:  # 80% → [MASK]
                    input_ids[i] = self.tokenizer.mask_token_id
                elif prob < 0.9:  # 10% → random token
                    input_ids[i] = random.randint(0, self.tokenizer.vocab_size - 1)
                # else: 10% → keep original (no change needed)

        # ⚠️ Set labels to -100 for non-masked tokens (ignored in loss)
        labels[~mask_arr] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }
```

### Training with Validation (Complete Pattern)

```python
# Split dataset
val_size = 1000
train_size = len(dataset) - val_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

training_args = transformers.TrainingArguments(
    output_dir='./mlm_model',
    num_train_epochs=1,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=32,
    warmup_steps=500,
    weight_decay=0.01,
    logging_steps=100,
    eval_strategy="steps",  # ⚠️ Not 'evaluation_strategy' in newer versions
    eval_steps=500,
    save_steps=1000,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to=None,  # Disable wandb
)

trainer = transformers.Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    tokenizer=tokenizer,
)
trainer.train()

# Save training log
log_history = trainer.state.log_history
```

### Plot Training Results from Trainer

```python
import matplotlib.pyplot as plt
import pandas as pd

def plot_training_results(log_history):
    """Plot training and validation loss from Trainer log."""

    # Separate train and eval logs
    train_logs = [log for log in log_history if 'loss' in log and 'eval_loss' not in log]
    eval_logs = [log for log in log_history if 'eval_loss' in log]

    train_steps = [log['step'] for log in train_logs]
    train_losses = [log['loss'] for log in train_logs]

    eval_steps = [log['step'] for log in eval_logs]
    eval_losses = [log['eval_loss'] for log in eval_logs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Train + Validation Loss
    axes[0].plot(train_steps, train_losses, label='Training Loss', color='blue')
    axes[0].plot(eval_steps, eval_losses, label='Validation Loss', color='red')
    axes[0].set_xlabel('Steps')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Learning Rate (if available)
    lr_logs = [log for log in log_history if 'learning_rate' in log]
    if lr_logs:
        lr_steps = [log['step'] for log in lr_logs]
        lr_values = [log['learning_rate'] for log in lr_logs]
        axes[1].plot(lr_steps, lr_values, color='green')
        axes[1].set_xlabel('Steps')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Print final metrics
    if eval_logs:
        print(f"Final Validation Loss: {eval_logs[-1]['eval_loss']:.4f}")
    if train_logs:
        print(f"Final Training Loss: {train_logs[-1]['loss']:.4f}")

# Usage:
# plot_training_results(trainer.state.log_history)
```

### Results from Course

**SEC 10-K Financial Reports:**
- Training Loss: 1.10 → 0.78 (שיפור 29%) <!-- 29% improvement -->
- המודל למד לחזות מילים בהקשר פיננסי <!-- Model learned to predict words in financial context -->
- Training time: ~4h/epoch on GPU (12h for 3 epochs)

---

## 4. Zero-Shot Classification

### When to Use

**Use when:**
- אין דאטה מתויג (Training Data = 0) <!-- No labeled data -->
- המחלקות משתנות דינמית <!-- Classes change dynamically -->
- רוצים Baseline מהיר לפני השקעה בתיוג <!-- Want fast baseline before investing in labeling -->

### Two Approaches

```
Problem: סיווג ללא אימון
<!-- Problem: Classification without training -->
├─ Pipeline Approach → facebook/bart-large-mnli (מדויק יותר, איטי)
│  <!-- More accurate, slow -->
└─ Embeddings Approach → Dot product בין טקסט לשמות מחלקות (מהיר)
   <!-- Between text and class names (fast) -->
```

### Code Template - Pipeline Approach

```python
from transformers import pipeline

# Initialize Pipeline
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=0  # GPU
)

# Define Text and Candidates
text = "Music is generally defined as the art of arranging sound..."
candidate_labels = ['Humanities', 'Social science', 'Natural science']

# Predict
results = classifier(text, candidate_labels, multi_label=True)

# Output
for label, score in zip(results['labels'], results['scores']):
    print(f"{label}: {score:.3f}")
```

### Batch Classification (Multiple Texts)

```python
# ⚠️ CRITICAL: Use `sequences=` for batch processing (much faster!)
texts = df['extract'].iloc[:10].tolist()

# Single call for multiple texts
batch_results = classifier(
    sequences=texts,
    candidate_labels=candidate_labels,
    multi_label=False  # False = single best label per text
)

# batch_results is a list of dicts
for i, result in enumerate(batch_results):
    print(f"Text {i}: {result['labels'][0]} (score: {result['scores'][0]:.3f})")
```

### Wrapper Function for Robust Classification

```python
def classify_text(text, candidate_labels):
    """
    Safe wrapper for zero-shot classification.
    Returns None for empty/invalid texts.
    """
    if isinstance(text, str) and len(text) > 0:
        return classifier(
            sequences=text,
            candidate_labels=candidate_labels,
            multi_label=False
        )
    return None

# Apply to DataFrame column
# predictions = df['text'].apply(classify_text, candidate_labels=candidate_labels)
```

### Code Template - Embeddings Approach (Faster)

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-mpnet-base-v2')

# Encode text and labels
text_emb = model.encode(text)
label_embs = model.encode(candidate_labels)

# Dot product for similarity
scores = np.dot(label_embs, text_emb)
predicted = candidate_labels[np.argmax(scores)]
```

### Troubleshooting

**Problem: דיוק נמוך בקטגוריות מופשטות**
<!-- Problem: Low accuracy on abstract categories -->
- Cause: שמות קטגוריות לא תיאוריים <!-- Category names not descriptive -->
- Fix: שנה לשמות תיאוריים יותר, או השתמש ב-hypothesis template
  <!-- Change to more descriptive names, or use hypothesis template -->

### Results from Course

**Academic Disciplines Classification:**
- Task: סיווג טקסטים מויקיפדיה <!-- Classifying Wikipedia texts -->
- Accuracy: 31% (רנדומלי: 18%) <!-- random: 18% -->
- Top-k Accuracy: ~60%
- Lesson: Zero-shot נותן אינדיקציה טובה אך מתקשה בקטגוריות קרובות
  <!-- Zero-shot gives good indication but struggles with close categories -->

### vs. Alternatives

| Method | When to Prefer |
|--------|----------------|
| Zero-Shot | אין דאטה, גמישות נדרשת <!-- No data, flexibility needed --> |
| Supervised Fine-tuning | יש דאטה מתויג, דיוק וזמן ריצה חשובים <!-- Have labeled data, accuracy and runtime matter --> |

### GPT-2 / Decoder Models - Padding Fix

```python
# ⚠️ GPT-2 and decoder models don't have pad token by default!
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModel.from_pretrained("gpt2")

tokenizer.add_special_tokens({'pad_token': '[PAD]'})
model.resize_token_embeddings(len(tokenizer))
```

---

## 5. Hybrid Classification (Embeddings + Sklearn)

טכניקה קריטית לפרויקטים עם מעט דאטה - משיגה 90%+ דיוק עם אימון מהיר!
<!-- Critical technique for projects with little data - achieves 90%+ accuracy with fast training! -->

### When to Use

**Use when:**
- סט דאטה קטן יחסית <!-- Relatively small dataset -->
- רוצים להימנע מאימון כבד של רשת נוירונים <!-- Want to avoid heavy neural network training -->
- נדרש מודל פשוט יותר להסבר (Interpretability) <!-- Simpler model needed for explanation -->

### Code Template

```python
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold

# 1. Feature Extraction using Transformer
model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

# Text flattening (if needed for list-based data)
df['clean_text'] = df['raw_text'].apply(lambda x: ' '.join(x.split()))

# Create Embeddings
embeddings = df['text'].apply(lambda x: model.encode(x))
X = np.stack(embeddings.values)
y = df['label']

# 2. Train Simple Classifier
clf = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)

# 3. Validate with Cross-Validation
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
n_scores = cross_val_score(clf, X, y, scoring='accuracy', cv=cv)

print(f'Mean Accuracy: {np.mean(n_scores):.3f} (+/- {np.std(n_scores):.3f})')
```

### Results from Course

**Animal Classification:**
- Baseline (random): 37%
- Hybrid approach: 91.5% accuracy

### Baseline Validation (Shuffle Labels)

```python
# ⚠️ CRITICAL: Always compare to baseline to prove model actually learned!
# Shuffle labels to break correlation - should give random accuracy

y_baseline = y.copy().sample(frac=1).reset_index(drop=True)  # Shuffle labels

cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
baseline_scores = cross_val_score(clf, X, y_baseline, scoring='accuracy', cv=cv)

print(f'Baseline (shuffled): {np.mean(baseline_scores):.3f}')
print(f'Model accuracy: {np.mean(n_scores):.3f}')
print(f'Improvement over random: {np.mean(n_scores) - np.mean(baseline_scores):.3f}')
```

**Why This Matters:**
- If model accuracy ≈ baseline → model didn't learn anything meaningful
- Baseline should be ~1/num_classes for balanced data
- Always report both to prove your features contain signal!

### t-SNE Visualization with Class Coloring

```python
from openTSNE import TSNE
import matplotlib.pyplot as plt
import numpy as np

# 1. Fit t-SNE with cosine metric (best for embeddings!)
tsne = TSNE(perplexity=15, metric='cosine', random_state=42)
tsne_embedding = tsne.fit(np.stack(df['embeddings']))

# 2. Plot with class coloring
fig, ax = plt.subplots(figsize=(10, 10))

# Background: all points in black
plt.scatter(tsne_embedding[:, 0], tsne_embedding[:, 1], s=1, color='k')

# Overlay: color by class (top N classes for readability)
top_classes = df['class'].value_counts()[:7].index
for class_name in top_classes:
    mask = df['class'] == class_name
    plt.scatter(
        tsne_embedding[mask, 0],
        tsne_embedding[mask, 1],
        s=5,
        label=class_name
    )

plt.legend()
plt.title("t-SNE of Embeddings - Colored by Class")
plt.show()
```

**Key Parameters:**
| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| `perplexity` | 15-50 | Lower for small datasets |
| `metric` | `'cosine'` | **Always** for text embeddings! |
| `random_state` | 42 | For reproducibility |

---

## 6. Specialized Pipelines (Translation & QA)

מודלים מוכנים למשימות ספציפיות ללא אימון נוסף.
<!-- Ready models for specific tasks without additional training -->

### Decision Logic

```
Problem: משימה ספציפית ללא דאטה
<!-- Problem: Specific task without data -->
├─ Translation En->Ru → Helsinki-NLP/opus-mt-ru-en
├─ Translation Any->Any → facebook/m2m100_418M (requires lang codes!)
├─ Question Answering → deepset/roberta-base-squad2
├─ Code Embeddings → microsoft/codebert-base
└─ Summarization → sshleifer/distilbart-cnn-12-6
```

### Code Template - M2M100 Translation

```python
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

model_name = "facebook/m2m100_418M"
tokenizer = M2M100Tokenizer.from_pretrained(model_name)
model = M2M100ForConditionalGeneration.from_pretrained(model_name)

text = "This is a test sentence."

# 1. Set source language
tokenizer.src_lang = "en"
encoded = tokenizer(text, return_tensors="pt")

# 2. Generate with forced target language (CRITICAL!)
generated_tokens = model.generate(
    **encoded,
    forced_bos_token_id=tokenizer.get_lang_id("he")  # Hebrew
)

# 3. Decode
result = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
print(result)
```

### Code Template - Question Answering

```python
from transformers import pipeline

qa_pipeline = pipeline('question-answering', model='deepset/roberta-base-squad2')

context = "Tel Aviv is the largest city in Israel via population..."
question = "What is the largest city?"

result = qa_pipeline({'question': question, 'context': context})
# Output: {'score': 0.95, 'start': 0, 'end': 8, 'answer': 'Tel Aviv'}
```

### Batch Question Answering with DataFrame

```python
import wikipedia
import pandas as pd
from transformers import pipeline

# Load context from Wikipedia
wikipedia.set_lang("en")
page = wikipedia.page(title="Israel (country)")

# Setup QA pipeline
qa_pipeline = pipeline('question-answering', model='deepset/roberta-base-squad2', device=0)

# Define questions
questions = [
    'When Israel was established?',
    'What is the largest city in Israel?',
    'Who was the first prime minister of Israel?',
    'What is the capital of Israel?',
    'Which languages are spoken in Israel?',
]

# Batch processing with results collection
results = []
for question in questions:
    res = qa_pipeline({
        'question': question,
        'context': page.content
    })
    res['question'] = question
    results.append(res)

# Convert to DataFrame for analysis
results_df = pd.DataFrame(results)
print(results_df[['question', 'answer', 'score']])
```

**Output:**
| question | answer | score |
|----------|--------|-------|
| When Israel was established? | May 14, 1948 | 0.85 |
| What is the largest city... | Tel Aviv | 0.92 |

### Critical Pitfalls

⚠️ **M2M100**: חובה להגדיר `forced_bos_token_id` לשפת היעד
<!-- Must set `forced_bos_token_id` to target language -->

⚠️ **GPT-2 Generation**: הוסף `pad_token_id=50256` למניעת שגיאות
<!-- Add `pad_token_id=50256` to prevent errors -->

---

## 7. Advanced Evaluation Metrics

"Accuracy" רגיל משקר - השתמש במטריקות מתקדמות!
<!-- Regular "Accuracy" lies - use advanced metrics! -->

### Top-K Accuracy (Zero-Shot)

```python
from sklearn.metrics import top_k_accuracy_score

# y_true = אינדקס הקטגוריה האמיתית
# y_score = הסתברויות לכל המחלקות
score = top_k_accuracy_score(
    y_true=correct_category_index,
    y_score=prediction_results[candidate_labels].values,
    k=5
)
print(f"Top-5 Accuracy: {score:.3f}")
```

### Top-K Baseline (Shuffled Labels)

```python
import random

# ⚠️ CRITICAL: Compare to baseline to prove model learned something!
y_baseline = correct_category_index.copy()
random.shuffle(y_baseline)

baseline_score = top_k_accuracy_score(
    y_true=y_baseline,
    y_score=prediction_results[candidate_labels].values,
    k=2
)

model_score = top_k_accuracy_score(
    y_true=correct_category_index,
    y_score=prediction_results[candidate_labels].values,
    k=2
)

print(f"Top-2 Baseline (random): {baseline_score:.3f}")
print(f"Top-2 Model: {model_score:.3f}")
print(f"Improvement: {model_score - baseline_score:.3f}")
```

**Course Results:** Accuracy 31% → Top-5 Accuracy 60%

### Correlation for Similarity Tasks

```python
import scipy.stats as stats

# מרחק vs. תיוג (is_duplicate)
# distance vs. label
correlation = stats.pearsonr(distances, labels)
print(f"Correlation: {correlation[0]:.3f}")
```

### ROC AUC Comparison

```python
from sklearn.metrics import roc_auc_score

auc = roc_auc_score(y_true, y_scores)
# Course: Transformer 0.83 vs Doc2Vec 0.74
```

### Complete Question Similarity Workflow (Quora Example)

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances
from sklearn.metrics import roc_auc_score, roc_curve
import pandas as pd
import os
from tqdm.auto import tqdm

# ========== 1. Load Data ==========
data = pd.read_csv('questions.csv.zip', index_col='id')
data.dropna(inplace=True)  # ⚠️ Critical for embeddings!

# ========== 2. Extract UNIQUE Questions ==========
# Optimization: Each question appears once, even if in multiple pairs
questions_1 = data[['qid1', 'question1']].rename(columns={'qid1':'qid', 'question1':'question'})
questions_2 = data[['qid2', 'question2']].rename(columns={'qid2':'qid', 'question2':'question'})

unique_questions = pd.concat([questions_1, questions_2])
unique_questions.drop_duplicates(subset=['qid'], inplace=True, ignore_index=True)
unique_questions.set_index('qid', drop=True, inplace=True)

print(f"Total pairs: {len(data)}, Unique questions: {len(unique_questions)}")

# ========== 3. Embed Unique Questions (Cache!) ==========
embeddings_file = 'question_embeddings.pickle'

if not os.path.isfile(embeddings_file):
    model = SentenceTransformer('paraphrase-MiniLM-L6-v2')  # Fast model
    tqdm.pandas()
    unique_questions['embeddings'] = unique_questions['question'].progress_apply(model.encode)
    unique_questions.to_pickle(embeddings_file)
else:
    unique_questions = pd.read_pickle(embeddings_file)

unique_questions.reset_index(drop=False, inplace=True)

# ========== 4. Merge Embeddings to Pairs ==========
# Attach embedding for question 1
data = data.merge(
    unique_questions[['qid', 'embeddings']],
    left_on='qid1',
    right_on='qid',
    how='left'
)
data.rename(columns={'embeddings': 'embeddings_1'}, inplace=True)
data.drop('qid', axis=1, inplace=True)

# Attach embedding for question 2
data = data.merge(
    unique_questions[['qid', 'embeddings']],
    left_on='qid2',
    right_on='qid',
    how='left'
)
data.rename(columns={'embeddings': 'embeddings_2'}, inplace=True)
data.drop('qid', axis=1, inplace=True)

# ========== 5. Calculate Distances ==========
tqdm.pandas()
data['distance'] = data.progress_apply(
    lambda row: cosine_distances(
        row['embeddings_1'].reshape(1, -1),
        row['embeddings_2'].reshape(1, -1)
    ).item(),
    axis=1
)

# ========== 6. Evaluate with ROC AUC ==========
# ⚠️ CRITICAL: Invert labels for distance-based similarity!
# is_duplicate=1 means similar → low distance
# ROC expects: higher score = positive class
auc = roc_auc_score(
    y_true=1 - data['is_duplicate'],  # ← Invert!
    y_score=data['distance']
)
print(f"ROC AUC: {auc:.3f}")

# Correlation check
print(f"Correlation (distance vs is_duplicate): {data[['is_duplicate', 'distance']].corr().iloc[0,1]:.3f}")

# Plot ROC curve
fpr, tpr, _ = roc_curve(y_true=1 - data['is_duplicate'], y_score=data['distance'])
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'Sentence Embeddings ROC (AUC={auc:.2f})')
```

**Key Insights:**
1. **Embed unique items only** - Saves computation when items repeat in multiple pairs
2. **Cache embeddings to file** - 3h40m computation, save once!
3. **Merge pattern** - Use `merge()` to attach precomputed embeddings to pairs
4. **Invert labels for ROC** - Distance-based similarity needs `1 - is_duplicate`

---

## 8. Debugging & Data Hygiene

### Pro Setup Block (Start of Every Notebook!)

```python
import os
import pandas as pd
import torch

# 1. CRITICAL: Debug GPU errors (makes them sync)
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

# 2. Text Cleaning (BERT is sensitive to formatting!)
df['clean_text'] = df['raw_text'].apply(lambda x: ' '.join(x.split()))

# 3. Caching Pattern (saves hours!)
results_file = 'heavy_computation_results.pkl'
if not os.path.isfile(results_file):
    # --- Heavy Lifting ---
    from tqdm.auto import tqdm
    tqdm.pandas()
    df['embeddings'] = df['text'].progress_apply(model.encode)
    # ---------------------
    df.to_pickle(results_file)
else:
    df = pd.read_pickle(results_file)
```

### Text Cleaning Importance

⚠️ רווחים כפולים ושורות חדשות הורסים את ה-Tokenization!
<!-- Double spaces and newlines destroy Tokenization! -->

```python
# Before: "Hello\n\n  world"
# After:  "Hello world"
clean_text = ' '.join(raw_text.split())
```

---

## 9. Fine-Tuning Hyperparameters (Trainer)

### Recommended Settings

```python
training_args = transformers.TrainingArguments(
    output_dir='./model',
    num_train_epochs=1,
    per_device_train_batch_size=8,   # Low - saves gradients
    per_device_eval_batch_size=32,   # High - no gradients saved
    warmup_steps=500,                # Gradual start
    weight_decay=0.01,               # Regularization
    eval_strategy="steps",           # Monitor during training
    save_steps=1000,
)
```

### Key Parameters

| Parameter | Value | Why |
|-----------|-------|-----|
| `warmup_steps` | 500 | התחממות הדרגתית לפני עדכון אגרסיבי <!-- Gradual warmup before aggressive updates --> |
| `weight_decay` | 0.01 | רגולריזציה למניעת Overfitting <!-- Regularization to prevent Overfitting --> |
| `eval_strategy` | "steps" | עצירה מוקדמת אם Loss עולה <!-- Early stopping if Loss increases --> |

---

## 10. Manual Evaluation Logic (Non-Trainer)

כשלא משתמשים ב-Trainer, חישוב Accuracy ידני:
<!-- When not using Trainer, manual Accuracy calculation: -->

```python
def evaluate_model(model, data_loader, device):
    model.eval()  # CRITICAL: Disables dropout

    loss_sum = 0
    correct_preds = 0
    total_samples = 0

    with torch.no_grad():  # CRITICAL: Saves memory
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss_sum += outputs.loss.item()

            # Multi-class accuracy
            predictions = outputs.logits.argmax(dim=1)
            true_labels = labels.argmax(dim=1)  # If one-hot encoded

            correct_preds += (predictions == true_labels).sum().item()
            total_samples += len(labels)

    avg_loss = loss_sum / len(data_loader)
    accuracy = correct_preds / total_samples
    return avg_loss, accuracy
```

---

## 11. Logging & Plotting (Trainer)

חילוץ והצגת Loss מה-Trainer:
<!-- Extracting and displaying Loss from Trainer: -->

```python
import pandas as pd
import matplotlib.pyplot as plt

def running_mean(data, window_size=10):
    return pd.Series(data).rolling(window=window_size, min_periods=1).mean().tolist()

# Extract from trainer.state.log_history
train_loss = [x['loss'] for x in log_history if 'loss' in x]
eval_loss = [x['eval_loss'] for x in log_history if 'eval_loss' in x]

plt.figure(figsize=(12, 5))
plt.plot(running_mean(train_loss), label='Training Loss (smoothed)')
plt.plot(eval_loss, label='Validation Loss', marker='o')
plt.xlabel('Steps')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.show()
```

---

## 12. Zero-Shot Optimization (Embeddings vs NLI)

### Speed Comparison

| Method | Speed | Accuracy |
|--------|-------|----------|
| Embeddings (Dot Product) | מהיר פי 10-100 <!-- 10-100x faster --> | קצת פחות מדויק <!-- Slightly less accurate --> |
| Pipeline (bart-large-mnli) | איטי <!-- Slow --> | מדויק יותר <!-- More accurate --> |

### Embeddings-based Zero-Shot (Fast)

```python
import numpy as np

# CRITICAL: Normalize embeddings!
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
class_embeddings = class_embeddings / np.linalg.norm(class_embeddings, axis=1, keepdims=True)

# Dot product of normalized vectors = Cosine Similarity
scores = np.dot(embeddings, class_embeddings.T)

# Decision
predictions = np.argmax(scores, axis=1)
```

### Reusable Embeddings Utility (AutoModel)

```python
def get_embeddings(texts, model, tokenizer, device, max_length=8192):
    """
    Extract normalized embeddings using AutoModel.
    Works with Alibaba-NLP/gte-* and similar models.

    Returns: numpy array of shape (n_texts, embedding_dim)
    """
    if isinstance(texts, str):
        texts = [texts]

    batch_dict = tokenizer(
        texts,
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors='pt'
    )
    batch_dict = {k: v.to(device) for k, v in batch_dict.items()}

    with torch.no_grad():
        outputs = model(**batch_dict)

    # Extract CLS token embedding
    embeddings = outputs.last_hidden_state[:, 0]
    embeddings = embeddings.cpu().detach().numpy()

    # ⚠️ CRITICAL: L2 Normalize for cosine similarity!
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    return embeddings

# Usage:
# tokenizer = AutoTokenizer.from_pretrained('Alibaba-NLP/gte-base-en-v1.5', trust_remote_code=True)
# model = AutoModel.from_pretrained('Alibaba-NLP/gte-base-en-v1.5', trust_remote_code=True).to(device)
# embeddings = get_embeddings(["some text"], model, tokenizer, device)
```

### Practical Zero-Shot Sentiment (Class Labels as Embeddings)

⚠️ **Key Insight**: Encode class NAMES as embeddings, then compute similarity!

```python
# Define class labels as natural language
class_labels = ["Bad movie", "Good movie"]  # or ["Negative sentiment", "Positive sentiment"]

# Get embeddings for both reviews AND class labels
review_embeddings = get_embeddings(reviews, model, tokenizer, device)
class_embeddings = get_embeddings(class_labels, model, tokenizer, device)

# Dot product of normalized embeddings = Cosine Similarity
similarity_matrix = np.dot(review_embeddings, class_embeddings.T)

# Results DataFrame for analysis
results_df = pd.DataFrame(similarity_matrix, columns=class_labels)
results_df['verdict'] = np.where(
    results_df['Bad movie'] > results_df['Good movie'],
    'Negative',
    'Positive'
)
print(results_df)
#    Bad movie  Good movie   verdict
# 0   0.329     0.312        Negative  ✅
# 1   0.469     0.313        Negative  ✅
# 2   0.530     0.421        Negative  ✅
```

**Label Wording Matters!** Try different phrasings:
- "Bad movie" vs "Terrible film"
- "Good movie" vs "Great movie" vs "Excellent film"

Different wordings can significantly affect classification accuracy!

### AutoModel vs SentenceTransformer Comparison

| Aspect | AutoModel | SentenceTransformer |
|--------|-----------|---------------------|
| **Setup** | tokenizer + model + manual code | One line |
| **Normalization** | ⚠️ Manual (easy to forget!) | ✅ Automatic |
| **Pooling** | Manual (CLS or mean) | ✅ Automatic |
| **Speed** | Same | Same |
| **Flexibility** | Full control | Less control |
| **Recommended** | Learning/debugging | Production |

```python
# SentenceTransformer equivalent (much simpler!)
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('Alibaba-NLP/gte-large-en-v1.5', trust_remote_code=True)

review_embeddings = model.encode(reviews)  # Already normalized!
class_embeddings = model.encode(class_labels)

similarity_matrix = cosine_similarity(review_embeddings, class_embeddings)
```

---

## 13. Advanced t-SNE Visualization

### Using openTSNE (Faster than sklearn)

```python
from openTSNE import TSNE
import matplotlib.pyplot as plt

# Use cosine metric for NLP!
tsne = TSNE(perplexity=15, metric='cosine', random_state=42)
tsne_embedding = tsne.fit(embeddings_matrix)

# Layered plotting
fig, ax = plt.subplots(figsize=(10, 10))

# Background: all points in black
plt.scatter(tsne_embedding[:, 0], tsne_embedding[:, 1], s=1, color='k', alpha=0.3)

# Highlight specific classes
for category in ['Mammalia', 'Reptilia', 'Aves']:
    mask = df['class'] == category
    plt.scatter(tsne_embedding[mask, 0], tsne_embedding[mask, 1], s=5, label=category)

plt.legend()
plt.title('Embeddings Visualization (t-SNE)')
plt.show()
```

---

## 14. Modern Models Parameters

### Working with New Models (Alibaba, ModernBERT)

| Parameter | Value | When |
|-----------|-------|------|
| `trust_remote_code` | `True` | Alibaba-NLP, custom models |
| `max_length` | 8192 | Modern models support long context |
| `padding` | `'max_length'` | MLM requires uniform length |

### Manual Normalization (AutoModel)

```python
# When using AutoModel (not sentence-transformers)
embeddings = outputs.last_hidden_state[:, 0]  # CLS token
embeddings = embeddings.cpu().detach().numpy()

# CRITICAL: L2 Normalization
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
```

---

## 15. Bi-Encoders for Information Retrieval (MNRL)

אימון מודלי Embedding לאחזור מידע סמנטי (Semantic Search) באמצעות Multiple Negatives Ranking Loss.
<!-- Training Embedding models for semantic information retrieval using Multiple Negatives Ranking Loss -->

### When to Use

**Use Bi-Encoder when:**
- חיפוש סמנטי על כמות גדולה של מסמכים <!-- Semantic search on large document collections -->
- נדרש אחזור מהיר עם Vector DB <!-- Fast retrieval with Vector DB needed -->
- יש זוגות חיוביים (שאלה + תשובה רלוונטית) <!-- Have positive pairs (question + relevant answer) -->

**Don't use when:**
- נדרש דיוק מקסימלי על מסמך בודד → Cross-Encoder
  <!-- Maximum accuracy on single document needed → Cross-Encoder -->
- נדרשת הבחנה בין מסמכים דומים מאוד (Hard Negatives)
  <!-- Need to distinguish between very similar documents -->

### Decision Logic

```
Problem: בחירת ארכיטקטורה לחיפוש
<!-- Problem: Choosing search architecture -->
├─ צריך דיוק מקסימלי על סט קטן → Cross-Encoder
│  <!-- Need maximum accuracy on small set -->
└─ צריך מהירות + Vector DB → Bi-Encoder
    ├─ יש רק זוגות חיוביים → MNRL (In-batch negatives)
    │  <!-- Only have positive pairs -->
    └─ צריך הבחנה דקה → Triplet Loss + Hard Negatives
       <!-- Need fine distinction -->
```

### Architecture Options

| Architecture | Configuration | Use When |
|--------------|---------------|----------|
| **Bi-Encoder (Shared)** | מודל BERT יחיד <!-- Single BERT model --> | טקסטים דומים סמנטית <!-- Semantically similar texts --> |
| **Bi-Encoder (Dual)** | שני מודלים נפרדים <!-- Two separate models --> | Query קטן/מהיר + Document כבד (Offline) |

### Code Template - Mean Pooling (CRITICAL!)

```python
def mean_pooling(model_output, attention_mask):
    """Convert token embeddings to sentence embedding"""
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    # CRITICAL: Prevent division by zero!
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask
```

### Code Template - MNRL Training Loop

```python
import torch
import torch.nn.functional as F

# Get embeddings for queries and contexts
q_embeddings = mean_pooling(q_outputs, q_attention_mask)
c_embeddings = mean_pooling(c_outputs, c_attention_mask)

# Compute similarity matrix (all queries vs all contexts in batch)
scores = F.cosine_similarity(q_embeddings.unsqueeze(1), c_embeddings.unsqueeze(0), dim=-1)

# Labels: diagonal (query i matches context i)
labels = torch.arange(len(q_embeddings), device=device)

# CrossEntropy loss
loss_fn = torch.nn.CrossEntropyLoss()
loss = loss_fn(scores, labels)
loss.backward()
```

### Key Parameters

| Parameter | Value | Impact |
|-----------|-------|--------|
| `batch_size` | 64+ | גדול יותר = יותר negatives = מודל טוב יותר! <!-- Larger = more negatives = better model! --> |
| `max_length` | 128 | הגדל אם טקסטים נחתכים <!-- Increase if texts get truncated --> |
| `lr` | 2e-5 | סטנדרט ל-Transformer fine-tuning <!-- Standard for Transformer fine-tuning --> |

### Complete QADataset Template

```python
class QADataset(torch.utils.data.Dataset):
    """
    Dataset for Question-Answer pairs (MNRL training).

    ⚠️ Potential improvements (see Section 17):
    1. Use collate_fn instead of max_length padding
    2. Pre-tokenize for faster training
    """
    def __init__(self, df, tokenizer, max_length=128):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        question = self.df.iloc[idx]['QUESTION']
        context = self.df.iloc[idx]['CONTEXT']

        # Tokenize question and context separately
        tokenized_question = self.tokenizer(
            question,
            padding='max_length',  # ⚠️ Consider dynamic padding
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        tokenized_context = self.tokenizer(
            context,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'question_input_ids': tokenized_question['input_ids'].squeeze(),
            'question_attention_mask': tokenized_question['attention_mask'].squeeze(),
            'context_input_ids': tokenized_context['input_ids'].squeeze(),
            'context_attention_mask': tokenized_context['attention_mask'].squeeze()
        }
```

### Complete Training Function with Logging

```python
def train_mnrl_model(model, train_dataset, optimizer, loss_fn, num_epochs, batch_size):
    """
    Train embedding model with MNRL.
    Returns: DataFrame with loss per batch for plotting.
    """
    model.train()
    training_log = []

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True  # ⚠️ CRITICAL: Incomplete batches break MNRL!
    )

    for epoch in range(num_epochs):
        model.train()
        loop = tqdm(train_dataloader, leave=True)

        for batch_id, batch in enumerate(loop):
            # Move batch to device
            q_input_ids = batch['question_input_ids'].to(device)
            q_attention_mask = batch['question_attention_mask'].to(device)
            c_input_ids = batch['context_input_ids'].to(device)
            c_attention_mask = batch['context_attention_mask'].to(device)

            optimizer.zero_grad()

            # Get embeddings
            q_outputs = model(input_ids=q_input_ids, attention_mask=q_attention_mask)
            c_outputs = model(input_ids=c_input_ids, attention_mask=c_attention_mask)

            q_embeddings = mean_pooling(q_outputs, q_attention_mask)
            c_embeddings = mean_pooling(c_outputs, c_attention_mask)

            # MNRL: all queries vs all contexts in batch
            scores = torch.nn.functional.cosine_similarity(
                q_embeddings.unsqueeze(1),
                c_embeddings.unsqueeze(0),
                dim=-1
            )

            # Labels: diagonal (query i matches context i)
            labels = torch.arange(len(q_embeddings), device=device)

            loss = loss_fn(scores, labels)
            loss.backward()
            optimizer.step()

            loop.set_description(f"Epoch {epoch+1}/{num_epochs}")
            loop.set_postfix(loss=loss.item())

            training_log.append({
                'epoch': epoch + 1,
                'batch_id': batch_id,
                'loss': loss.item()
            })

    return pd.DataFrame(training_log)
```

### Model Save/Load with Resume Pattern

```python
import os

model_path = 'finetuned_model.pth'
tokenizer_path = 'finetuned_tokenizer'
log_path = 'training_log.csv'

# ⚠️ Check if already trained (saves hours!)
if not os.path.exists(model_path):
    # Train from scratch
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss()

    training_log = train_mnrl_model(
        model, train_dataset, optimizer, loss_fn,
        num_epochs=3, batch_size=64
    )

    # Save everything
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(tokenizer_path)
    training_log.to_csv(log_path, index=False)
else:
    # Load pretrained
    training_log = pd.read_csv(log_path)
    model = transformers.AutoModel.from_pretrained(model_path)
    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_path)
    model.to(device)

print(f"Initial loss: {training_log['loss'].iloc[0]:.4f}")
print(f"Final loss: {training_log['loss'].iloc[-1]:.4f}")
```

### Loss Functions Comparison

| Loss | Data Required | Pros | Cons |
|------|---------------|------|------|
| **MNRL** | Pairs `(Q, Pos)` | קל, יעיל, In-batch negatives <!-- Easy, efficient --> | רק Easy Negatives <!-- Only Easy Negatives --> |
| **Triplet Loss** | Triplets `(Q, Pos, Neg)` | שליטה ב-Hard Negatives <!-- Control over Hard Negatives --> | דורש בניית דאטה מורכב <!-- Requires complex data construction --> |

### MNRL Critical Warnings

1. **`drop_last=True` is MANDATORY!**
   - Incomplete batches break the diagonal assumption
   - Last batch may have fewer samples → wrong labels!

2. **Batch size directly affects quality:**
   - 64 samples = 63 in-batch negatives per query
   - Larger batch = more negatives = better model

3. **Training time:**
   - ~8 min/epoch on GPU for PubMedQA (~10K samples)
   - Plan accordingly!

### Results from Course

**PubMedQA (Medical QA):**
- Model: all-MiniLM-L6-v2, 3 epochs
- Loss: 3.76 → 3.34 (ירידה של 11%) <!-- 11% decrease -->

---

## 16. Data Engineering for Retrieval

בניית דאטה איכותי היא ההבדל בין מודל בינוני למודל מצוין!
<!-- Building quality data is the difference between mediocre and excellent models! -->

### Types of Negatives

```
Problem: המודל מחזיר תוצאות לא רלוונטיות
<!-- Problem: Model returns irrelevant results -->
├─ מתבלבל בין נושאים שונים → Random Negatives (In-batch מספיק)
│  <!-- Confused between different topics -->
├─ מחזיר דומים שלא עונים → Semi-hard Negatives (Clustering)
│  <!-- Returns similar but non-answering -->
└─ נכשל בדקויות ("כן" vs "לא") → Hard Negatives (BM25 Top-k)
   <!-- Fails on nuances -->
```

### Creating Training Data

**1. Synthesizing Positive Pairs (with LLM):**
```python
# Use LLM to generate queries for documents
prompt = """Generate 3 diverse search queries based on the following passage:
{passage}
"""
# 1-to-3 Diversity Rule: 3 queries per document!
```

**2. Mining Hard Negatives:**
```python
# Use BM25 to find misleading documents
from rank_bm25 import BM25Okapi

# Find documents with query keywords but WRONG answer
bm25 = BM25Okapi(corpus_tokenized)
hard_negatives = bm25.get_top_n(query_tokens, corpus, n=10)
# Filter out the actual positive
```

### Instruction Tuning (CRITICAL for Modern Models!)

```python
# DON'T just feed raw text!
# ADD instruction prefixes:

def __getitem__(self, idx):
    # For queries
    question_text = "Represent the query: " + self.df.iloc[idx]['QUESTION']
    # For documents
    context_text = "Represent the passage: " + self.df.iloc[idx]['CONTEXT']

    # Then tokenize...
```

### Data Splitting Warning

⚠️ **אל תשתמש ב-random split!**
<!-- Don't use random split! -->

```python
# WRONG - causes data leakage in research datasets
train, test = train_test_split(data, test_size=0.2)

# CORRECT - use pre-defined splits
train_data = data[data['split'] == 'train']
test_data = data[data['split'] == 'test']
```

---

## 17. Production Optimization (Hidden Gems)

טריקים מהערות המפתחים שחוסכים שעות!
<!-- Developer tips that save hours! -->

### A. Dynamic Padding (Save GPU!)

```python
# WRONG - wastes GPU on padding zeros
tokenizer(text, padding='max_length', max_length=128)

# CORRECT - pad to longest in batch only
from transformers import DataCollatorWithPadding

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
# Use in DataLoader
```

### B. Pre-tokenization (Remove CPU Bottleneck)

```python
# WRONG - tokenize in __getitem__ (slow!)
def __getitem__(self, idx):
    return self.tokenizer(self.texts[idx], ...)

# CORRECT - pre-tokenize once before training
class PreTokenizedDataset:
    def __init__(self, texts, tokenizer):
        # Tokenize ALL data upfront
        self.encodings = tokenizer(texts, truncation=True, padding=True)

    def __getitem__(self, idx):
        return {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
```

### C. Adaptive Loss Plotting

```python
def plot_loss(loss_values):
    # Adaptive window size for smooth visualization
    window_size = max(1, len(loss_values) // 50)
    smoothed = pd.Series(loss_values).rolling(window=window_size).mean()
    plt.plot(smoothed)
```

### D. Numerical Stability

```python
# ALWAYS use clamp to prevent division by zero!
sum_mask = torch.clamp(mask.sum(1), min=1e-9)
```

### Architecture Note: Space Alignment

בשימוש ב-Dual Encoders (שני מודלים נפרדים):
<!-- When using Dual Encoders (two separate models): -->
- המרחבים הווקטוריים חייבים להיות **מיושרים** (Aligned)
  <!-- Vector spaces must be **aligned** -->
- אי אפשר לקחת שני מודלים מאומנים בנפרד!
  <!-- Can't take two separately trained models! -->
- ה-Loss מכריח את המרחבים להתאחד
  <!-- Loss forces spaces to align -->

---

## Master Checklist

### Before Starting Any Project

- [ ] העתק `release_GPU_RAM()` לתא הראשון <!-- Copy to first cell -->
- [ ] הוסף `os.environ['CUDA_LAUNCH_BLOCKING'] = '1'`
- [ ] בדוק אם Hybrid (Embeddings + Sklearn) מספיק <!-- Check if sufficient -->
- [ ] נקה טקסט מרווחים כפולים <!-- Clean text from double spaces -->

### During Development

- [ ] השתמש ב-Caching (pickle) לתוצאות כבדות <!-- Use for heavy results -->
- [ ] בדוק Top-K Accuracy ולא רק Accuracy רגיל <!-- Check not just regular Accuracy -->
- [ ] נרמל Embeddings לפני Cosine Similarity <!-- Normalize before -->
- [ ] הפרד batch_size בין train (נמוך) ל-eval (גבוה) <!-- Separate between train (low) and eval (high) -->

### For Specific Tasks

- [ ] M2M100 Translation: הגדר `forced_bos_token_id` <!-- Set -->
- [ ] GPT-2: הוסף `pad_token_id=50256` <!-- Add -->
- [ ] New Models: הוסף `trust_remote_code=True` <!-- Add -->
- [ ] t-SNE: השתמש ב-`metric='cosine'` ו-openTSNE <!-- Use -->

### For Information Retrieval (NEW!)

- [ ] **Architecture:** Bi-Encoder למהירות, Cross-Encoder לדיוק
  <!-- Bi-Encoder for speed, Cross-Encoder for accuracy -->
- [ ] **Pooling:** השתמש ב-Mean Pooling עם `clamp(min=1e-9)`
  <!-- Use Mean Pooling with -->
- [ ] **Batch Size:** מקסימלי - יותר גדול = יותר negatives
  <!-- Maximum - larger = more negatives -->
- [ ] **Instructions:** הוסף "Represent the query/passage:" למודלים מודרניים
  <!-- Add to modern models -->
- [ ] **Data Split:** כבד את ה-split המקורי, לא random!
  <!-- Respect original split, not random! -->
- [ ] **Hard Negatives:** הוסף BM25 negatives לשיפור דיוק
  <!-- Add for accuracy improvement -->
- [ ] **Optimization:** Pre-tokenize + Dynamic Padding
- [ ] **Diversity:** 3 שאילתות לכל מסמך עם LLM
  <!-- 3 queries per document with LLM -->

---

## See Also

**Prerequisites**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Text cleaning before tokenization
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training fundamentals
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Evaluation metrics and validation

**Related Concepts**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core deep learning training concepts
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization
- [Clustering Algorithms](../../ml-advanced/reference/clustering_algorithms.md) - Clustering with embeddings

**Advanced Topics**
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Embedding models for RAG
- [Vector Stores](../../rag-retrieval/reference/vector_stores.md) - Storing and searching embeddings
- [Hybrid Search](../../rag-retrieval/reference/hybrid_search.md) - Combining semantic and keyword search

**Within This Skill**
- [Transformer Architecture](transformer_architecture.md) - Understanding the architecture
- [BERT Fundamentals](bert_fundamentals.md) - BERT-specific concepts
- [LLM Ecosystem](llm_ecosystem.md) - LLM model landscape
- [Prompt Engineering](prompt_engineering.md) - Effective prompting techniques
