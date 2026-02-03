# Data Sourcing, Synthetic Data & Augmentation for ML/DL

> Finding, creating, and preparing data for machine learning projects -- from public datasets to synthetic generation to the "no data" problem.

---

## Table of Contents

1. [Public Dataset Repositories](#1-public-dataset-repositories)
2. [HuggingFace Datasets Hub (Deep Dive)](#2-huggingface-datasets-hub)
3. [Synthetic Data Generation](#3-synthetic-data-generation)
4. [Using LLMs to Bootstrap Training Data](#4-using-llms-to-bootstrap-training-data)
5. [Data Augmentation Techniques](#5-data-augmentation-techniques)
6. [Web Scraping for Data Collection](#6-web-scraping-for-data-collection)
7. [Data Quality Assessment](#7-data-quality-assessment)
8. [Minimum Dataset Size Guidelines](#8-minimum-dataset-size-guidelines)
9. [Task-Specific Data Sources](#9-task-specific-data-sources)
10. [The "No Data" Problem](#10-the-no-data-problem)
11. [Active Learning](#11-active-learning)
12. [Decision Framework: How to Get Your Data](#12-decision-framework)
13. [Quick Reference](#quick-reference)

---

## 1. Public Dataset Repositories

### Tier 1: Primary Sources (Start Here)

| Repository | Datasets | Best For | Quality | Access |
|-----------|----------|----------|---------|--------|
| **[Kaggle](https://www.kaggle.com/datasets)** | 500,000+ | All ML tasks, competitions | Variable (community) | Free, API + web |
| **[HuggingFace Hub](https://huggingface.co/datasets)** | 200,000+ | NLP, LLM, multimodal | High (curated) | Free, `load_dataset()` |
| **[Papers With Code](https://paperswithcode.com/datasets)** | 10,000+ | Research benchmarks | Very High (peer-reviewed) | Free, linked to papers |
| **[UCI ML Repository](https://archive.ics.uci.edu/)** | 688 | Classical ML, tabular | High (academic) | Free, direct download |
| **[Google Dataset Search](https://datasetsearch.research.google.com/)** | Aggregator | Finding datasets across the web | Variable | Free, search engine |

### Tier 2: Domain & Cloud Sources

| Repository | Best For | Notes |
|-----------|----------|-------|
| **[AWS Open Data Registry](https://registry.opendata.aws/)** | Large-scale cloud data (satellite, genomics, weather) | Free storage, direct S3 access, NASA partnership |
| **[OpenML](https://www.openml.org/)** | Reproducible ML research, AutoML benchmarks | Integrates with scikit-learn, mlr, WEKA |
| **[Common Crawl](https://commoncrawl.org/)** | Web-scale text for NLP/LLM pretraining | Petabytes of raw web crawl data |
| **[data.gov](https://data.gov/)** (US) | Government, census, health, economics | 300,000+ datasets |
| **[data.gov.uk](https://data.gov.uk/)** (UK) | UK government open data | Transport, health, environment |
| **[EU Open Data Portal](https://data.europa.eu/)** | European statistics, regulations | Multi-language |
| **[World Bank Open Data](https://data.worldbank.org/)** | Economic indicators, development | Global coverage, API access |

### Tier 3: Specialized Repositories

| Repository | Domain | Key Datasets |
|-----------|--------|-------------|
| **[PhysioNet / MIMIC](https://physionet.org/)** | Healthcare | MIMIC-IV (ICU records), ECG data |
| **[Waymo Open Dataset](https://waymo.com/open/)** | Autonomous driving | LiDAR, camera, 3D annotations |
| **[KITTI](http://www.cvlibs.net/datasets/kitti/)** | Computer vision, driving | Stereo, optical flow, 3D detection |
| **[Free Music Archive](https://freemusicarchive.org/)** | Audio ML | Music classification, generation |
| **[Metatext NLP](https://metatext.io/datasets)** | NLP tasks | ~1,000 NLP benchmarks, multilingual |

### How to Access Kaggle Datasets Programmatically

```python
# Install: pip install kaggle
# Place kaggle.json in ~/.kaggle/ (or %USERPROFILE%\.kaggle\ on Windows)

import kaggle

# Search datasets
kaggle.api.dataset_list(search="sentiment analysis")

# Download specific dataset
kaggle.api.dataset_download_files(
    "yelp-dataset/yelp-dataset",
    path="./data/",
    unzip=True
)
```

---

## 2. HuggingFace Datasets Hub

HuggingFace provides the most ML-workflow-integrated dataset access, with direct support for PyTorch, TensorFlow, and JAX.

### Basic Usage

```python
# Install: pip install datasets
from datasets import load_dataset

# Load a full dataset (returns DatasetDict with train/test/validation splits)
dataset = load_dataset("imdb")
print(dataset)
# DatasetDict({
#     train: Dataset({features: ['text', 'label'], num_rows: 25000})
#     test:  Dataset({features: ['text', 'label'], num_rows: 25000})
# })

# Load a specific split
train_data = load_dataset("imdb", split="train")

# Access rows
print(train_data[0])  # First example
print(train_data["text"][:3])  # First 3 texts
```

### Loading with Configurations (Sub-datasets)

```python
# Some datasets have multiple configurations
# Example: GLUE benchmark has mrpc, sst2, cola, etc.
dataset = load_dataset("glue", "mrpc", split="train")

# Check available configs
from datasets import get_dataset_config_names
configs = get_dataset_config_names("glue")
print(configs)  # ['cola', 'sst2', 'mrpc', 'qqp', ...]
```

### Loading Local Files

```python
# CSV
dataset = load_dataset("csv", data_files="my_data.csv")

# JSON / JSONL
dataset = load_dataset("json", data_files="my_data.jsonl")

# Multiple files
dataset = load_dataset("csv", data_files={
    "train": "train.csv",
    "test": "test.csv"
})

# From a directory
dataset = load_dataset("imagefolder", data_dir="./images/")
# Expects: images/class1/img1.jpg, images/class2/img2.jpg, ...
```

### Streaming Large Datasets (No Full Download)

```python
# For datasets larger than your disk
dataset = load_dataset("allenai/c4", streaming=True)

# Iterate without downloading everything
for example in dataset["train"]:
    process(example)
    break  # Just checking first example
```

### Inspect Before Downloading

```python
from datasets import load_dataset_builder

builder = load_dataset_builder("imdb")
print(builder.info.description)
print(builder.info.features)
print(builder.info.dataset_size)  # Size in bytes
print(builder.info.splits)        # Available splits and their sizes
```

### Convert to PyTorch/TensorFlow

```python
# PyTorch
dataset = load_dataset("imdb", split="train")
dataset.set_format("torch")  # Now returns torch tensors

# Or use with DataLoader
from torch.utils.data import DataLoader
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# TensorFlow
dataset = load_dataset("imdb", split="train")
tf_dataset = dataset.to_tf_dataset(
    columns=["text"],
    label_cols=["label"],
    batch_size=32,
    shuffle=True
)
```

### Popular HuggingFace Datasets by Task

| Task | Dataset | Size | Load Command |
|------|---------|------|-------------|
| Sentiment Analysis | `imdb` | 50K reviews | `load_dataset("imdb")` |
| Question Answering | `squad` | 100K+ QA pairs | `load_dataset("squad")` |
| Text Classification | `ag_news` | 120K articles | `load_dataset("ag_news")` |
| Translation | `wmt16` | Millions | `load_dataset("wmt16", "de-en")` |
| Summarization | `cnn_dailymail` | 300K articles | `load_dataset("cnn_dailymail", "3.0.0")` |
| Image Classification | `cifar10` | 60K images | `load_dataset("cifar10")` |
| Object Detection | `coco` | 330K images | `load_dataset("detection-datasets/coco")` |
| Speech Recognition | `librispeech_asr` | 1000h audio | `load_dataset("openslr/librispeech_asr")` |

---

## 3. Synthetic Data Generation

### When to Use Synthetic Data

| Scenario | Use Synthetic? | Why |
|----------|---------------|-----|
| Privacy-sensitive data (medical, financial) | Yes | Avoids exposing real PII |
| Very small dataset (<100 samples) | Yes | Augment with synthetic examples |
| Rare edge cases / minority classes | Yes | Generate underrepresented scenarios |
| Testing & prototyping | Yes | Quick dataset creation |
| High-stakes production model | Mixed | Blend synthetic + real, validate carefully |
| Data distribution is simple & well-understood | Maybe | Real data is usually better if available |

### Best Practice: Mixing Real + Synthetic Data

```
Recommended ratio: Start with 70% real / 30% synthetic
- Monitor validation metrics as you increase synthetic ratio
- Never use ONLY synthetic data for final model
- Always validate synthetic data quality against real distribution
- Keep a 100% real test set for final evaluation
```

### Tool 1: Faker (Rule-Based Fake Data)

Best for: Test data, prototyping, simple tabular structures.

```python
# Install: pip install faker pandas
from faker import Faker
import pandas as pd

fake = Faker()
Faker.seed(42)  # Reproducibility

# Generate a customer dataset
data = []
for _ in range(1000):
    data.append({
        "name": fake.name(),
        "email": fake.email(),
        "address": fake.address(),
        "phone": fake.phone_number(),
        "company": fake.company(),
        "salary": fake.random_int(min=30000, max=150000),
        "hire_date": fake.date_between(start_date="-5y", end_date="today"),
        "department": fake.random_element(["Engineering", "Sales", "Marketing", "HR"])
    })

df = pd.DataFrame(data)
print(df.head())

# Faker supports 50+ locales
fake_de = Faker("de_DE")  # German
fake_ja = Faker("ja_JP")  # Japanese
print(fake_de.name())     # German-style names
```

**Faker limitations:** Generates independent values -- no learned correlations between columns. Use SDV/CTGAN when correlations matter.

### Tool 2: SDV (Synthetic Data Vault) -- ML-Based Generation

Best for: Generating tabular data that preserves real data statistical properties.

```python
# Install: pip install sdv
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata
import pandas as pd

# Load your real data
real_data = pd.read_csv("real_customers.csv")

# Step 1: Create metadata (auto-detect or manual)
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(real_data)

# Step 2: Choose a synthesizer

# Option A: GaussianCopula (fast, good for prototyping)
synthesizer = GaussianCopulaSynthesizer(metadata)

# Option B: CTGAN (deep learning, better for complex distributions)
synthesizer = CTGANSynthesizer(
    metadata,
    epochs=500,
    batch_size=500,
    verbose=True
)

# Step 3: Fit on real data
synthesizer.fit(real_data)

# Step 4: Generate synthetic data
synthetic_data = synthesizer.sample(num_rows=5000)

# Step 5: Evaluate quality
from sdv.evaluation.single_table import evaluate_quality
quality_report = evaluate_quality(real_data, synthetic_data, metadata)
print(quality_report)  # Scores 0-1 for column shapes, pair trends
```

**SDV Model Selection Guide:**

| Model | Speed | Quality | Best For |
|-------|-------|---------|----------|
| `GaussianCopulaSynthesizer` | Fast | Good | Quick prototyping, simple distributions |
| `CTGANSynthesizer` | Slow | Very Good | Complex patterns, mixed data types |
| `TVAESynthesizer` | Medium | Good | Small datasets, diverse outputs |
| `CopulaGANSynthesizer` | Slow | Very Good | Best of both copula + GAN |

### Tool 3: Synthetic Image Generation

```python
# Using Stable Diffusion for training data augmentation
# Install: pip install diffusers transformers torch
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

# Generate training images
prompts = [
    "a photo of a damaged car front bumper, insurance claim photo",
    "a photo of a scratched car door, parking lot damage",
    "a photo of a cracked windshield, close-up view",
]

for i, prompt in enumerate(prompts):
    image = pipe(prompt, num_inference_steps=50).images[0]
    image.save(f"synthetic_damage_{i}.png")
```

**Important caveats for synthetic images:**
- Generated images may contain artifacts that confuse models
- Always mix with real images (suggested: >50% real for production)
- Validate that synthetic images match your target distribution
- Consider domain-specific fine-tuned models (e.g., medical imaging)

### Validating Synthetic Data Quality

```python
import pandas as pd
import numpy as np
from scipy import stats

def validate_synthetic(real_df, synthetic_df, columns=None):
    """Compare real vs synthetic data distributions."""
    if columns is None:
        columns = real_df.select_dtypes(include=[np.number]).columns

    results = {}
    for col in columns:
        # Kolmogorov-Smirnov test
        ks_stat, ks_pvalue = stats.ks_2samp(real_df[col], synthetic_df[col])

        # Basic statistics comparison
        real_mean = real_df[col].mean()
        synth_mean = synthetic_df[col].mean()
        mean_diff_pct = abs(real_mean - synth_mean) / (abs(real_mean) + 1e-8) * 100

        results[col] = {
            "ks_statistic": round(ks_stat, 4),
            "ks_pvalue": round(ks_pvalue, 4),
            "distribution_match": "PASS" if ks_pvalue > 0.05 else "FAIL",
            "mean_diff_pct": round(mean_diff_pct, 2)
        }

    return pd.DataFrame(results).T

# Usage
report = validate_synthetic(real_data, synthetic_data)
print(report)
# Higher p-value = distributions are more similar (good!)
# PASS = synthetic distribution is statistically similar to real
```

---

## 4. Using LLMs to Bootstrap Training Data

This is one of the most powerful techniques when you have limited data. Research shows improvements of **3-26% in low-data regimes** with synthetic LLM augmentation.

### Strategy 1: Zero-Shot Generation

```python
from openai import OpenAI
import json

client = OpenAI()

def generate_training_examples(task_description, num_examples=50):
    """Use an LLM to generate labeled training data from scratch."""

    prompt = f"""Generate {num_examples} diverse training examples for the following task:

Task: {task_description}

For each example, provide:
1. The input text
2. The correct label
3. A brief explanation of why this label is correct

Return as a JSON array with keys: "text", "label", "reasoning"

Make examples diverse in:
- Length (short, medium, long)
- Complexity (simple, nuanced, edge cases)
- Style (formal, informal, technical)
- Include some borderline/ambiguous cases
"""

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.9  # Higher temperature for diversity
    )

    return json.loads(response.choices[0].message.content)

# Example: Generate sentiment analysis training data
examples = generate_training_examples(
    "Binary sentiment classification of product reviews (positive/negative)"
)
```

### Strategy 2: Few-Shot Amplification

```python
def amplify_dataset(seed_examples, target_count=500):
    """Use a few real examples to generate many more similar ones."""

    # Format seed examples
    seed_text = "\n".join([
        f"Text: {ex['text']}\nLabel: {ex['label']}"
        for ex in seed_examples[:10]  # Use up to 10 seeds
    ])

    prompt = f"""Here are real examples from a dataset:

{seed_text}

Generate {target_count} NEW examples that:
1. Follow the same patterns and style as the examples above
2. Cover edge cases and variations not in the originals
3. Maintain the same label distribution
4. Include diverse vocabulary and sentence structures
5. Some examples should be difficult/ambiguous

Return as JSON array with "text" and "label" keys.
"""

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.8
    )

    return json.loads(response.choices[0].message.content)
```

### Strategy 3: Self-Instruct Pipeline

Inspired by the Stanford Alpaca / Self-Instruct methodology:

```python
def self_instruct_pipeline(domain, num_rounds=5, examples_per_round=100):
    """Iterative data generation with quality filtering."""

    all_examples = []

    for round_num in range(num_rounds):
        # Step 1: Generate
        prompt = f"""Domain: {domain}
Previously generated topics: {[ex['text'][:50] for ex in all_examples[-20:]]}

Generate {examples_per_round} NEW and UNIQUE training examples.
Avoid duplicating any previously generated topics.
Focus on diversity and edge cases.
Return as JSON array with "input", "output", "difficulty" keys.
"""
        new_examples = call_llm(prompt)

        # Step 2: Quality filter
        filtered = []
        for ex in new_examples:
            # Filter out too-short examples
            if len(ex["input"]) < 20:
                continue
            # Filter out near-duplicates
            if is_too_similar(ex, all_examples, threshold=0.85):
                continue
            filtered.append(ex)

        # Step 3: Optional -- Use a second LLM to verify labels
        verified = verify_labels(filtered)

        all_examples.extend(verified)
        print(f"Round {round_num+1}: +{len(verified)} examples (total: {len(all_examples)})")

    return all_examples
```

### Key Research Findings (2025)

- Models trained on high-quality synthetic data achieve **85-95%** of real-data performance
- **Distribution matching** is critical: synthetic data must match real data in linguistic attributes (including "imperfect" features like typos, informal language)
- **Answer Augmentation** (generating varied answers to existing questions) works best when budget is low
- **New Question Generation** works best when you can afford more generation
- **Teacher-student distillation** (GPT-4 generates data, smaller model learns from it) is a proven pattern

---

## 5. Data Augmentation Techniques

### Image Augmentation

#### Albumentations (Recommended -- Fastest Library)

```python
# Install: pip install albumentations
import albumentations as A
import cv2

# Define augmentation pipeline
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.ShiftScaleRotate(
        shift_limit=0.1,
        scale_limit=0.2,
        rotate_limit=30,
        p=0.5
    ),
    A.GaussNoise(p=0.2),
    A.OneOf([
        A.MotionBlur(blur_limit=5),
        A.GaussianBlur(blur_limit=5),
        A.MedianBlur(blur_limit=5),
    ], p=0.3),
    A.CLAHE(p=0.2),  # Contrast Limited Adaptive Histogram Equalization
    A.CoarseDropout(  # Similar to Cutout / Random Erasing
        max_holes=8,
        max_height=32,
        max_width=32,
        p=0.3
    ),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Apply to a single image
image = cv2.imread("image.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
augmented = transform(image=image)["image"]

# With bounding boxes (for object detection)
transform_bbox = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]))

augmented = transform_bbox(
    image=image,
    bboxes=[[10, 20, 100, 200]],
    class_labels=["cat"]
)
```

#### torchvision Transforms

```python
from torchvision import transforms

# Training transforms (with augmentation)
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Validation transforms (NO augmentation!)
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
```

#### Advanced: MixUp and CutMix

```python
import torch
import numpy as np

def mixup(images, labels, alpha=0.2):
    """MixUp: blend two images and their labels."""
    lam = np.random.beta(alpha, alpha)
    batch_size = images.size(0)
    index = torch.randperm(batch_size)

    mixed_images = lam * images + (1 - lam) * images[index]
    label_a, label_b = labels, labels[index]
    return mixed_images, label_a, label_b, lam

def cutmix(images, labels, alpha=1.0):
    """CutMix: paste a patch from one image onto another."""
    lam = np.random.beta(alpha, alpha)
    batch_size = images.size(0)
    index = torch.randperm(batch_size)

    _, _, H, W = images.shape
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)

    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    images[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (H * W))

    return images, labels, labels[index], lam
```

### Text Augmentation

#### nlpaug Library

```python
# Install: pip install nlpaug
import nlpaug.augmenter.word as naw
import nlpaug.augmenter.sentence as nas

# Synonym replacement (uses WordNet)
synonym_aug = naw.SynonymAug(aug_src="wordnet", aug_max=2)
text = "The movie was absolutely wonderful and fantastic"
augmented = synonym_aug.augment(text, n=3)  # Generate 3 variants
print(augmented)
# ["The film was absolutely wonderful and fantastic",
#  "The movie was absolutely marvelous and fantastic",
#  "The movie was absolutely wonderful and great"]

# Contextual word embeddings (uses BERT)
context_aug = naw.ContextualWordEmbsAug(
    model_path="bert-base-uncased",
    action="substitute",
    aug_max=2
)
augmented = context_aug.augment(text)

# Back-translation (English -> German -> English)
# Requires: pip install sacremoses
back_trans_aug = naw.BackTranslationAug(
    from_model_name="facebook/wmt19-en-de",
    to_model_name="facebook/wmt19-de-en"
)
augmented = back_trans_aug.augment(text)

# Random word operations
random_aug = naw.RandomWordAug(action="swap")   # Swap word positions
delete_aug = naw.RandomWordAug(action="delete")  # Delete random words
```

#### Simple Text Augmentation (No Library)

```python
import random
import re

def simple_text_augment(text, techniques=None):
    """Basic text augmentation without external libraries."""
    if techniques is None:
        techniques = ["random_swap", "random_delete", "random_insert"]

    words = text.split()
    technique = random.choice(techniques)

    if technique == "random_swap" and len(words) > 1:
        i, j = random.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]

    elif technique == "random_delete" and len(words) > 3:
        del words[random.randint(0, len(words) - 1)]

    elif technique == "random_insert":
        # Duplicate a random word at a random position
        word = random.choice(words)
        pos = random.randint(0, len(words))
        words.insert(pos, word)

    return " ".join(words)
```

### Tabular Augmentation (Class Imbalance)

#### SMOTE and ADASYN

```python
# Install: pip install imbalanced-learn
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from sklearn.model_selection import train_test_split
import pandas as pd

# Load imbalanced dataset
df = pd.read_csv("imbalanced_data.csv")
X = df.drop("target", axis=1)
y = df["target"]

# IMPORTANT: Split BEFORE oversampling!
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# SMOTE: Generates synthetic minority samples via interpolation
smote = SMOTE(random_state=42, k_neighbors=5)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
print(f"After SMOTE:  {pd.Series(y_resampled).value_counts().to_dict()}")

# ADASYN: Focuses on harder-to-learn minority samples
adasyn = ADASYN(random_state=42)
X_resampled, y_resampled = adasyn.fit_resample(X_train, y_train)

# Borderline-SMOTE: Only oversamples near decision boundary
borderline = BorderlineSMOTE(random_state=42, kind="borderline-1")
X_resampled, y_resampled = borderline.fit_resample(X_train, y_train)
```

**Critical rule:** NEVER apply SMOTE/ADASYN before train/test split. Apply ONLY to training data within cross-validation folds, or your metrics will be inflated.

```python
# CORRECT: SMOTE inside cross-validation
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

pipeline = ImbPipeline([
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(random_state=42))
])

# SMOTE is applied only to training fold, not validation fold
scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1")
print(f"F1 scores: {scores.mean():.3f} +/- {scores.std():.3f}")
```

**When to use which:**

| Technique | Best For | Limitations |
|-----------|----------|-------------|
| **SMOTE** | General imbalance, continuous features | Can create noise in overlapping regions |
| **ADASYN** | When minority class has hard-to-learn regions | More aggressive, may overfit |
| **Borderline-SMOTE** | When decision boundary matters most | Ignores interior minority samples |
| **CTGAN** (SDV) | Complex distributions, mixed types | Slower, needs tuning |
| **Class weights** | When oversampling is not ideal | Doesn't add new data points |

### Audio Augmentation

```python
# Install: pip install audiomentations torchaudio
import audiomentations as AA

# Define audio augmentation pipeline
audio_transform = AA.Compose([
    AA.AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
    AA.TimeStretch(min_rate=0.8, max_rate=1.2, p=0.3),
    AA.PitchShift(min_semitones=-3, max_semitones=3, p=0.3),
    AA.Shift(min_shift=-0.5, max_shift=0.5, p=0.3),
    AA.Normalize(p=1.0),
])

# Apply
import numpy as np
audio = np.random.randn(16000).astype(np.float32)  # 1 second at 16kHz
augmented = audio_transform(samples=audio, sample_rate=16000)

# With torchaudio (simpler, built-in)
import torchaudio
import torchaudio.transforms as T

# Spectrogram augmentation (SpecAugment)
spec_augment = torch.nn.Sequential(
    T.FrequencyMasking(freq_mask_param=15),
    T.TimeMasking(time_mask_param=35),
)
```

### Data Augmentation Best Practices

```
1. ALWAYS apply augmentation ONLINE (during training), not offline
   - Online: Transform images at each epoch/batch when loading
   - Offline: Saves augmented copies to disk (wastes storage)

2. NEVER augment validation/test data
   - Training: WITH augmentation
   - Validation: WITHOUT augmentation (or minimal: just resize + normalize)
   - Test: WITHOUT augmentation

3. Monitor for diminishing returns
   - Plot learning curves with and without augmentation
   - Some augmentations help early but plateau quickly

4. Task-appropriate augmentation
   - Do NOT flip satellite images if orientation matters
   - Do NOT color-jitter if color is a key feature (e.g., defect detection)
   - Do NOT do random crops in object detection without adjusting bboxes

5. Combine techniques
   - Geometric (flip, rotate, crop) + Color (brightness, contrast) + Noise
   - Use A.OneOf() to randomly select one transform from a group
```

---

## 6. Web Scraping for Data Collection

### Ethical & Legal Framework (2025)

```
BEFORE SCRAPING, CHECK:
+-- Is the data publicly available?
|   +-- Yes: Likely legal, but check ToS
|   +-- No (login required): Higher legal risk
+-- Does robots.txt allow scraping?
|   +-- Yes: Proceed with rate limits
|   +-- No: Do NOT scrape (respect the signal)
+-- Is there an API available?
|   +-- Yes: USE THE API instead (preferred)
|   +-- No: Scraping may be justified
+-- Does the data contain personal information?
|   +-- Yes: GDPR/CCPA applies -- likely prohibited without consent
|   +-- No: Lower risk
+-- Is the content copyrighted?
|   +-- Yes: Fair use is uncertain for ML training
|   +-- No / CC-licensed: Proceed
```

**Key legal precedents (2025):**
- **LinkedIn vs hiQ Labs:** Scraping public profiles was ruled NOT a CFAA violation
- **Reddit vs Perplexity AI (2025):** Lawsuit for industrial-scale scraping to bypass licensing
- **KASPR fined 240,000 EUR:** French GDPR fine for scraping LinkedIn data without consent

### Python Tools Comparison

| Tool | Best For | JS Support | Speed | Complexity |
|------|----------|------------|-------|-----------|
| **BeautifulSoup + Requests** | Simple static pages | No | Fast | Easy |
| **Scrapy** | Large-scale crawling | Via Splash | Fastest | Complex |
| **Selenium** | Dynamic/JS-heavy sites | Native | Slowest | Medium |
| **Playwright** | Modern alternative to Selenium | Native | Fast | Medium |

### BeautifulSoup (Simple Scraping)

```python
# Install: pip install beautifulsoup4 requests
import requests
from bs4 import BeautifulSoup
import time

def scrape_with_ethics(url, delay=2):
    """Ethical scraping with rate limiting."""
    headers = {
        "User-Agent": "ResearchBot/1.0 (academic ML research; contact@example.com)"
    }

    time.sleep(delay)  # Rate limiting
    response = requests.get(url, headers=headers, timeout=30)

    if response.status_code != 200:
        print(f"Error {response.status_code} for {url}")
        return None

    soup = BeautifulSoup(response.text, "html.parser")
    return soup

# Example: Extract text content
soup = scrape_with_ethics("https://example.com/articles")
if soup:
    articles = soup.find_all("article")
    for article in articles:
        title = article.find("h2").get_text(strip=True)
        body = article.find("div", class_="content").get_text(strip=True)
        print(f"Title: {title}")
```

### Checking robots.txt Programmatically

```python
from urllib.robotparser import RobotFileParser

def can_scrape(url, user_agent="*"):
    """Check if scraping is allowed by robots.txt."""
    from urllib.parse import urlparse
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

    rp = RobotFileParser()
    rp.set_url(robots_url)
    rp.read()

    return rp.can_fetch(user_agent, url)

# Check before scraping
if can_scrape("https://example.com/data"):
    soup = scrape_with_ethics("https://example.com/data")
else:
    print("Scraping not allowed by robots.txt")
```

### API-Based Collection (Preferred Over Scraping)

```python
# Twitter/X API (via tweepy)
import tweepy

client = tweepy.Client(bearer_token="YOUR_BEARER_TOKEN")
tweets = client.search_recent_tweets(
    query="machine learning -is:retweet lang:en",
    max_results=100,
    tweet_fields=["created_at", "public_metrics"]
)

# Reddit API (via PRAW)
import praw

reddit = praw.Reddit(
    client_id="YOUR_ID",
    client_secret="YOUR_SECRET",
    user_agent="ML Research Bot"
)

for post in reddit.subreddit("machinelearning").hot(limit=100):
    print(post.title, post.score, post.selftext[:200])

# News API
import requests

response = requests.get("https://newsapi.org/v2/everything", params={
    "q": "artificial intelligence",
    "language": "en",
    "sortBy": "relevancy",
    "apiKey": "YOUR_KEY"
})
articles = response.json()["articles"]
```

---

## 7. Data Quality Assessment

### The EDA-First Approach

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def assess_data_quality(df):
    """Comprehensive data quality assessment."""
    report = {}

    # 1. Basic shape and types
    report["shape"] = df.shape
    report["dtypes"] = df.dtypes.value_counts().to_dict()

    # 2. Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    report["missing"] = missing_pct[missing_pct > 0].to_dict()

    # 3. Duplicates
    report["duplicate_rows"] = df.duplicated().sum()
    report["duplicate_pct"] = round(df.duplicated().sum() / len(df) * 100, 2)

    # 4. Cardinality (unique values per column)
    report["cardinality"] = {
        col: df[col].nunique() for col in df.columns
    }

    # 5. Class balance (for classification targets)
    for col in df.select_dtypes(include=["object", "category"]).columns:
        counts = df[col].value_counts()
        imbalance_ratio = counts.max() / counts.min()
        if imbalance_ratio > 5:
            report[f"IMBALANCED_{col}"] = {
                "ratio": round(imbalance_ratio, 1),
                "counts": counts.to_dict()
            }

    # 6. Outliers (IQR method)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outlier_counts = {}
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
        if outliers > 0:
            outlier_counts[col] = outliers
    report["outliers"] = outlier_counts

    return report

# Usage
df = pd.read_csv("my_data.csv")
quality = assess_data_quality(df)
for key, value in quality.items():
    print(f"\n{key}: {value}")
```

### Handling Missing Values Decision Tree

```
Missing Values Strategy:
+-- What % is missing?
|   +-- <5%: Drop rows (listwise deletion) or simple imputation
|   +-- 5-30%: Use imputation
|   +-- >30%: Consider dropping the column, or use advanced imputation
+-- Is missingness random (MCAR)?
|   +-- Yes: Mean/median imputation is OK
|   +-- No (MNAR/MAR): Use model-based imputation
+-- Data type?
    +-- Numeric: median (robust to outliers), mean, KNN imputer
    +-- Categorical: mode, "Unknown" category
    +-- Time series: forward fill, interpolation
```

```python
from sklearn.impute import SimpleImputer, KNNImputer

# Simple imputation
imputer = SimpleImputer(strategy="median")  # or "mean", "most_frequent"
X_imputed = imputer.fit_transform(X_train)

# KNN-based imputation (uses similar samples)
knn_imputer = KNNImputer(n_neighbors=5)
X_imputed = knn_imputer.fit_transform(X_train)

# For categorical: fill with mode or "Unknown"
df["category"] = df["category"].fillna("Unknown")
```

### Handling Outliers

```python
from sklearn.ensemble import IsolationForest

# Method 1: IQR (for univariate)
def remove_outliers_iqr(df, column, multiplier=1.5):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - multiplier * IQR
    upper = Q3 + multiplier * IQR
    return df[(df[column] >= lower) & (df[column] <= upper)]

# Method 2: Isolation Forest (for multivariate)
iso_forest = IsolationForest(contamination=0.05, random_state=42)
outlier_labels = iso_forest.fit_predict(X_train)
X_clean = X_train[outlier_labels == 1]  # Keep inliers

# Method 3: Z-score (for normally distributed data)
from scipy import stats
z_scores = np.abs(stats.zscore(df[numeric_cols]))
df_clean = df[(z_scores < 3).all(axis=1)]  # Remove z > 3
```

### Data Cleaning Best Practices

```
RECOMMENDED ORDER (based on 2025 research):
1. Remove exact duplicates
2. Fix structural errors (types, formats, inconsistent labels)
3. Handle missing values
4. Detect and handle outliers
5. Normalize/standardize numeric features
6. Encode categorical variables
7. Validate: re-check distributions and summary statistics

KEY PRINCIPLES:
- "Garbage in, garbage out" -- poor data quality requires exponentially
  more data to extract meaningful signal
- Document every cleaning step for reproducibility
- Keep the original data intact (clean a copy)
- Validate that cleaning improved (not hurt) downstream model performance
```

---

## 8. Minimum Dataset Size Guidelines

### Rules of Thumb

| Task / Model | Minimum Per Class | Comfortable | Notes |
|-------------|------------------|-------------|-------|
| **Linear/Logistic Regression** | 10x features | 50-100x features | "10x rule" |
| **Classical ML (RF, SVM, XGBoost)** | 1,000 per class | 10,000+ per class | Minimum for acceptable performance |
| **Deep Learning (from scratch)** | 5,000 per class | 50,000+ per class | Goodfellow et al. recommendation |
| **Fine-tuning pre-trained model** | 100-1,000 per class | 5,000+ per class | Transfer learning reduces data needs dramatically |
| **Image Classification (CNN)** | 1,000 per class | 5,000+ per class | With augmentation, can work with fewer |
| **Object Detection** | 1,000 per class with boxes | 5,000+ per class | Need high-quality bounding boxes |
| **NER (Named Entity Recognition)** | 1,000 annotated sentences | 10,000+ sentences | Entity-level annotation is expensive |
| **Text Classification** | 500-1,000 per class | 5,000+ per class | With pre-trained embeddings |
| **Time Series Forecasting** | 2x longest seasonal period | 5-10x seasonal period | Need enough cycles to learn patterns |
| **LLM Fine-tuning (LoRA/QLoRA)** | 500-1,000 examples | 5,000-50,000 | Quality > quantity for instruction tuning |

### Warning: Small Dataset Risks

Research from *npj Digital Medicine* (2024) found that **studies with N <= 300 significantly overestimate predictive power** (p = 0.005). Small datasets inflate metrics and create unreliable models.

### How to Determine If You Have Enough Data

```python
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt
import numpy as np

def plot_learning_curve(estimator, X, y, title="Learning Curve"):
    """Plot model performance vs training set size."""
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X, y,
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5,
        scoring="f1_weighted",
        n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, label="Training score")
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1)
    plt.plot(train_sizes, val_mean, label="Validation score")
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1)

    plt.xlabel("Training Set Size")
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

    # Check if curve is still rising (need more data)
    if val_mean[-1] - val_mean[-2] > 0.01:
        print("RECOMMENDATION: Validation score is still improving. More data would likely help.")
    else:
        print("RECOMMENDATION: Validation score has plateaued. More data may not help significantly.")

# Usage
from sklearn.ensemble import RandomForestClassifier
plot_learning_curve(RandomForestClassifier(), X, y)
```

---

## 9. Task-Specific Data Sources

### Complete Mapping: Task to Dataset

| ML Task | Primary Sources | Key Datasets | Typical Size Needed |
|---------|----------------|-------------|-------------------|
| **Image Classification** | ImageNet, CIFAR, HuggingFace | ImageNet (14M), CIFAR-10/100 (60K), Food-101, Oxford Pets | 1K-5K per class |
| **Object Detection** | COCO, VOC, Open Images | COCO (330K), Pascal VOC (11K), Open Images (9M) | 1K+ per class with boxes |
| **Image Segmentation** | COCO, ADE20K, Cityscapes | ADE20K (25K), Cityscapes (5K), LVIS | 1K+ with masks |
| **Text Classification** | HuggingFace, Kaggle | IMDb (50K), AG News (120K), Yelp (650K), Amazon Reviews | 500+ per class |
| **Named Entity Recognition** | HuggingFace, CoNLL | CoNLL-2003, OntoNotes, WNUT | 1K+ annotated sentences |
| **Question Answering** | HuggingFace | SQuAD (100K+), Natural Questions, TriviaQA | 5K+ QA pairs |
| **Machine Translation** | OPUS, WMT | WMT datasets, OPUS-100 | 100K+ parallel sentences |
| **Summarization** | HuggingFace | CNN/DailyMail (300K), XSum, SAMSum | 10K+ doc-summary pairs |
| **Sentiment Analysis** | Kaggle, HuggingFace | SST-2, IMDb, Twitter Sentiment | 1K+ per class |
| **Time Series Forecasting** | UCI, Kaggle, Yahoo Finance | ETTh/ETTm, Weather, Electricity | 2x seasonal period |
| **Recommendation Systems** | GroupLens, Amazon | MovieLens (25M), Amazon Reviews, Last.fm | 100K+ interactions |
| **Speech Recognition (ASR)** | OpenSLR, HuggingFace | LibriSpeech (1000h), Common Voice (30K+ hours), GigaSpeech | 100+ hours |
| **Speaker Verification** | VoxCeleb | VoxCeleb1/2 | 100K+ utterances |
| **Music Classification** | FMA, MagnaTagATune | Free Music Archive, GTZAN | 1K+ per genre |
| **Anomaly Detection** | Kaggle, UCI | Credit Card Fraud, NSL-KDD, MVTec AD | Depends on anomaly rate |
| **Medical Imaging** | PhysioNet, Grand Challenges | MIMIC-CXR, BraTS, ISIC Skin Lesions | 500+ per class (+ augmentation) |

---

## 10. The "No Data" Problem

When you have ZERO or very little data, use this decision tree:

```
I have NO data for my task. What do I do?
|
+-- Can a pre-trained model solve it directly?
|   +-- Yes: Use ZERO-SHOT classification
|   |   Tools: HuggingFace zero-shot pipeline, GPT-4, Claude
|   |   Expected: 60-80% accuracy for simple tasks
|   |
|   +-- Partially: Use FEW-SHOT learning
|       Provide 1-5 examples in the prompt
|       Expected: 70-90% accuracy
|
+-- Is there a related task with data?
|   +-- Yes: Use TRANSFER LEARNING
|   |   Fine-tune a pre-trained model on related data
|   |   Then adapt to your task with minimal examples
|   |
|   +-- No: Generate synthetic data
|       Use LLMs to bootstrap a training set
|       Then train a smaller, specialized model
|
+-- Can I get SOME labels affordably?
    +-- Yes: Use ACTIVE LEARNING
    |   Label the most informative examples first
    |   30-70% reduction in labeling effort
    |
    +-- No: Combine zero-shot + synthetic + self-training
        1. Use LLM for initial zero-shot predictions
        2. Keep high-confidence predictions as pseudo-labels
        3. Train a student model on pseudo-labels
        4. Iterate (self-training loop)
```

### Zero-Shot Classification (No Training Data Needed)

```python
# HuggingFace zero-shot classification pipeline
from transformers import pipeline

classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

text = "The new iPhone has an amazing camera and great battery life"
candidate_labels = ["technology", "sports", "politics", "business", "entertainment"]

result = classifier(text, candidate_labels)
print(result["labels"][0], result["scores"][0])
# technology 0.95

# For image classification
from transformers import pipeline

image_classifier = pipeline("zero-shot-image-classification", model="openai/clip-vit-large-patch14")
result = image_classifier(
    "photo.jpg",
    candidate_labels=["cat", "dog", "bird", "car"]
)
```

### Few-Shot with LLMs

```python
from openai import OpenAI

client = OpenAI()

def few_shot_classify(text, examples, labels):
    """Classify text using few-shot examples."""

    # Build few-shot prompt
    example_text = "\n".join([
        f"Text: {ex['text']}\nCategory: {ex['label']}"
        for ex in examples
    ])

    prompt = f"""Classify the following text into one of these categories: {', '.join(labels)}

Here are some examples:

{example_text}

Now classify this text:
Text: {text}
Category:"""

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content.strip()

# With just 3 examples per class!
examples = [
    {"text": "Stock market reaches all-time high", "label": "Finance"},
    {"text": "New treatment shows promise for cancer", "label": "Health"},
    {"text": "NASA launches new Mars rover", "label": "Science"},
]

result = few_shot_classify(
    "Researchers discover high-temperature superconductor",
    examples,
    ["Finance", "Health", "Science", "Sports"]
)
print(result)  # "Science"
```

### Transfer Learning (Leverage Pre-trained Models)

```python
# Image classification with minimal data using transfer learning
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# Load pre-trained model (trained on ImageNet's 14M images)
model = models.resnet50(pretrained=True)

# Freeze all layers except the final classifier
for param in model.parameters():
    param.requires_grad = False

# Replace final layer for your task
num_classes = 5  # Your number of classes
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Only train the new layer (works with as few as 100 images per class!)
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

# For text: use a pre-trained transformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=3  # Your number of classes
)
# Fine-tune on as few as 500-1000 examples
```

### Self-Training (Pseudo-Label) Pipeline

```python
def self_training_pipeline(labeled_data, unlabeled_data, model, threshold=0.9, rounds=5):
    """
    Self-training: Use model predictions on unlabeled data
    to expand the training set iteratively.
    """
    for round_num in range(rounds):
        # Step 1: Train on current labeled data
        model.fit(labeled_data["X"], labeled_data["y"])

        # Step 2: Predict on unlabeled data
        predictions = model.predict_proba(unlabeled_data["X"])
        confidences = predictions.max(axis=1)
        predicted_labels = predictions.argmax(axis=1)

        # Step 3: Select high-confidence predictions
        mask = confidences >= threshold
        new_X = unlabeled_data["X"][mask]
        new_y = predicted_labels[mask]

        if len(new_X) == 0:
            print(f"Round {round_num+1}: No new high-confidence predictions. Stopping.")
            break

        # Step 4: Add to labeled set, remove from unlabeled
        labeled_data["X"] = np.vstack([labeled_data["X"], new_X])
        labeled_data["y"] = np.concatenate([labeled_data["y"], new_y])
        unlabeled_data["X"] = unlabeled_data["X"][~mask]

        print(f"Round {round_num+1}: Added {mask.sum()} pseudo-labeled examples "
              f"(total labeled: {len(labeled_data['y'])})")

    return model
```

---

## 11. Active Learning

Active learning reduces labeling costs by **30-70%** by strategically selecting the most informative samples to label.

### Core Concept

```
Traditional ML:    Label ALL data randomly -> Train model
Active Learning:   Label SELECTED data intelligently -> Train better model with less labels

Loop:
1. Train model on small labeled set
2. Use model to score unlabeled pool
3. Select most informative/uncertain samples
4. Human labels selected samples
5. Add to labeled set -> Go to step 1
```

### Implementation with modAL

```python
# Install: pip install modAL-python
from modAL.models import ActiveLearner
from modAL.uncertainty import uncertainty_sampling, margin_sampling, entropy_sampling
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Start with just 10 labeled examples
initial_idx = np.random.choice(range(len(X_pool)), size=10, replace=False)
X_initial = X_pool[initial_idx]
y_initial = y_pool[initial_idx]

# Remove initial samples from pool
X_pool_remaining = np.delete(X_pool, initial_idx, axis=0)
y_pool_remaining = np.delete(y_pool, initial_idx, axis=0)

# Create active learner
learner = ActiveLearner(
    estimator=RandomForestClassifier(n_estimators=100),
    query_strategy=uncertainty_sampling,  # or margin_sampling, entropy_sampling
    X_training=X_initial,
    y_training=y_initial
)

# Active learning loop
n_queries = 100
accuracies = [learner.score(X_test, y_test)]

for i in range(n_queries):
    # Query the most uncertain instance
    query_idx, query_instance = learner.query(X_pool_remaining)

    # Simulate labeling (in practice, a human would label this)
    label = y_pool_remaining[query_idx]

    # Teach the learner
    learner.teach(X_pool_remaining[query_idx], label)

    # Remove queried instance from pool
    X_pool_remaining = np.delete(X_pool_remaining, query_idx, axis=0)
    y_pool_remaining = np.delete(y_pool_remaining, query_idx, axis=0)

    accuracies.append(learner.score(X_test, y_test))

print(f"Accuracy with {10 + n_queries} labels: {accuracies[-1]:.3f}")
print(f"vs random {10 + n_queries} labels would give: ~{random_baseline:.3f}")
```

### Query Strategies Explained

| Strategy | How It Works | Best For |
|----------|-------------|----------|
| **Uncertainty Sampling** | Select samples where model is least confident | General use, classification |
| **Margin Sampling** | Select where gap between top-2 predictions is smallest | Multi-class problems |
| **Entropy Sampling** | Select samples with highest prediction entropy | When all classes are important |
| **Query-By-Committee** | Multiple models vote; select where they disagree most | When you can train multiple models |
| **Diversity Sampling** | Select samples that are most different from labeled set | Avoiding redundant labels |

---

## 12. Decision Framework

### How to Get Your Data: Complete Decision Tree

```
START: What data do I have?
|
+-- I have LOTS of labeled data (10K+)
|   Action: Use standard ML/DL pipeline
|   Focus: Data quality, cleaning, augmentation for robustness
|
+-- I have SOME labeled data (100-10K)
|   +-- Pre-trained model exists for my domain?
|   |   +-- Yes: Fine-tune with transfer learning
|   |   +-- No: Augment data + use simpler models
|   |
|   +-- Can I label more data?
|       +-- Yes, affordably: Use active learning to label smartly
|       +-- No: Augment existing data (image/text augmentation)
|
+-- I have VERY LITTLE labeled data (<100)
|   +-- Use few-shot learning with LLMs
|   +-- Use LLMs to generate synthetic training data
|   +-- Transfer learning from related task
|   +-- Active learning to efficiently grow the labeled set
|
+-- I have NO labeled data at all
|   +-- Zero-shot classification (LLMs, CLIP)
|   +-- LLM-bootstrapped synthetic data generation
|   +-- Self-training with pseudo-labels
|   +-- Find public dataset that is close enough
|
+-- I have LOTS of unlabeled data
    +-- Self-supervised pre-training (SimCLR, BERT-style)
    +-- Semi-supervised learning
    +-- Clustering to discover natural groups
    +-- Active learning: label a small, strategic subset
```

---

## Quick Reference

### Data Sourcing Cheat Sheet

```python
# 1. Search for existing datasets first
from datasets import load_dataset
dataset = load_dataset("dataset_name")         # HuggingFace
# kaggle.api.dataset_download_files(...)       # Kaggle
# Google Dataset Search: datasetsearch.research.google.com

# 2. If not enough: Augment what you have
import albumentations as A                     # Images
import nlpaug.augmenter.word as naw            # Text
from imblearn.over_sampling import SMOTE       # Tabular imbalance

# 3. If still not enough: Generate synthetic data
from sdv.single_table import CTGANSynthesizer  # Tabular
# LLM-based generation for text                # Text

# 4. If no data at all: Zero/few-shot
from transformers import pipeline
classifier = pipeline("zero-shot-classification")

# 5. Efficiently grow your dataset
from modAL.models import ActiveLearner         # Active learning
```

### Library Installation Summary

```bash
pip install datasets              # HuggingFace datasets
pip install kaggle                # Kaggle API
pip install sdv                   # Synthetic Data Vault
pip install faker                 # Fake data generation
pip install albumentations        # Image augmentation
pip install nlpaug                # Text augmentation
pip install imbalanced-learn      # SMOTE/ADASYN
pip install audiomentations       # Audio augmentation
pip install modAL-python          # Active learning
pip install beautifulsoup4        # Web scraping
pip install scrapy                # Large-scale scraping
pip install selenium              # Dynamic page scraping
```

---

## See Also

### Prerequisites
- [Data Foundations](data_foundations.md) - NumPy, Pandas, SQL, and EDA fundamentals needed for data manipulation
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Transforming raw data into ML-ready features

### Related Concepts
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - NLP-specific data preparation (tokenization, stopwords, stemming)
- [Image Preprocessing](../../cnn-vision/reference/image_preprocessing.md) - Computer vision data preparation (resize, normalize, transforms)
- [Vector Stores](../../rag-retrieval/reference/vector_stores.md) - Storing and retrieving embeddings from processed data
- [PDF Extraction](pdf_extraction.md) - Extracting text from PDFs as a data source
- [Chunking Strategies](chunking_strategies.md) - Breaking documents into pieces for LLM/RAG pipelines

### Advanced Topics
- [GANs & Generative Models](../../generative-models/reference/gan_fundamentals.md) - Deep generative models for synthetic data
- [Fine-tuning & PEFT](../../fine-tuning-peft/SKILL.md) - Fine-tuning pre-trained models with limited data
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Using prepared data in the training loop
- [Experiment Tracking](../../mlops-experiment/reference/experiment_tracking.md) - Logging data experiments with MLflow/W&B

---

## Sources & Further Reading

- [Kaggle Datasets](https://www.kaggle.com/datasets) - 500K+ community datasets
- [HuggingFace Datasets Hub](https://huggingface.co/datasets) - ML-integrated dataset library
- [HuggingFace load_dataset docs](https://huggingface.co/docs/datasets/loading) - Official loading documentation
- [Papers With Code Datasets](https://paperswithcode.com/datasets) - Research benchmark datasets
- [UCI ML Repository](https://archive.ics.uci.edu/) - Classic ML datasets
- [Google Dataset Search](https://datasetsearch.research.google.com/) - Search engine for datasets
- [AWS Open Data Registry](https://registry.opendata.aws/) - Cloud-hosted open datasets
- [SDV Documentation](https://docs.sdv.dev/sdv) - Synthetic Data Vault library
- [CTGAN on GitHub](https://github.com/sdv-dev/CTGAN) - Conditional GAN for tabular data
- [Albumentations](https://albumentations.ai/) - Fast image augmentation library
- [nlpaug on GitHub](https://github.com/makcedward/nlpaug) - Text augmentation library
- [imbalanced-learn](https://imbalanced-learn.org/) - SMOTE and related techniques
- [Faker on GitHub](https://github.com/joke2k/faker) - Fake data generator
- [modAL](https://modal-python.readthedocs.io/) - Active learning for Python
- [LLM Synthetic Data Reading List](https://github.com/pengr/LLM-Synthetic-Data) - Curated papers on LLM data synthesis
- [Synthetic Data Generation Benchmark 2026](https://research.aimultiple.com/synthetic-data-generation/) - Tool comparison
- [LibriSpeech ASR Corpus](https://www.openslr.org/12) - Speech recognition dataset
- [Mozilla Common Voice](https://commonvoice.mozilla.org/en/datasets) - Crowdsourced speech data
- [Ethical Web Scraping Guide (DataCamp)](https://www.datacamp.com/blog/ethical-web-scraping)
- [Web Scraping Legal Review (ScienceDirect 2025)](https://www.sciencedirect.com/science/article/pii/S1877050925012128)
- [Data Cleaning Best Practices (Udacity 2025)](https://www.udacity.com/blog/2025/01/how-to-clean-data-for-machine-learning-best-practices-and-tools.html)
- [Minimum Dataset Size (Shaip)](https://www.shaip.com/blog/how-much-training-data-is-enough/)
- [Few-shot LLM Synthetic Data (WWW 2025)](https://arxiv.org/html/2502.08661v1)
- [Active Learning Guide (Encord 2025)](https://encord.com/blog/active-learning-machine-learning-guide/)
- [Zero-Shot Learning Guide (DataCamp)](https://www.datacamp.com/blog/zero-shot-learning)
- [Few-Shot Learning Methods (AIMultiple 2026)](https://research.aimultiple.com/few-shot-learning/)

---

## Changelog

- **2026-02**: Initial version -- comprehensive data sourcing guide for ML/DL projects
