# Multi-Modal Networks & Image Captioning

מדריך מקיף לרשתות מרובות קלטים (Multi-Modal) ויצירת כיתוב לתמונות (Image Captioning).

---

# Part 1: Multi-Modal Networks (רשתות מרובות קלטים)

## When to Use
Use when:
- הנתונים מורכבים ממספר סוגים שונים (למשל: תמונה + טבלה).
- יש צורך לשלב מטא-דאטה (כגון גיל, גזע, מחיר) יחד עם נתונים ויזואליים לשיפור הדיוק.
- המשתנים הקטגוריאליים (Categorical) הם בעלי משמעות סמנטית שדורשת Embedding.

Don't use when:
- הנתונים הם מסוג אחד בלבד (למשל רק תמונות או רק טבלה) – עדיף CNN רגיל או XGBoost.
- אין מספיק דאטה ללמוד Embeddings למשתנים הקטגוריאליים (High Cardinality עם מעט דוגמאות).

## Decision Logic
```
Problem: כיצד לעבד סוגי מידע שונים ברשת אחת?
├─ If [תמונה] → [העבר דרך CNN (כגון ResNet) ושטח את הפלט לווקטור פיצ'רים]
├─ If [משתנה קטגוריאלי (למשל גזע כלב)] → [העבר דרך שכבת Embedding ייעודית לכל משתנה]
└─ If [משתנה נומרי (למשל גיל)] → [נרמל (Normalize) והכנס ישירות לרשת כ-Float]
```

## Architecture Overview
```
Image ──────► [ResNet50 (frozen)] ──► Flatten ──────────────────┐
                                                                 │
Categorical ──► [Embedding 1] ──┐                                │
Categorical ──► [Embedding 2] ──┼──► Concat ─────────────────────┼──► Concat ──► [Head] ──► Output
Categorical ──► [Embedding N] ──┘                                │
                                                                 │
Numerical ──► [Normalize] ──────────────────────────────────────┘
```

## Implementation Steps

1. **הכנת משתנים קטגוריאליים:** המרה למספרים רציפים (0 עד N-1) באמצעות `pd.factorize`.
2. **נרמול משתנים נומריים:** חישוב ממוצע וסטיית תקן והחסרה/חילוק (Standard Scaling).
3. **הגדרת שכבות Embedding:** לולאה המייצרת `nn.Embedding` לכל פיצ'ר קטגוריאלי בנפרד.
4. **שמירת Mappings:** שמירת המיפויים לשימוש ב-Production/Inference.

### Critical: Save Mappings for Production!

```python
# Inside Dataset __init__:
self.categorical_mappings = {}
self.categorical_reversed_mappings = {}

categorical_columns = ['Type', 'Breed1', 'Breed2', 'Gender', 'Color1',
                       'Color2', 'Color3', 'MaturitySize', 'FurLength',
                       'Vaccinated', 'Sterilized', 'Health', 'State']

for col in categorical_columns:
    reindexed_vals, uniques = pd.factorize(self.df[col])
    self.df[col] = reindexed_vals

    # Forward mapping: original_value → index
    self.categorical_mappings[col] = {val: idx for idx, val in enumerate(uniques)}

    # Reverse mapping: index → original_value (for inference!)
    self.categorical_reversed_mappings[col] = {idx: val for idx, val in enumerate(uniques)}

# Also save normalization stats!
self.normalization_mappings = {}
numerical_columns = ['Age', 'Fee']
for col in numerical_columns:
    self.normalization_mappings[col] = (self.df[col].mean(), self.df[col].std())
    self.df[col] = (self.df[col] - self.normalization_mappings[col][0]) / self.normalization_mappings[col][1]
```

## Code Templates

### Custom Multi-Modal Dataset
```python
import torch
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
import os

class MultiModalDataset(Dataset):
    """Dataset for multi-modal data (images + tabular)."""
    def __init__(self, df, image_dir, categorical_columns, numerical_columns,
                 label_column, transform=None):
        self.df = df[df['PhotoAmt'] > 0].copy()
        self.image_dir = image_dir
        self.categorical_columns = categorical_columns
        self.numerical_columns = numerical_columns
        self.label_column = label_column
        self.transform = transform

        # Process Categorical Features
        self.categorical_mappings = {}
        self.categorical_cardinalities = {}

        for col in categorical_columns:
            reindexed_vals, uniques = pd.factorize(self.df[col])
            self.df[col] = reindexed_vals
            self.categorical_mappings[col] = {val: idx for idx, val in enumerate(uniques)}
            self.categorical_cardinalities[col] = len(uniques)

        # Normalize Numerical Features
        self.numerical_means = {}
        self.numerical_stds = {}

        for col in numerical_columns:
            mean = self.df[col].mean()
            std = self.df[col].std()
            self.numerical_means[col] = mean
            self.numerical_stds[col] = std if std > 0 else 1.0
            self.df[col] = (self.df[col] - mean) / self.numerical_stds[col]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = os.path.join(self.image_dir, row['image_filename'])
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        categorical = torch.LongTensor([row[col] for col in self.categorical_columns])
        numerical = torch.FloatTensor([row[col] for col in self.numerical_columns])
        label = torch.LongTensor([row[self.label_column]])

        return {
            'image': image,
            'categorical': categorical,
            'numerical': numerical,
            'label': label
        }
```

### Multi-Modal Model Architecture
```python
import torch
import torch.nn as nn
import torchvision

class MultiModalPetNet(nn.Module):
    """Multi-Modal network combining images with tabular data."""
    def __init__(self, num_classes, categorical_cardinalities,
                 numerical_dim, freeze_image_model=True):
        super().__init__()

        # 1. Image Branch (Pretrained CNN)
        self.image_model = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.DEFAULT
        )

        if freeze_image_model:
            for param in self.image_model.parameters():
                param.requires_grad = False

        self.image_model.fc = nn.Identity()
        image_feature_dim = 2048  # ResNet50 output

        # 2. Categorical Branch (Embeddings)
        self.categorical_embedding_layers = nn.ModuleList()
        total_embedding_dim = 0

        for feature_name, cardinality in categorical_cardinalities.items():
            # GOLDEN RULE for embedding dimension
            embedding_dim = min(50, (cardinality + 1) // 2)
            self.categorical_embedding_layers.append(
                nn.Embedding(cardinality, embedding_dim)
            )
            total_embedding_dim += embedding_dim

        # 3. Combined Head
        combined_dim = image_feature_dim + total_embedding_dim + numerical_dim

        self.classifier_head = nn.Sequential(
            nn.BatchNorm1d(combined_dim),
            nn.Dropout(0.25),
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, image, categorical_features, numerical_features):
        image_out = self.image_model(image)
        image_out = torch.flatten(image_out, start_dim=1)

        categorical_out = torch.cat([
            self.categorical_embedding_layers[i](categorical_features[:, i])
            for i in range(len(self.categorical_embedding_layers))
        ], dim=1)

        combined_features = torch.cat([
            image_out, categorical_out, numerical_features
        ], dim=1)

        return self.classifier_head(combined_features)
```

### Training Loop for Multi-Modal
```python
from sklearn.metrics import cohen_kappa_score

def train_multimodal(model, train_loader, val_loader, device, num_epochs=10, lr=0.001):
    """Training loop for multi-modal model. Uses Cohen Kappa for ordinal classification."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            images = batch['image'].to(device)
            categorical = batch['categorical'].to(device)
            numerical = batch['numerical'].to(device)
            labels = batch['label'].squeeze().to(device)

            optimizer.zero_grad()
            outputs = model(images, categorical, numerical)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(labels)

        train_loss /= len(train_loader.dataset)
        val_kappa = evaluate_multimodal(model, val_loader, device)
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Val Kappa: {val_kappa:.4f}")


def evaluate_multimodal(model, data_loader, device):
    """Evaluate using Cohen Kappa Score (better for ordinal classification)."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            images = batch['image'].to(device)
            categorical = batch['categorical'].to(device)
            numerical = batch['numerical'].to(device)
            labels = batch['label'].squeeze()

            outputs = model(images, categorical, numerical)
            preds = outputs.argmax(dim=1).cpu()

            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

    kappa = cohen_kappa_score(all_labels, all_preds, weights='quadratic')
    return kappa
```

### When to Freeze vs Unfreeze Image Model

```python
# Pattern 1: Start with frozen (faster, less GPU memory)
model = MultiModalPetNet(..., freeze_image_model=True)

# Pattern 2: Unfreeze after initial training (recommended)
for param in model.image_model.parameters():
    param.requires_grad = True
# Continue training with lower LR (1e-5 instead of 1e-3)
```

## Key Parameters

| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `embedding_dim` | `min(50, (card+1)//2)` | כלל אצבע לגודל Embedding לפי כמות הערכים הייחודיים |
| `freeze_image_model` | `True`/`False` | התחל עם `True`. שנה ל-`False` רק עם דאטה-סט גדול מאוד |
| `dropout` | `0.25` - `0.5` | הוסף בשכבות ה-FC למניעת Overfitting |
| `batch_size` | 128 (Train), 32 (Test) | הקטן אם זיכרון GPU לא מספיק |

---

# Part 2: Image Captioning (יצירת כיתוב לתמונה)

## When to Use
Use when:
- הקלט הוא תמונה והפלט הוא רצף טקסטואלי (Sequence).
- נדרש תיאור סמנטי של תוכן התמונה (לא רק סיווג לקלאס בודד).

## Decision Logic
```
Problem: יצירת משפט מתמונה
├─ If [Encoder] → [ResNet/CNN כדי לחלץ וקטור פיצ'רים מהתמונה]
└─ If [Decoder] → [LSTM/RNN שמקבל את וקטור התמונה + המילה הקודמת ומנבא את המילה הבאה]
```

## Architecture Overview
```
Image ──► [ResNet (frozen)] ──► Image Features ──┐
                                                  │
                                                  ▼
<START> ──► [Embedding] ──► [LSTM] ──► [Linear] ──► word_1
                              ▲
                              │
word_1 ──► [Embedding] ──► [LSTM] ──► [Linear] ──► word_2
                              ▲
                              │
word_2 ──► [Embedding] ──► [LSTM] ──► [Linear] ──► ... ──► <END>
```

## Critical: Split by UNIQUE IMAGE, Not by Row!

```python
from sklearn.model_selection import train_test_split

unique_images = captions_df['image'].unique()
train_imgs, temp_imgs = train_test_split(unique_images, test_size=0.2, random_state=42)
val_imgs, test_imgs = train_test_split(temp_imgs, test_size=0.5, random_state=42)

train_df = captions_df[captions_df['image'].isin(train_imgs)]
val_df = captions_df[captions_df['image'].isin(val_imgs)]
test_df = captions_df[captions_df['image'].isin(test_imgs)]
```

### Vocabulary Class
```python
import pickle

class Vocabulary:
    """Vocabulary for text processing with special tokens."""
    def __init__(self, freq_threshold=5):
        self.freq_threshold = freq_threshold
        self.itos = {0: '<PAD>', 1: '<START>', 2: '<END>', 3: '<UNK>'}
        self.stoi = {'<PAD>': 0, '<START>': 1, '<END>': 2, '<UNK>': 3}

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, sentences):
        from collections import Counter
        word_counts = Counter()
        for sentence in sentences:
            tokens = sentence.lower().split()
            word_counts.update(tokens)

        idx = len(self.itos)
        for word, count in word_counts.items():
            if count >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

    def numericalize(self, text):
        tokens = text.lower().split()
        return [self.stoi.get(token, self.stoi['<UNK>']) for token in tokens]

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({'itos': self.itos, 'stoi': self.stoi}, f)

    @classmethod
    def load(cls, path):
        vocab = cls()
        with open(path, 'rb') as f:
            data = pickle.load(f)
        vocab.itos = data['itos']
        vocab.stoi = data['stoi']
        return vocab
```

### Image Captioning Model
```python
class ImageCaptioningModel(nn.Module):
    """CNN Encoder + LSTM Decoder for image captioning."""
    def __init__(self, vocab_size, embedding_dim=512, hidden_dim=512,
                 num_lstm_layers=2, dropout=0.5, train_cnn=False):
        super().__init__()

        # Encoder (CNN)
        resnet = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.DEFAULT
        )
        self.encoder = nn.Sequential(*list(resnet.children())[:-2])
        if not train_cnn:
            for param in self.encoder.parameters():
                param.requires_grad = False
        self.encoder_fc = nn.Linear(2048, embedding_dim)

        # Decoder (LSTM)
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0
        )
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, images, captions):
        features = self.encoder(images)
        features = features.mean(dim=[2, 3])
        features = self.encoder_fc(features)

        embeddings = self.embedding(captions)
        embeddings = torch.cat([features.unsqueeze(1), embeddings], dim=1)

        lstm_out, _ = self.lstm(embeddings)
        outputs = self.fc_out(self.dropout(lstm_out[:, 1:, :]))
        return outputs

    def generate_caption(self, image, vocab, max_length=50, device='cuda'):
        self.eval()
        with torch.no_grad():
            features = self.encoder(image.unsqueeze(0).to(device))
            features = features.mean(dim=[2, 3])
            features = self.encoder_fc(features)

            hidden = None
            input_word = torch.LongTensor([vocab.stoi['<START>']]).to(device)
            caption = []

            for _ in range(max_length):
                if len(caption) == 0:
                    lstm_input = features.unsqueeze(1)
                else:
                    lstm_input = self.embedding(input_word).unsqueeze(1)

                lstm_out, hidden = self.lstm(lstm_input, hidden)
                output = self.fc_out(lstm_out.squeeze(1))
                predicted_idx = output.argmax(dim=1).item()

                if predicted_idx == vocab.stoi['<END>']:
                    break

                caption.append(vocab.itos[predicted_idx])
                input_word = torch.LongTensor([predicted_idx]).to(device)

            return ' '.join(caption)
```

### Custom Collate Function for Variable-Length Captions

```python
class Collate:
    """Pad sequences to same length in batch."""
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        images = torch.stack([item[0] for item in batch])
        captions = [item[1] for item in batch]
        captions_padded = torch.nn.utils.rnn.pad_sequence(
            captions, batch_first=True, padding_value=self.pad_idx
        )
        return images, captions_padded
```

### Training with Gradient Clipping

```python
def train_captioning(model, train_loader, val_loader, vocab, device,
                     num_epochs=20, lr=5e-5, clip_grad=0.5):
    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi['<PAD>'])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for images, captions in train_loader:
            images = images.to(device)
            captions = captions.to(device)

            outputs = model(images, captions[:, :-1])
            outputs = outputs.reshape(-1, outputs.shape[-1])
            targets = captions[:, 1:].reshape(-1)

            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()

            # ⚠️ Gradient clipping prevents exploding gradients in RNNs!
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}")
```

## Key Parameters

| Parameter | Captioning | Multi-Modal | Notes |
|-----------|------------|-------------|-------|
| Batch Size | 128 | 128 (Train), 32 (Test) | |
| Learning Rate | **5e-5** (very low!) | 0.001 | Captioning requires delicate LR |
| Epochs | 20 | 10 | Captioning converges slowly |
| Embedding Dim | 512 | `min(50, (card+1)//2)` | Golden rule for categorical |
| Image Size | 224x224 | 224x224 | ResNet standard |
| Clip Gradients | **0.5** | Not needed | Critical for LSTM! |
| freq_threshold | 5 | N/A | Min word frequency in vocab |

## Critical Pitfalls

⚠️ **Data Leakage in Split:**
```python
# ❌ Wrong - same image in train and test
train_df, test_df = train_test_split(captions_df)

# ✅ Correct - split by unique images first
unique_images = captions_df['image'].unique()
train_images, test_images = train_test_split(unique_images)
train_df = captions_df[captions_df['image'].isin(train_images)]
```

⚠️ **Missing ignore_index in CrossEntropyLoss:**
```python
# ❌ Wrong - loss learns to predict padding
criterion = nn.CrossEntropyLoss()

# ✅ Correct - ignore padding tokens
criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi['<PAD>'])
```

⚠️ **Not Saving Mappings for Production:**
```python
# ✅ Correct - save everything needed for inference
torch.save(model.state_dict(), 'model.pth')
vocab.save('vocabulary.pkl')
pickle.dump(categorical_mappings, open('mappings.pkl', 'wb'))
```

## Real Examples from Course

### PetFinder Adoption Prediction (Multi-Modal)
→ **Approach:** שילוב תמונות חיות מחמד עם מטא-דאטה (גזע, צבע, גיל, תשלום).
→ **Result:** Validation Kappa תנודתי (0.14-0.25).
→ **Lesson:** שילוב מידע נותן תמונה מלאה יותר, אך דורש כיוונון עדין.

### Flickr8k Image Captioning
→ **Approach:** ResNet קפוא + LSTM עם 8,000 תמונות, 5 כיתובים לכל אחת.
→ **Result:**
  - Epoch 1: "a a a a a a a" (כשל מוחלט)
  - Epoch 20: "a dog is running through the water" (הצלחה!)
→ **Lesson:** נדרש מספר רב של Epochs. אל תעצור אימון בגלל פלט "דפוק" בהתחלה.

## Quick Checklist

### Multi-Modal
□ Dataset's `__getitem__` מחזיר מילון מסודר (image, categorical, numerical, label)
□ סינון שורות ללא תמונות תקינות
□ יצירת ושמירת `categorical_mappings` לכל פיצ'ר
□ נרמול משתנים נומריים
□ Embedding dimension לפי כלל הזהב
□ הקפאת CNN (`freeze_image_model=True`)
□ BatchNorm אחרי concat

### Image Captioning
□ טעינת דאטה ובדיקת תקינות תמונות
□ יצירת Vocabulary עם special tokens ושמירה כ-pickle
□ חלוקה לפי תמונות ייחודיות (לא כיתובים!)
□ Collate function לטיפול באורכים משתנים
□ CrossEntropyLoss עם `ignore_index` ל-PAD
□ Gradient clipping (0.5) ב-LSTM
□ Learning rate נמוך מאוד (5e-5)

---

## Cross-References

- **CNN architectures** (ResNet50 feature extraction) → See [cnn_architectures.md](cnn_architectures.md)
- **Transfer learning** (freeze/unfreeze patterns) → See [transfer_learning.md](transfer_learning.md)
- **Image preprocessing** (normalization, transforms) → See [image_preprocessing.md](image_preprocessing.md)
- **LSTM/GRU** (decoder architecture) → See [sequence-models/reference/lstm_gru.md](../../sequence-models/reference/lstm_gru.md)
- **RNN fundamentals** → See [sequence-models/reference/rnn_fundamentals.md](../../sequence-models/reference/rnn_fundamentals.md)
- **Word embeddings** → See [nlp-classical/reference/word_embeddings.md](../../nlp-classical/reference/word_embeddings.md)
- **Feature engineering** (categorical encoding, normalization) → See [ml-fundamentals/reference/feature_engineering.md](../../ml-fundamentals/reference/feature_engineering.md)
- **Training fundamentals** (training loop, checkpoints) → See [deep-learning-core/reference/training_fundamentals.md](../../deep-learning-core/reference/training_fundamentals.md)
