# Sequence Classification Reference

> Complete guide to classifying sequences with RNNs and LSTMs.

## Table of Contents
1. [Sequence Classification Overview](#sequence-classification-overview)
2. [Text Classification with LSTM](#text-classification-with-lstm)
3. [Bidirectional Models](#bidirectional-models)
4. [Attention Mechanisms](#attention-mechanisms)
5. [Practical Implementation](#practical-implementation)
6. [Common Patterns](#common-patterns)

---

## Sequence Classification Overview

### What is Sequence Classification?

```
Sequence Classification: Assign a label to an entire sequence

Examples:
- Sentiment Analysis: "I love this!" → Positive
- Spam Detection: Email text → Spam/Not Spam
- Topic Classification: Article → Category
- Intent Detection: "Book a flight" → booking_intent

Key Difference from Seq2Seq:
- Input: Variable-length sequence
- Output: Single class label (not another sequence)
```

### Architecture Patterns

```
1. Last Hidden State
   [x1, x2, x3, x4] → LSTM → h4 → Dense → Class
   Use final hidden state for classification

2. Average Pooling
   [x1, x2, x3, x4] → LSTM → [h1, h2, h3, h4] → mean → Dense → Class
   Average all hidden states

3. Max Pooling
   [x1, x2, x3, x4] → LSTM → [h1, h2, h3, h4] → max → Dense → Class
   Take max across time dimension

4. Attention
   [x1, x2, x3, x4] → LSTM → [h1, h2, h3, h4] → attention → context → Class
   Learn which positions to focus on
```

---

## Text Classification with LSTM

### Basic LSTM Classifier

```python
import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    """
    Basic LSTM for text classification
    Uses last hidden state for classification
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes,
                 num_layers=1, dropout=0.3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths=None):
        # x: (batch, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        embedded = self.dropout(embedded)

        if lengths is not None:
            # Pack for variable length sequences
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, (hidden, cell) = self.lstm(packed)
        else:
            _, (hidden, cell) = self.lstm(embedded)

        # hidden: (num_layers, batch, hidden_dim)
        # Take last layer's hidden state
        last_hidden = hidden[-1]  # (batch, hidden_dim)

        out = self.dropout(last_hidden)
        out = self.fc(out)  # (batch, num_classes)

        return out
```

### With Pretrained Embeddings

```python
class LSTMWithPretrainedEmbed(nn.Module):
    def __init__(self, pretrained_embeddings, hidden_dim, num_classes,
                 freeze_embeddings=True):
        super().__init__()

        vocab_size, embed_dim = pretrained_embeddings.shape

        self.embedding = nn.Embedding.from_pretrained(
            torch.FloatTensor(pretrained_embeddings),
            freeze=freeze_embeddings,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        # *2 for bidirectional
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)

        # Concatenate forward and backward hidden states
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)

        return self.fc(hidden)
```

---

## Bidirectional Models

### Bidirectional LSTM

```python
class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM captures context from both directions

    Forward:  [x1] → [x2] → [x3] → [x4]
    Backward: [x1] ← [x2] ← [x3] ← [x4]

    Final: Concatenate both directions
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes,
                 num_layers=2, dropout=0.5):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)

        # Bidirectional doubles the hidden dimension
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))

        # output: (batch, seq_len, hidden*2)
        # hidden: (num_layers*2, batch, hidden)
        output, (hidden, _) = self.lstm(embedded)

        # Method 1: Concatenate last forward and first backward
        # hidden[-2] = last layer forward, hidden[-1] = last layer backward
        combined = torch.cat([hidden[-2], hidden[-1]], dim=1)

        # Method 2: Average pooling over all timesteps
        # combined = output.mean(dim=1)

        # Method 3: Max pooling
        # combined, _ = output.max(dim=1)

        out = self.dropout(combined)
        return self.fc(out)
```

### Multi-Layer Bidirectional

```python
class DeepBiLSTM(nn.Module):
    """
    Stacked BiLSTM layers with residual connections
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes,
                 num_layers=3, dropout=0.3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            input_dim = embed_dim if i == 0 else hidden_dim * 2
            self.layers.append(
                nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
            )

        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers)])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim * 2) for _ in range(num_layers)])

        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        x = self.embedding(x)

        for i, (lstm, dropout, norm) in enumerate(zip(self.layers, self.dropouts, self.layer_norms)):
            residual = x if i > 0 and x.size(-1) == lstm.hidden_size * 2 else None

            x, _ = lstm(x)
            x = dropout(x)
            x = norm(x)

            if residual is not None:
                x = x + residual

        # Global max pooling
        x, _ = x.max(dim=1)

        return self.fc(x)
```

---

## Attention Mechanisms

### Self-Attention for Classification

```python
class AttentionClassifier(nn.Module):
    """
    LSTM with attention mechanism for classification

    Attention learns which parts of the sequence are important
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)

        # Attention layer
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, mask=None):
        # x: (batch, seq_len)
        embedded = self.embedding(x)

        # LSTM output: (batch, seq_len, hidden*2)
        lstm_out, _ = self.lstm(embedded)

        # Attention scores: (batch, seq_len, 1)
        attention_scores = self.attention(lstm_out)

        # Apply mask for padding
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask.unsqueeze(-1) == 0, float('-inf'))

        # Softmax over sequence: (batch, seq_len, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)

        # Weighted sum: (batch, hidden*2)
        context = (lstm_out * attention_weights).sum(dim=1)

        return self.fc(context)

    def get_attention_weights(self, x):
        """Return attention weights for visualization"""
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        attention_scores = self.attention(lstm_out)
        return torch.softmax(attention_scores, dim=1).squeeze(-1)
```

### Multi-Head Attention

```python
class MultiHeadAttentionClassifier(nn.Module):
    """
    Multiple attention heads capture different aspects
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, num_heads=4):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)

        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=num_heads,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)

        # Self-attention (query = key = value = lstm_out)
        attn_out, _ = self.multihead_attn(lstm_out, lstm_out, lstm_out)

        # Pool over sequence
        pooled = attn_out.mean(dim=1)

        return self.fc(pooled)
```

---

## Practical Implementation

### Complete Training Pipeline

```python
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=200):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # Tokenize and convert to indices
        tokens = text.lower().split()[:self.max_len]
        indices = [self.vocab.get(t, self.vocab['<UNK>']) for t in tokens]

        return torch.tensor(indices), torch.tensor(label)

def collate_fn(batch):
    """Pad sequences to same length in batch"""
    texts, labels = zip(*batch)
    lengths = torch.tensor([len(t) for t in texts])
    padded = pad_sequence(texts, batch_first=True, padding_value=0)
    labels = torch.stack(labels)
    return padded, labels, lengths

# Create data loader
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn
)

# Training loop
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for texts, labels, lengths in loader:
        texts = texts.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total

# Full training
model = BiLSTMClassifier(
    vocab_size=len(vocab),
    embed_dim=300,
    hidden_dim=256,
    num_classes=2
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(10):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    print(f"Epoch {epoch}: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
```

### With Torchtext

```python
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

# Tokenizer
tokenizer = get_tokenizer('basic_english')

# Build vocabulary
def yield_tokens(data):
    for text in data:
        yield tokenizer(text)

vocab = build_vocab_from_iterator(
    yield_tokens(train_texts),
    specials=['<PAD>', '<UNK>']
)
vocab.set_default_index(vocab['<UNK>'])

# Text pipeline
def text_pipeline(text):
    return vocab(tokenizer(text))
```

---

## Common Patterns

### Sentiment Analysis

```python
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_dim * 2, 1)  # Binary output

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        _, (hidden, _) = self.lstm(embedded)
        combined = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(self.dropout(combined)).squeeze(-1)

# Binary cross-entropy for sentiment
criterion = nn.BCEWithLogitsLoss()
```

### Multi-label Classification

```python
class MultiLabelLSTM(nn.Module):
    """For tasks where text can have multiple labels"""
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_labels):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        combined = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(combined)  # No softmax - use BCE

# Multi-label loss
criterion = nn.BCEWithLogitsLoss()

# Prediction
def predict_multilabel(outputs, threshold=0.5):
    probs = torch.sigmoid(outputs)
    return (probs > threshold).int()
```

### Model Selection Guide

```
Task                    | Architecture
------------------------|------------------------------------------
Short texts (<50 words) | Single layer BiLSTM
Long texts (>200 words) | Stacked BiLSTM with attention
Many classes (>100)     | Hierarchical attention
Imbalanced classes      | Focal loss + class weights
Production/Speed        | GRU instead of LSTM
State-of-the-art       | Use Transformers (BERT)
```

---

## See Also

**Prerequisites**
- [Classification Basics](../../ml-fundamentals/reference/classification_basics.md) - Fundamental classification concepts
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Metrics for classification tasks
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Deep learning training concepts

**Related Concepts**
- [Classification NN](../../deep-learning-core/reference/classification_nn.md) - Neural network classification patterns
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - CrossEntropy vs BCE for classification
- [Text Vectorization](../../nlp-classical/reference/text_vectorization.md) - Converting text to model inputs
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training loop for classification

**Advanced Topics**
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Transformer-based sequence classification (state-of-the-art)
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Using pretrained models for text classification
- [Transfer Learning](../../cnn-vision/reference/transfer_learning.md) - Fine-tuning pretrained models

**Within This Skill**
- [RNN Fundamentals](rnn_fundamentals.md) - Basic recurrent architecture
- [LSTM and GRU](lstm_gru.md) - Gated architectures for better gradient flow
- [Text Generation](text_generation.md) - Generation vs classification tasks
