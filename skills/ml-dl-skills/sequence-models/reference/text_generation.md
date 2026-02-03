# Language Models: LSTM-based Text Generation

<!-- Source: ml-dl-analysis/ml-dl-expert/references/deep_learning/language_models_lstm.md -->

## Table of Contents

1. [When to Use](#when-to-use)
2. [Architecture Selection](#architecture-selection)
3. [Core Concepts](#core-concepts)
4. [Implementation Steps](#implementation-steps)
5. [Code Templates](#code-templates)
6. [Key Parameters](#key-parameters)
7. [Troubleshooting](#troubleshooting)
8. [Critical Pitfalls](#critical-pitfalls)
9. [Optimization Tricks](#optimization-tricks)
10. [BERT Input Structure Reference](#bert-input-structure-reference)
11. [vs Alternatives](#vs-alternatives)
12. [Real Example from Course](#real-example-from-course)
13. [Quick Checklist](#quick-checklist)

---

<!-- Hebrew: מדריך מקיף לבניית מודלי שפה (Language Models) מבוססי LSTM ליצירת טקסט וחיזוי מילים. -->
Comprehensive guide for building Language Models based on LSTM for text generation and word prediction.

---

## When to Use

Use LSTM Language Models when:
<!-- Hebrew: נדרש לייצר טקסט (Generative AI) או להשלים משפטים. -->
- Need to generate text (Generative AI) or complete sentences.
<!-- Hebrew: הבעיה דורשת הבנת הקשר (Context) התלוי בסדר המילים. -->
- Problem requires understanding context dependent on word order.
<!-- Hebrew: יש צורך בטיפול בקלטים באורך משתנה (Variable length sequences). -->
- Need to handle variable length inputs.
<!-- Hebrew: רוצים למדל הסתברות של המילה הבאה בהינתן ההיסטוריה. -->
- Want to model probability of next word given history.

Don't use when:
<!-- Hebrew: הקשרים פשוטים ולינאריים בלבד (Word2Vec עשוי להספיק). -->
- Contexts are simple and linear only (Word2Vec may suffice).
<!-- Hebrew: נדרשת הבנה דו-כיוונית עמוקה ומקבילית (BERT/Transformers עדיפים). -->
- Deep bidirectional and parallel understanding required (BERT/Transformers are preferable).
<!-- Hebrew: יש צורך בביצועים גבוהים על טקסטים ארוכים מאוד (Transformers יעילים יותר). -->
- High performance needed on very long texts (Transformers are more efficient).

---

## Architecture Selection

### Decision Logic
<!-- Hebrew: Problem: בחירת ארכיטקטורה למשימת שפה -->
Problem: Choosing architecture for language task
```
├─ If [Free text generation / sentence completion] → Standard LSTM (Next Word)
├─ If [Translation / summarization / chatbot] → Seq2Seq (Encoder-Decoder)
├─ If [Bidirectional context / classification / Q&A] → BERT/Transformers
└─ If [Words with multiple meanings (Polysemy)] → Contextual Embeddings (LSTM/ELMo/BERT)
```

### Architecture Comparison

| Architecture | Use Case | Input→Output | Context |
|--------------|----------|--------------|---------|
| **LSTM LM** | Text generation | Sequence → Next word | Unidirectional |
| **Seq2Seq** | Translation, Summarization | Sequence → Sequence | Encoder bidirectional, Decoder unidirectional |
| **BERT** | Classification, Q&A | Sequence → Labels/Spans | Fully bidirectional |

### The Polysemy Problem
<!-- Hebrew: Word2Vec ו-Embeddings סטטיים נכשלים במילים עם משמעות כפולה: -->
Word2Vec and static Embeddings fail with words that have multiple meanings:
- "Bank" (river) vs "Bank" (money)
- "Apple" (fruit) vs "Apple" (company)

<!-- Hebrew: **פתרון:** Contextual Embeddings (LSTM/ELMo/BERT) מייצרים ייצוג שונה למילה לפי מיקומה במשפט. -->
**Solution:** Contextual Embeddings (LSTM/ELMo/BERT) produce different representations for a word based on its position in the sentence.

---

## Core Concepts

### Next Word Prediction
```
Input:  "The cat sat on the"
Target: "mat"

P(word_t | word_1, word_2, ..., word_{t-1})
```

### Shifted Targets (Critical!)
```
Input:  [A, B, C, D]
Target: [B, C, D, E]  ← Shifted by 1!
```

### Perplexity (PPL)
<!-- Hebrew: מדד להערכת מודלי שפה - כמה המודל "מופתע" מהטקסט. -->
Metric for evaluating language models - how "surprised" the model is by the text.
```python
PPL = exp(CrossEntropyLoss)
```
- PPL low (<20) = high confidence
- PPL high (>100) = model is guessing almost randomly

---

## Implementation Steps

1. **Data Prep & Vocabulary:** Build dictionary and convert text to numbers.
   - *Common Mistake:* Not handling rare words or not saving dictionary.

2. **Dataset Creation (Shifted Targets):** Create shifted input-output pairs.
   - *Code Pattern:* `target[:-1] = input[1:]`

3. **Model Architecture:** Embedding → LSTM → Linear

4. **Collate Function:** Handle variable lengths with padding.

5. **Training with AMP:** Mixed Precision for acceleration.

---

## Code Templates

### LSTM Language Model
```python
import torch
import torch.nn as nn

class LSTMLanguageModel(nn.Module):
    """
    LSTM-based Language Model for next word prediction.
    """
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=512,
                 num_layers=2, dropout=0.3):
        super().__init__()

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # Output layer (maps back to vocabulary)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, text_indices, hidden_state=None):
        """
        Args:
            text_indices: (batch, seq_len) - token indices
            hidden_state: Optional tuple (h_n, c_n) from previous step

        Returns:
            logits: (batch, seq_len, vocab_size)
            hidden_state: Updated (h_n, c_n)
        """
        # Embedding
        emb_out = self.embedding(text_indices)  # (batch, seq, emb_dim)

        # LSTM
        lstm_out, hidden_state = self.lstm(emb_out, hidden_state)

        # Project to vocabulary
        logits = self.fc(lstm_out)  # (batch, seq, vocab_size)

        return logits, hidden_state

    def init_hidden(self, batch_size, device):
        """Initialize hidden state with zeros."""
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        return (h0, c0)
```

### Dataset with Shifted Targets
```python
from torch.utils.data import Dataset

class TextDataset(Dataset):
    """
    Dataset for language modeling with shifted targets.
    """
    def __init__(self, text_data, vocab, seq_length=100):
        self.vocab = vocab
        self.seq_length = seq_length

        # Convert text to indices
        self.data = self._encode(text_data)

    def _encode(self, text):
        """Convert text to token indices."""
        tokens = text.split()
        indices = [self.vocab.get(token, self.vocab['<unk>']) for token in tokens]
        return torch.LongTensor(indices)

    def __len__(self):
        return max(0, len(self.data) - self.seq_length - 1)

    def __getitem__(self, idx):
        # Input sequence
        input_seq = self.data[idx:idx + self.seq_length]
        # Target is shifted by 1 (next word prediction)
        target_seq = self.data[idx + 1:idx + self.seq_length + 1]

        return input_seq, target_seq


class VariableLengthDataset(Dataset):
    """
    Dataset for variable-length sequences (e.g., sentences).
    """
    def __init__(self, sentences, vocab):
        self.sentences = sentences
        self.vocab = vocab

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        tokens = sentence.split()
        indices = [self.vocab.get(t, self.vocab['<unk>']) for t in tokens]

        tensor = torch.LongTensor(indices)

        # Input: all except last, Target: all except first
        input_seq = tensor[:-1]
        target_seq = tensor[1:]

        return input_seq, target_seq


class WikiTextDataset(Dataset):
    """
    Dataset for reading text from ZIP files (like WikiText-103).
    Handles both file paths and raw text lists.

    Example file format: wikitext-103-raw-v1-train.txt.zip
    """
    def __init__(self, source, vocabulary, max_seq_len=-1):
        """
        Args:
            source: Either a path to .txt.zip file or list of strings
            vocabulary: Vocabulary object with encode() method
            max_seq_len: Max sequence length (-1 = no limit)
        """
        self.tokens = []
        self.vocab = vocabulary
        self.max_seq_len = max_seq_len

        if isinstance(source, str) and os.path.isfile(source):
            # Read from ZIP file
            import zipfile
            with zipfile.ZipFile(source, 'r') as zipf:
                # Get the .txt file inside the zip
                txt_name = os.path.basename(source).replace('.zip', '')
                with zipf.open(txt_name, 'r') as f:
                    for line in f.readlines():
                        line_tokens = line.decode('utf-8').strip().lower().split()
                        if line_tokens:  # Skip empty lines
                            self.tokens.append(line_tokens)
        else:
            # Assume it's already a list of strings/tokens
            self.tokens = source
            if len(self.tokens) > 0 and isinstance(self.tokens[0], str):
                # Tokenize strings
                self.tokens = [line.lower().split() for line in self.tokens]

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        token_list = self.tokens[idx]

        # Encode using vocabulary (handles <unk>, <sos>, <eos>)
        input_tensor = self.vocab.encode(
            token_list,
            add_special_tokens=True,
            max_len=self.max_seq_len,
            as_tensor=True
        )

        # Create shifted target
        target_tensor = input_tensor.clone()
        target_tensor[:-1] = input_tensor[1:]
        target_tensor[-1] = self.vocab['<pad>']  # Last target is padding

        return input_tensor, target_tensor
```

### Collate Function for Variable Lengths
```python
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch, padding_value=0):
    """
    Custom collate function for variable-length sequences.
    Pads all sequences to the length of the longest in the batch.

    Args:
        batch: List of (input, target) tuples
        padding_value: Value to use for padding (should match ignore_index in loss)

    Returns:
        inputs: Padded input tensor (batch, max_len)
        targets: Padded target tensor (batch, max_len)
    """
    inputs, targets = zip(*batch)

    # Pad sequences
    inputs = pad_sequence(inputs, batch_first=True, padding_value=padding_value)
    targets = pad_sequence(targets, batch_first=True, padding_value=padding_value)

    return inputs, targets

# Usage:
# from functools import partial
# collate = partial(collate_fn, padding_value=vocab['<pad>'])
# loader = DataLoader(dataset, batch_size=64, collate_fn=collate)
```

### Training Loop with Mixed Precision
```python
from torch.cuda.amp import autocast, GradScaler

def train_language_model(model, train_loader, vocab, device,
                         num_epochs=10, lr=0.001):
    """
    Training loop with Mixed Precision (AMP) for efficiency.
    """
    model.to(device)

    # Loss with ignore_index for padding (CRITICAL!)
    padding_idx = vocab.get('<pad>', 0)
    criterion = nn.CrossEntropyLoss(ignore_index=padding_idx)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Mixed Precision scaler
    scaler = GradScaler()

    # For running average visualization
    loss_history = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device)
            targets = targets.to(device)

            # More efficient than zero_grad()
            optimizer.zero_grad(set_to_none=True)

            # Mixed Precision forward pass
            with autocast(device_type='cuda', enabled=scaler.is_enabled()):
                outputs, _ = model(inputs)

                # Flatten for CrossEntropyLoss
                # outputs: (batch, seq, vocab) -> (batch*seq, vocab)
                # targets: (batch, seq) -> (batch*seq,)
                flat_outputs = outputs.view(-1, model.vocab_size)
                flat_targets = targets.view(-1)

                loss = criterion(flat_outputs, flat_targets)

            # Scaled backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            loss_history.append(loss.item())

        avg_loss = total_loss / len(train_loader)
        ppl = torch.exp(torch.tensor(avg_loss)).item()

        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, PPL={ppl:.2f}")

    return model, loss_history


def plot_loss_with_smoothing(loss_history, window_size=50):
    """
    Plot loss with running average for clearer trend visualization.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # Running average
    smoothed = np.convolve(loss_history,
                           np.ones(window_size)/window_size,
                           mode='valid')

    plt.figure(figsize=(12, 4))
    plt.plot(loss_history, alpha=0.3, label='Raw Loss')
    plt.plot(range(window_size-1, len(loss_history)), smoothed,
             label=f'Running Avg (window={window_size})')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Loss')
    plt.show()
```

### Text Generation (Inference)
```python
def generate_text(model, vocab, idx2word, prompt, max_length=50,
                  temperature=1.0, device='cuda'):
    """
    Generate text from a prompt using the trained model.

    Args:
        model: Trained LSTMLanguageModel
        vocab: Word to index mapping
        idx2word: Index to word mapping
        prompt: Starting text
        max_length: Maximum tokens to generate
        temperature: Sampling temperature (1.0=neutral, <1=conservative, >1=creative)
        device: cuda or cpu

    Returns:
        Generated text string
    """
    model.eval()
    model.to(device)

    # Encode prompt
    tokens = prompt.split()
    indices = [vocab.get(t, vocab['<unk>']) for t in tokens]
    input_tensor = torch.LongTensor([indices]).to(device)

    generated = tokens.copy()
    hidden_state = None

    with torch.no_grad():
        for _ in range(max_length):
            # Forward pass
            logits, hidden_state = model(input_tensor, hidden_state)

            # Get last token's logits
            last_logits = logits[0, -1, :]  # (vocab_size,)

            # Temperature scaling
            scaled_logits = last_logits / temperature

            # Convert to probabilities
            probs = torch.softmax(scaled_logits, dim=0)

            # Sample from distribution (more natural than argmax)
            next_idx = torch.multinomial(probs, num_samples=1).item()

            # Check for end token
            next_word = idx2word.get(next_idx, '<unk>')
            if next_word == '<eos>':
                break

            generated.append(next_word)

            # Prepare next input (only last token + hidden state)
            input_tensor = torch.LongTensor([[next_idx]]).to(device)

    return ' '.join(generated)


def generate_text_safe(model, vocab, idx2word, prompt, max_length=50,
                       temperature=1.0, device='cuda'):
    """
    Safe generation - feeds entire history each step (slower but more stable).
    Use this for debugging or when hidden state management is problematic.
    """
    model.eval()

    tokens = prompt.split()
    indices = [vocab.get(t, vocab['<unk>']) for t in tokens]

    generated = tokens.copy()

    with torch.no_grad():
        for _ in range(max_length):
            # Feed ENTIRE history each time (safe but O(N^2))
            input_tensor = torch.LongTensor([indices]).to(device)
            logits, _ = model(input_tensor)

            last_logits = logits[0, -1, :] / temperature
            probs = torch.softmax(last_logits, dim=0)
            next_idx = torch.multinomial(probs, num_samples=1).item()

            next_word = idx2word.get(next_idx, '<unk>')
            if next_word == '<eos>':
                break

            generated.append(next_word)
            indices.append(next_idx)

    return ' '.join(generated)
```

### Top-k Inspection (Debugging)
```python
def inspect_top_k_predictions(model, vocab, idx2word, text, top_k=5, device='cuda'):
    """
    Debug function: Show top-k predictions for the next word.
    Useful for understanding what the model "thinks".
    """
    model.eval()

    tokens = text.split()
    indices = [vocab.get(t, vocab['<unk>']) for t in tokens]
    input_tensor = torch.LongTensor([indices]).to(device)

    with torch.no_grad():
        logits, _ = model(input_tensor)
        last_logits = logits[0, -1, :]
        probs = torch.softmax(last_logits, dim=0)

        top_probs, top_indices = torch.topk(probs, top_k)

        print(f"Input: '{text}'")
        print(f"Top {top_k} predictions:")
        for i in range(top_k):
            word = idx2word.get(top_indices[i].item(), '<unk>')
            prob = top_probs[i].item()
            print(f"  {i+1}. '{word}' ({prob:.4f} = {prob*100:.1f}%)")
```

### Perplexity Calculation
```python
def calculate_perplexity(model, text, vocab, device='cuda'):
    """
    Calculate perplexity on raw text.

    Note: This function does its own shifting!
    Do NOT use on pre-shifted data from Dataset.
    """
    model.eval()

    tokens = text.split()
    indices = [vocab.get(t, vocab['<unk>']) for t in tokens]
    tensor = torch.LongTensor(indices).to(device)

    # Manual shift for raw text
    input_seq = tensor[:-1].unsqueeze(0)   # All except last
    target_seq = tensor[1:].unsqueeze(0)   # All except first

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        logits, _ = model(input_seq)
        loss = criterion(
            logits.view(-1, model.vocab_size),
            target_seq.view(-1)
        )

    ppl = torch.exp(loss).item()
    return ppl
```

### Comprehensive Save/Load
```python
def save_checkpoint(model, vocab, optimizer, epoch, loss, path):
    """
    Save complete checkpoint for resuming training or inference.

    CRITICAL: Save vocab and config, not just weights!
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'vocab': vocab,
        'epoch': epoch,
        'loss': loss,
        # Save config for model reconstruction
        'config': {
            'vocab_size': model.vocab_size,
            'embedding_dim': model.embedding.embedding_dim,
            'hidden_dim': model.hidden_dim,
            'num_layers': model.num_layers
        }
    }
    torch.save(checkpoint, path)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(path, device='cuda'):
    """
    Load checkpoint and reconstruct model.
    """
    checkpoint = torch.load(path, map_location=device)

    # Reconstruct model from config
    config = checkpoint['config']
    model = LSTMLanguageModel(
        vocab_size=config['vocab_size'],
        embedding_dim=config['embedding_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers']
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    vocab = checkpoint['vocab']

    print(f"Loaded model from epoch {checkpoint['epoch']}")
    return model, vocab, checkpoint
```

---

## Key Parameters

| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `embedding_dim` | 256 | Increase if vocabulary is rich and model doesn't capture semantic nuances |
| `hidden_dim` | 512 | Increase for LSTM to remember longer/more complex context |
| `num_layers` | 2 | More layers = higher abstraction, but harder to train |
| `dropout` | 0.3 | Increase if Overfitting (succeeds on Train, fails on Val) |
| `max_vocab_size` | 70,000 | Decrease if memory is limited; rare words → `<unk>` |
| `temperature` | 1.0 | <1 = conservative/deterministic, >1 = creative/diverse |
| `ignore_index` | 0 / `<pad>` | Must match padding value! |

---

## Troubleshooting

### Problem: High Perplexity (PPL) - model is very "surprised"
<!-- Hebrew: המודל "מופתע" מאוד -->
→ **Cause:** Model is guessing randomly or problem with Loss calculation.
→ **Fix:** Verify `ignore_index` for padding and that PPL is calculated as `exp(loss)`.

### Problem: Training is very slow
<!-- Hebrew: אימון איטי מאוד -->
→ **Cause:** Not using GPU or computing in Full Precision.
→ **Fix:** Verify `device='cuda'` and use `GradScaler` + `autocast`.

### Problem: Loss doesn't decrease at start
<!-- Hebrew: Loss לא יורד בהתחלה -->
→ **Cause:** Model is learning to predict padding (which is majority in Batch).
→ **Fix:** Verify `ignore_index` in CrossEntropyLoss.

### Problem: Inference gets stuck in loop / repeats itself
<!-- Hebrew: Inference נתקע בלולאה / חוזר על עצמו -->
→ **Cause:** Using argmax instead of sampling, or temperature=0.
→ **Fix:** Use `torch.multinomial(probs)` with temperature>0.

### Problem: Crash on Load - dimensions don't match
<!-- Hebrew: Crash on Load - מימדים לא תואמים -->
→ **Cause:** Attempting to load weights to model with different hidden_dim.
→ **Fix:** Load `config` first, build model according to it, then load `state_dict`.

---

## Critical Pitfalls

⚠️ **[Mistake 1]: Feeding full sequence in Inference without State management**
```python
# ❌ Slow (O(N^2)) - feeds entire history each time
for _ in range(max_length):
    input_tensor = torch.LongTensor([all_indices]).to(device)
    logits, _ = model(input_tensor)

# ✅ Fast (O(N)) - uses hidden state
for _ in range(max_length):
    input_tensor = torch.LongTensor([[last_idx]]).to(device)
    logits, hidden_state = model(input_tensor, hidden_state)
```

⚠️ **[Mistake 2]: Data Leakage in Target construction**
```python
# ❌ Wrong - same as input!
input_seq = data[idx:idx+seq_len]
target_seq = data[idx:idx+seq_len]  # Model learns to copy!

# ✅ Correct - shifted by 1
input_seq = data[idx:idx+seq_len]
target_seq = data[idx+1:idx+seq_len+1]
```

⚠️ **[Mistake 3]: Double Shifting**
```python
# ❌ Wrong - Dataset already shifted, don't shift again!
input_seq, target_seq = dataset[idx]  # Already shifted
input_for_loss = input_seq[:-1]  # Double shift!

# ✅ Correct - use as-is from Dataset
input_seq, target_seq = dataset[idx]
loss = criterion(model(input_seq), target_seq)
```

⚠️ **[Mistake 4]: Forgetting ignore_index**
```python
# ❌ Wrong - model learns to predict padding
criterion = nn.CrossEntropyLoss()

# ✅ Correct - ignore padding tokens
criterion = nn.CrossEntropyLoss(ignore_index=vocab['<pad>'])
```

⚠️ **[Mistake 5]: Measuring quality only by Loss**
- Loss decreases but model generates text that repeats in loops.
- **Fix:** Manually check `generate_text()` and Top-k predictions.

⚠️ **[Mistake 6]: Forgetting to save Vocab and Config**
```python
# ❌ Wrong - can't reconstruct model
torch.save(model.state_dict(), 'model.pth')

# ✅ Correct - save everything needed
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab': vocab,
    'config': {...}
}, 'checkpoint.pth')
```

---

## Optimization Tricks

- **Mixed Precision Training:** `autocast` + `GradScaler` reduces memory and accelerates computations.

- **set_to_none=True:** `optimizer.zero_grad(set_to_none=True)` is more efficient than regular `zero_grad()`.

- **Temperature Scaling:** In prediction, divide Logits by temperature before Softmax.
  - temperature < 1 → conservative and deterministic text
  - temperature > 1 → creative and diverse text

- **Multinomial Sampling:** `torch.multinomial(probs)` instead of `argmax` produces more natural text.

- **Running Average for Loss:** Window of ~50 steps to understand true training trend.

---

## BERT Input Structure (Reference)

Unlike regular LSTM, BERT requires 3 Embedding layers:

```
Token Embedding:    [CLS] The cat sat [SEP] On the mat [SEP]
Segment Embedding:    A    A   A   A    A    B   B   B    B
Position Embedding:   0    1   2   3    4    5   6   7    8
```

**Special Tokens:**
- `[CLS]` - At beginning of sequence (Classification token)
- `[SEP]` - Separator between sentences/end of sequence

*Note: This is just an introduction. Full BERT implementation is in `transformers/` directory.*

---

## vs Alternatives

| This (LSTM LM) | Alternative | Prefer This When | Prefer Alt When |
|----------------|-------------|------------------|-----------------|
| Context-Sensitive | Word2Vec (Static) | Word has different meaning in different contexts | Limited resources, order doesn't matter |
| Sequential | Bag of Words | Word order is critical to meaning | Simple topic analysis |
| LSTM | Transformer | Limited resources, short sequences | High performance, long sequences |

---

## Real Example from Course

**WikiText-103 Next Word Prediction**
→ **Approach:** Training LSTM (2 layers, 512 hidden) on Wikipedia. Vocabulary of 70k words.
→ **Result:** Loss decreases, model completes syntactically sensible sentences.
→ **Sample Output:** "the yeti are fictional robots..."
→ **Top-k Example:**
  - Input: "In machine learning, deep learning focuses on..."
  - Predictions: "and" (31%), "," (30%), "of" (8%)
  - Insight: Model learned syntactic structure but still undecided - sign that more training is needed.

---

## Quick Checklist

### Setup
□ Is `device` defined (cuda/cpu)?
□ Is Vocabulary built and saved?
□ Is there handling for `<unk>`, `<pad>`, `<eos>`?

### Dataset
□ In Dataset, is Target the Input shifted by 1?
□ Is there `collate_fn` with `pad_sequence`?
□ Does padding_value match ignore_index?

### Model
□ Does Embedding layer match vocabulary size?
□ Is `batch_first=True` in LSTM?

### Training
□ Does Loss ignore padding (`ignore_index`)?
□ Using AMP (`autocast` + `GradScaler`)?
□ Is `set_to_none=True` in zero_grad?

### Inference
□ Is `model.eval()` activated before generation?
□ Is there Temperature scaling?
□ Using `multinomial` instead of `argmax`?

### Save/Load
□ Did you save config + vocab + state_dict?
□ Did you check Top-k predictions?

---

## See Also

**Prerequisites**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Tokenization and text cleaning for language models
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Static embeddings vs contextual LSTM embeddings
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core training concepts for language models

**Related Concepts**
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - CrossEntropyLoss for next-token prediction
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Training loops with checkpointing
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - Mixed precision training for large language models

**Advanced Topics**
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Modern text generation techniques with transformers
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - How LSTM language models evolved into modern LLMs
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Attention-based alternative to LSTM for generation
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Using pretrained models for text generation

**Within This Skill**
- [RNN Fundamentals](rnn_fundamentals.md) - Basic recurrent architecture for sequence modeling
- [LSTM and GRU](lstm_gru.md) - Gated architectures for longer context
- [Sequence Classification](sequence_classification.md) - Classification vs generation tasks
