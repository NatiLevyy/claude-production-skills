# Transformer Architecture Reference

> Complete guide to understanding the Transformer architecture.

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Self-Attention Mechanism](#self-attention-mechanism)
3. [Multi-Head Attention](#multi-head-attention)
4. [Position Encodings](#position-encodings)
5. [Encoder-Decoder Structure](#encoder-decoder-structure)
6. [Implementation Details](#implementation-details)

---

## Architecture Overview

### The Transformer Revolution

```
Before Transformers (2017):
- RNNs/LSTMs processed sequences sequentially
- Limited parallelization
- Struggled with long-range dependencies

Transformers Changed Everything:
- Parallel processing of all positions
- Attention mechanism for direct connections
- Foundation for BERT, GPT, and modern NLP
```

### Core Components

```
Transformer Architecture:

┌─────────────────────────────────────────┐
│           OUTPUT PROBABILITIES          │
└─────────────────────────────────────────┘
                    ↑
┌─────────────────────────────────────────┐
│              Linear + Softmax           │
└─────────────────────────────────────────┘
                    ↑
┌─────────────────────────────────────────┐
│         DECODER (Nx layers)             │
│  ┌────────────────────────────────┐     │
│  │ Masked Self-Attention          │     │
│  │ Cross-Attention (to encoder)   │     │
│  │ Feed-Forward Network           │     │
│  └────────────────────────────────┘     │
└─────────────────────────────────────────┘
                    ↑
┌─────────────────────────────────────────┐
│         ENCODER (Nx layers)             │
│  ┌────────────────────────────────┐     │
│  │ Self-Attention                 │     │
│  │ Feed-Forward Network           │     │
│  └────────────────────────────────┘     │
└─────────────────────────────────────────┘
                    ↑
┌─────────────────────────────────────────┐
│   Input Embedding + Positional Encoding │
└─────────────────────────────────────────┘
```

---

## Self-Attention Mechanism

### Attention Intuition

```
Self-Attention: Each token attends to all other tokens

Example: "The cat sat on the mat because it was tired"
- When processing "it", attention helps determine "it" refers to "cat"
- Direct connections regardless of distance

Query (Q): "What am I looking for?"
Key (K): "What do I contain?"
Value (V): "What information do I provide?"
```

### Scaled Dot-Product Attention

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Attention(Q, K, V) = softmax(QK^T / √d_k) V

    Args:
        query: (batch, seq_len, d_k)
        key: (batch, seq_len, d_k)
        value: (batch, seq_len, d_v)
        mask: (batch, seq_len, seq_len) or None
    """
    d_k = query.size(-1)

    # Compute attention scores
    # (batch, seq_len, d_k) @ (batch, d_k, seq_len) -> (batch, seq_len, seq_len)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # Apply mask (for padding or causal attention)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Softmax over last dimension (attention weights)
    attention_weights = F.softmax(scores, dim=-1)

    # Weighted sum of values
    # (batch, seq_len, seq_len) @ (batch, seq_len, d_v) -> (batch, seq_len, d_v)
    output = torch.matmul(attention_weights, value)

    return output, attention_weights
```

### Why Scale by √d_k?

```
Without scaling:
- Dot products grow with dimension d_k
- Large values push softmax into saturation regions
- Gradients become very small (vanishing gradient)

With scaling (/ √d_k):
- Keeps variance of dot products at 1
- Softmax works in sensitive region
- Better gradient flow
```

---

## Multi-Head Attention

### Concept

```
Multi-Head Attention:
- Multiple attention "heads" in parallel
- Each head learns different relationship types
- Concatenate and project results

Benefits:
- Head 1 might learn syntactic relationships
- Head 2 might learn semantic relationships
- Head 3 might learn positional relationships
- Richer representation than single attention
```

### Implementation

```python
class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # 1. Linear projections
        Q = self.W_q(query)  # (batch, seq_len, d_model)
        K = self.W_k(key)
        V = self.W_v(value)

        # 2. Reshape to (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. Apply attention
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # 4. Concatenate heads
        # (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)

        # 5. Final linear projection
        output = self.W_o(attn_output)
        output = self.dropout(output)

        return output, attn_weights
```

### Attention Types in Transformer

```
1. Self-Attention (Encoder):
   - Q, K, V all come from same sequence
   - Each position attends to all positions

2. Masked Self-Attention (Decoder):
   - Prevent attending to future positions
   - Causal mask: can only see past and present

3. Cross-Attention (Decoder):
   - Q from decoder, K and V from encoder
   - Connects decoder to encoder representations
```

---

## Position Encodings

### Why Position Matters

```
Problem: Attention is permutation-invariant
- "Dog bites man" vs "Man bites dog" would be identical
- Need to inject position information

Solution: Add positional encodings to embeddings
```

### Sinusoidal Position Encoding (Original)

```python
class SinusoidalPositionEncoding(nn.Module):
    """
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Benefits:
    - No learned parameters
    - Can extrapolate to longer sequences
    - Encodes relative positions
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                           (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, :x.size(1)]
```

### Learned Position Encoding

```python
class LearnedPositionEncoding(nn.Module):
    """
    Learned position embeddings (used in BERT, GPT)

    Benefits:
    - More flexible
    - Can learn task-specific patterns

    Drawbacks:
    - Fixed maximum length
    - More parameters
    """
    def __init__(self, d_model, max_len=512):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        positions = torch.arange(x.size(1), device=x.device)
        return x + self.pe(positions)
```

### Rotary Position Embedding (RoPE)

```python
# Modern approach used in LLaMA, GPT-NeoX
# Encodes position in the attention computation itself
# Better for long sequences and relative positions

def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embedding to queries and keys"""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

---

## Encoder-Decoder Structure

### Encoder Block

```python
class EncoderBlock(nn.Module):
    """
    Single encoder block:
    1. Multi-head self-attention
    2. Add & Norm
    3. Feed-forward network
    4. Add & Norm
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output, _ = self.self_attention(x, x, x, mask)
        x = self.norm1(x + attn_output)  # Add & Norm

        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + ff_output)  # Add & Norm

        return x
```

### Decoder Block

```python
class DecoderBlock(nn.Module):
    """
    Single decoder block:
    1. Masked multi-head self-attention
    2. Add & Norm
    3. Cross-attention to encoder
    4. Add & Norm
    5. Feed-forward network
    6. Add & Norm
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        # Masked self-attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross-attention
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # Feed-forward
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # Masked self-attention
        attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + attn_output)

        # Cross-attention to encoder
        attn_output, _ = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + attn_output)

        # Feed-forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + ff_output)

        return x
```

### Causal Mask

```python
def create_causal_mask(size):
    """
    Create causal mask to prevent attending to future tokens

    Example for size=4:
    [[1, 0, 0, 0],
     [1, 1, 0, 0],
     [1, 1, 1, 0],
     [1, 1, 1, 1]]
    """
    mask = torch.tril(torch.ones(size, size))
    return mask
```

---

## Implementation Details

### Complete Transformer

```python
class Transformer(nn.Module):
    """
    Complete Transformer for sequence-to-sequence tasks
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512,
                 num_heads=8, num_layers=6, d_ff=2048, dropout=0.1,
                 max_len=5000):
        super().__init__()

        # Embeddings
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = SinusoidalPositionEncoding(d_model, max_len)

        # Encoder
        self.encoder_layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Decoder
        self.decoder_layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Output
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def encode(self, src, src_mask=None):
        # Embed and add position
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # Pass through encoder layers
        for layer in self.encoder_layers:
            x = layer(x, src_mask)

        return x

    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        # Embed and add position
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # Pass through decoder layers
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)

        return x

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        output = self.fc_out(decoder_output)
        return output
```

### Transformer Variants

```
Architecture        | Structure           | Use Case
--------------------|---------------------|------------------
BERT                | Encoder only        | Understanding
GPT                 | Decoder only        | Generation
T5/BART             | Encoder-Decoder     | Seq2Seq tasks
ViT                 | Encoder only        | Vision
Whisper             | Encoder-Decoder     | Speech
```

---

## Evolution of NLP

```
┌──────────────────────────────────────────────────────────────────┐
│     EVOLUTION OF WORD AND SENTENCE VECTORS IN NLP               │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   TF-IDF → Word2Vec → ELMo → Transformers → Sentence-Transformers│
│                                                                  │
│   ⚠️ Static    ⚠️ Static   ✓ Context   ✓ Full       ✓ Sentence  │
│   embeddings  embeddings  aware       attention    level        │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### Historical Transition

| Era | Method | Limitation | Innovation |
|-----|--------|------------|------------|
| **Pre-2013** | TF-IDF, Bag-of-Words | No semantic meaning | Statistical frequency |
| **2013** | Word2Vec | Static (one embedding per word) | Learned representations |
| **2018** | ELMo | Expensive BiLSTM | Contextualized embeddings |
| **2017+** | Transformers | - | Parallelization + Self-Attention |
| **2019+** | BERT/GPT | Task-specific fine-tuning | Transfer learning for NLP |

**Critical Insight:**
- Word2Vec: "bank" = same vector whether river or money
- Transformers: "bank" = different vector based on context!

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core deep learning training concepts
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - Loss functions used in transformer training
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Traditional embeddings that transformers improve upon

**Related Concepts**
- [Optimization](../../deep-learning-core/reference/optimization.md) - Optimizers and learning rate scheduling for transformers
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization for large models
- [LSTM and GRU](../../sequence-models/reference/lstm_gru.md) - Sequential architectures that transformers replaced

**Advanced Topics**
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Modern embedding approaches built on transformers
- [Transfer Learning](../../cnn-vision/reference/transfer_learning.md) - Fine-tuning pretrained transformer models

**Within This Skill**
- [BERT Fundamentals](bert_fundamentals.md) - Encoder-only transformer architecture
- [LLM Ecosystem](llm_ecosystem.md) - Decoder-only models (GPT family)
- [HuggingFace Guide](huggingface_guide.md) - Using pretrained transformers
