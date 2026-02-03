# Recurrent Neural Networks (RNN) Fundamentals

<!-- Source: ml-dl-analysis/ml-dl-expert/references/deep_learning/rnn_basics.md -->

## Table of Contents

1. [Introduction](#introduction)
2. [When to Use](#when-to-use)
3. [Decision Logic](#decision-logic)
4. [Core Concepts](#core-concepts)
5. [Implementation Steps](#implementation-steps)
6. [Code Templates](#code-templates)
7. [Key Parameters](#key-parameters)
8. [Troubleshooting](#troubleshooting)
9. [Critical Pitfalls](#critical-pitfalls)
10. [Optimization Tricks](#optimization-tricks)
11. [vs Alternatives](#vs-alternatives)
12. [RNN Architecture Variants](#rnn-architecture-variants)
13. [Quick Checklist](#quick-checklist)

---

## Introduction

<!-- Hebrew: מבוא לרשתות נוירונים רקורסיביות לעיבוד רצפים וסדרות עיתיות. -->
Introduction to Recurrent Neural Networks for processing sequences and time series.

---

## When to Use

Use when:
<!-- Hebrew: יש צורך בניתוח סדרות עיתיות (Time Series) או רצפים. -->
- There is a need for time series analysis or sequence processing.
<!-- Hebrew: נדרש ללמוד "הקשר" (Context) לאורך זמן, כך שהתוצאה הנוכחית מושפעת מחישובים קודמים. -->
- Learning "context" over time is required, where current output is influenced by previous computations.
<!-- Hebrew: הקלט והפלט אינם בגודל קבוע מראש (Sequence input). -->
- Input and output are not of fixed size (Sequence input).

Don't use when:
<!-- Hebrew: הבעיה היא סיווג של מצבים בודדים ללא תלות בזמן (כמו תמונות סטטיות) - עדיף להשתמש ב-Feed Forward או CNN. -->
- The problem is classification of independent states without time dependency (like static images) - prefer Feed Forward or CNN.
<!-- Hebrew: אין חשיבות לסדר הקלט. -->
- The order of input is not important.

---

## Decision Logic

### Architecture Selection
<!-- Hebrew: Problem: בחירת ארכיטקטורה לסוג הדאטה -->
Problem: Choosing architecture for data type
```
├─ If [Data is independent/fixed size] → [Use Feed Forward / MLP / CNN]
└─ If [Data is sequential/Time Series] → [Use RNN]
```

### Loss Calculation Strategy
<!-- Hebrew: בניגוד לרשתות רגילות, באימון RNN ה-Loss מחושב באופן מצטבר: -->
Unlike regular networks, in RNN training the Loss is calculated cumulatively:
<!-- Hebrew: - **העיקרון:** השגיאה אינה מחושבת רק בסוף הרצף. ה-Loss הוא **סכום מצטבר** של השגיאות בכל צעדי הזמן (t). -->
- **The principle:** Error is not calculated only at the end of the sequence. The Loss is a **cumulative sum** of errors at all time steps (t).
<!-- Hebrew: - **המשמעות ב-Backpropagation:** הגרדיאנטים נסכמים על פני כל צעדי הזמן (∑∂Loss_t). שגיאה בצעד מוקדם משפיעה מצטברת על העדכון. -->
- **Meaning in Backpropagation:** Gradients are summed over all time steps (∑∂Loss_t). An error at an early step affects the update cumulatively.

---

## Core Concepts

### The RNN Update Formula
```
h_t = φ(W·x_t + U·h_{t-1} + b)
```

Where:
<!-- Hebrew explanations preserved as comments -->
- `h_t` = Hidden state at time t (המצב החבוי הנוכחי)
- `x_t` = Input at time t (הקלט הנוכחי)
- `h_{t-1}` = Hidden state from previous step (המצב הקודם)
- `W` = Input-to-hidden weights (משקולות קלט)
- `U` = Hidden-to-hidden weights (משקולות רקורסיביות)
- `φ` = Activation function (usually tanh or ReLU)

### Unfolding Over Time
```
     x_0        x_1        x_2        x_3
      ↓          ↓          ↓          ↓
    [RNN] → h_0 [RNN] → h_1 [RNN] → h_2 [RNN] → h_3
      ↓          ↓          ↓          ↓
     y_0        y_1        y_2        y_3
```

<!-- Hebrew: המרת הרשת הרקורסיבית לרשת Feed Forward פרוסה על ציר הזמן מאפשרת שימוש ב-Backpropagation Through Time (BPTT). -->
Converting the recurrent network to a Feed Forward network unfolded over time enables use of Backpropagation Through Time (BPTT).

---

## Implementation Steps

<!-- Hebrew explanations preserved -->
1. **Define Input and Internal State**: Unlike regular networks, two types of inputs must be provided: the current sample ($x_t$) and the accumulated state from the previous step ($h_{t-1}$).
   <!-- Hebrew: בניגוד לרשת רגילה, יש להזין שני סוגי קלטים: הדוגמה הנוכחית ($x_t$) והמצב הצבור מהצעד הקודם ($h_{t-1}$). -->

2. **Unfolding**: Converting the recurrent network to a Feed Forward network unfolded over time for training.
   <!-- Hebrew: המרת הרשת הרקורסיבית לרשת Feed Forward פרוסה על ציר הזמן לצורך אימון. -->

3. **Loss Calculation**: Accumulating the error (Loss) from all time steps ($t$) together, not just from the last step.
   <!-- Hebrew: צבירת השגיאה (Loss) מכל צעדי הזמן ($t$) יחד, לא רק מהצעד האחרון. -->

---

## Code Templates

### Basic RNN in PyTorch
```python
import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    """
    Basic RNN for sequence processing.
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(SimpleRNN, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # RNN layer
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # Input shape: (batch, seq_len, features)
            nonlinearity='tanh'  # or 'relu'
        )

        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, h_0=None):
        """
        Args:
            x: Input tensor of shape (batch, seq_len, input_size)
            h_0: Initial hidden state (optional)

        Returns:
            output: Predictions for each time step or final step
            h_n: Final hidden state
        """
        batch_size = x.size(0)

        # Initialize hidden state if not provided
        if h_0 is None:
            h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)

        # RNN forward pass
        # out shape: (batch, seq_len, hidden_size)
        # h_n shape: (num_layers, batch, hidden_size)
        out, h_n = self.rnn(x, h_0)

        # Option 1: Use only final hidden state (many-to-one)
        final_out = self.fc(out[:, -1, :])  # Shape: (batch, output_size)

        # Option 2: Use all time steps (many-to-many)
        # all_out = self.fc(out)  # Shape: (batch, seq_len, output_size)

        return final_out, h_n


# Example usage
input_size = 10   # Features per time step
hidden_size = 64  # Hidden state size
output_size = 5   # Number of classes
seq_len = 20      # Sequence length
batch_size = 32

model = SimpleRNN(input_size, hidden_size, output_size)
x = torch.randn(batch_size, seq_len, input_size)
output, hidden = model(x)
print(f"Output shape: {output.shape}")  # (32, 5)
print(f"Hidden shape: {hidden.shape}")  # (1, 32, 64)
```

### Training Loop for RNN
```python
def train_rnn(model, train_loader, criterion, optimizer, device, num_epochs=10):
    """
    Training loop for RNN with sequence data.
    """
    model.to(device)
    model.train()

    for epoch in range(num_epochs):
        total_loss = 0.0

        for sequences, labels in train_loader:
            sequences = sequences.to(device)  # (batch, seq_len, features)
            labels = labels.to(device)

            # Forward pass
            optimizer.zero_grad()
            outputs, _ = model(sequences)

            # Compute loss
            loss = criterion(outputs, labels)

            # Backward pass
            loss.backward()

            # Gradient clipping (important for RNNs!)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
```

### Sequence Data Preparation
```python
def create_sequences(data, seq_length):
    """
    Convert time series to sequences for RNN training.

    Args:
        data: 1D array of values
        seq_length: Number of time steps per sequence

    Returns:
        X: Input sequences (n_samples, seq_length, 1)
        y: Target values (n_samples,)
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])

    X = torch.FloatTensor(X).unsqueeze(-1)  # Add feature dimension
    y = torch.FloatTensor(y)

    return X, y

# Example: Time series prediction
import numpy as np

# Sample time series
time_series = np.sin(np.linspace(0, 20*np.pi, 1000))
seq_length = 50

X, y = create_sequences(time_series, seq_length)
print(f"X shape: {X.shape}")  # (950, 50, 1)
print(f"y shape: {y.shape}")  # (950,)
```

---

## Key Parameters

| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `W` | Weight Matrix | Weights applied to current input $x_t$ (משקולות המופעלות על הקלט הנוכחי) |
| `U` | Weight Matrix | Weights applied to previous state $h_{t-1}$. **Critical parameter for network stability** (משקולות המופעלות על המצב הקודם. פרמטר קריטי ליציבות הרשת) |
| `hidden_size` | 32, 64, 128, 256 | Larger = ability to learn more complex dependencies, but more parameters (גדול יותר = יכולת ללמוד תלויות מורכבות יותר) |
| `num_layers` | 1, 2, 3 | More layers = deeper network, but harder to train (יותר שכבות = רשת עמוקה יותר) |
| `seq_length` | Problem-dependent | Length of sequence the network sees. Too long = gradient problems (אורך הרצף שהרשת רואה. ארוך מדי = בעיות גרדיאנט) |
| `batch_first` | True/False | True = input shape (batch, seq, features). False = (seq, batch, features) |

---

## Troubleshooting

### Problem: Training of early layers fails (network doesn't learn long-term dependencies)
<!-- Hebrew: אימון השכבות הראשונות נכשל (רשת לא לומדת תלויות ארוכות טווח) -->
→ **Cause:** **Vanishing Gradients** - Due to repeated multiplication by matrix $U$, the gradient decays exponentially and vanishes.
<!-- Hebrew: עקב הכפלה חוזרת במטריצה $U$, הגרדיאנט דועך אקספוננציאלית ונעלם. -->

**Mathematical reason:** The network is especially sensitive to matrix U (recurrent weights). Since U is applied repeatedly to state h, the gradient depends on **powers of U**.
- If eigenvalues of U are less than 1 → exponential decay (early layers don't learn)
<!-- Hebrew: אם הערכים העצמיים (Eigenvalues) של U קטנים מ-1 → דעיכה אקספוננציאלית (השכבות הראשונות לא לומדות) -->

→ **Fix:**
- Use LSTM or GRU instead of basic RNN
- Gradient Clipping
- Shorten sequence length
<!-- Hebrew: השתמש ב-LSTM או GRU במקום RNN בסיסי, Gradient Clipping, הקצר את אורך הרצף -->

### Problem: Training instability (weights diverge, NaN values)
<!-- Hebrew: חוסר יציבות באימון (משקולות מתבדרות, NaN values) -->
→ **Cause:** **Exploding Gradients** - Due to repeated multiplication by $U$, the gradient grows exponentially.
- If eigenvalues of U are greater than 1 → exponential explosion (instability)
<!-- Hebrew: אם הערכים העצמיים של U גדולים מ-1 → פיצוץ אקספוננציאלי (חוסר יציבות) -->

→ **Fix:**
```python
# Gradient Clipping - mandatory in RNN!
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Problem: Model doesn't learn long-term dependencies
<!-- Hebrew: המודל לא לומד תלויות ארוכות -->
→ **Cause:** Basic RNN structure is not designed to remember information long-term
<!-- Hebrew: המבנה הבסיסי של RNN לא תוכנן לזכור מידע לטווח ארוך -->
→ **Fix:** Switch to LSTM or GRU (see lstm_gru.md)

---

## Critical Pitfalls

⚠️ **[Sensitivity to Matrix U]**
<!-- Hebrew: רגישות למטריצה U -->
The network is very sensitive to weight values in $U$ since it is applied repeatedly at each time step. This is the direct cause of gradient problems.
<!-- Hebrew: הרשת רגישה מאוד לערכי המשקולות ב-$U$ כיוון שהיא מופעלת שוב ושוב בכל צעד זמן. זה הגורם הישיר לבעיות הגרדיאנטים. -->

⚠️ **[Dual Use Problem - Hidden State]**
<!-- Hebrew: שימוש כפול ב-Hidden State -->
The hidden state ($h_t$) serves two conflicting purposes simultaneously:
1. **Accumulating and storing historical information (Memory)**
2. **Providing features for the next classification layer**
<!-- Hebrew: 1. לצבור ולשמור מידע היסטורי (Memory) 2. לספק תכונות (Features) לשכבת הסיווג הבאה -->

This is a structural bottleneck that prevents the network from being optimal at both tasks. Architectures like LSTM solve this by separating Cell State from Hidden State.
<!-- Hebrew: זהו צוואר בקבוק מבני שמונע מהרשת להיות אופטימלית בשתי המשימות יחד. ארכיטקטורות כמו LSTM פותרות זאת על ידי הפרדה בין Cell State ל-Hidden State. -->

⚠️ **[Memory Limitations of Feed Forward]**
<!-- Hebrew: מגבלות זיכרון של Feed Forward -->
Regular Feed Forward networks cannot remember context beyond current input, leading to failure in sequence tasks.
<!-- Hebrew: רשתות Feed Forward רגילות לא מסוגלות לזכור הקשר מעבר לקלט הנוכחי, מה שמוביל לכישלון במשימות רצף. -->

⚠️ **[Forgetting Gradient Clipping]**
<!-- Hebrew: שכחת Gradient Clipping -->
```python
# ❌ Wrong - no gradient clipping
loss.backward()
optimizer.step()

# ✅ Correct - always clip gradients in RNN
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

⚠️ **[Forgetting to Initialize Hidden State]**
<!-- Hebrew: שכחת אתחול Hidden State -->
```python
# ❌ Wrong - using stale hidden state from previous batch
output, hidden = model(new_batch, old_hidden)

# ✅ Correct - reset hidden state for each batch (unless stateful RNN)
output, hidden = model(new_batch, None)  # h_0 initialized to zeros
```

---

## Optimization Tricks

- **Gradient Clipping:** Mandatory in all RNN training. Prevents gradient explosion.
<!-- Hebrew: חובה בכל אימון RNN. מונע פיצוץ גרדיאנטים. -->
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

- **Unfolding over time:** Converting the recursive loop to a linear sequence of layers enables use of regular Backpropagation algorithm (BPTT), where gradients are summed over time steps.
<!-- Hebrew: המרת הלולאה הרקורסיבית לרצף ליניארי של שכבות מאפשרת שימוש באלגוריתם Backpropagation רגיל (BPTT), כאשר הגרדיאנטים נסכמים על פני צעדי הזמן. -->

- **Truncated BPTT:** Instead of backprop over entire sequence, truncate to shorter windows for memory savings and gradient issue prevention.
<!-- Hebrew: במקום לעשות backprop על כל הרצף, חתוך לחלונות קצרים יותר לחיסכון בזיכרון ומניעת בעיות גרדיאנט. -->

- **Layer Normalization:** Sometimes preferable to BatchNorm in RNN because it's not dependent on batch size.
<!-- Hebrew: לפעמים עדיף על BatchNorm ב-RNN כי הוא לא תלוי ב-batch size. -->

---

## vs Alternatives

| This (RNN) | Alternative (Feed Forward/CNN) | Prefer This When | Prefer Alt When |
|------------|--------------------------------|------------------|-----------------|
| Dynamic memory (State) | Stateless | Data is time series or text (הנתונים הם סדרה עיתית או טקסט) | Data is independent objects (הנתונים הם אובייקטים בודדים) |
| Variable length input/output | Fixed length input/output | Sequence length unknown in advance (אורך הרצף לא ידוע מראש) | Fixed data structure (מבנה הנתונים קשיח) |

| RNN Basic | LSTM/GRU | Prefer RNN When | Prefer LSTM/GRU When |
|-----------|----------|-----------------|----------------------|
| Simple, fast | More complex | Short sequences, debugging (רצפים קצרים, debug) | Long-term dependencies (תלויות ארוכות טווח) |
| Fewer parameters | More parameters | Little data (מעט דאטה) | Lots of data (הרבה דאטה) |

---

## RNN Architecture Variants

### Many-to-One (Sequence Classification)
```
x_1 → x_2 → x_3 → x_4 → [h_4] → y
```
<!-- Hebrew: שימוש: סיווג sentiment של משפט, חיזוי מחיר מניה -->
Use cases: Sentiment classification of sentences, stock price prediction

### Many-to-Many (Sequence-to-Sequence)
```
x_1 → x_2 → x_3 → x_4
 ↓     ↓     ↓     ↓
y_1   y_2   y_3   y_4
```
<!-- Hebrew: שימוש: תיוג חלקי דיבור (POS), תרגום מכונה -->
Use cases: Part-of-speech tagging, machine translation

### One-to-Many (Sequence Generation)
```
x → h_1 → h_2 → h_3 → h_4
     ↓     ↓     ↓     ↓
    y_1   y_2   y_3   y_4
```
<!-- Hebrew: שימוש: יצירת טקסט, Image Captioning -->
Use cases: Text generation, Image Captioning

---

## Quick Checklist

<!-- Hebrew preserved in comments -->
□ Verify the problem is indeed a sequence problem (Time Series/Sequence)
<!-- Hebrew: וידוא שהבעיה היא אכן בעיית רצף (Time Series/Sequence) -->
□ Define update formula: $h_t = \phi(W x_t + U h_{t-1})$
<!-- Hebrew: הגדרת נוסחת העדכון -->
□ Define Loss function as sum of errors over all time steps
<!-- Hebrew: הגדרת פונקציית Loss כסכום השגיאות על פני כל צעדי הזמן -->
□ **Add Gradient Clipping** (critical!)
<!-- Hebrew: הוספת Gradient Clipping (קריטי!) -->
□ Proper initialization of Hidden State
<!-- Hebrew: אתחול נכון של Hidden State -->
□ Awareness of Vanishing/Exploding Gradients risk when training on long sequences
<!-- Hebrew: מודעות לסיכון של Vanishing/Exploding Gradients באימון על רצפים ארוכים -->
□ Consider switching to LSTM/GRU if there are problems with long-term dependencies
<!-- Hebrew: שקילת מעבר ל-LSTM/GRU אם יש בעיות עם תלויות ארוכות טווח -->
□ Use `batch_first=True` for input format (batch, seq, features)
<!-- Hebrew: שימוש ב-batch_first=True לקלט בפורמט (batch, seq, features) -->

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core deep learning training concepts (loss, backpropagation, optimization)
- [Tensors Operations](../../pytorch-mastery/reference/tensors_operations.md) - PyTorch tensor manipulation for sequence data

**Related Concepts**
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - Loss functions for sequence prediction tasks
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training loop patterns with gradient clipping
- [Debugging Tips](../../pytorch-mastery/reference/debugging_tips.md) - Debugging vanishing/exploding gradients

**Advanced Topics**
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - How transformers replaced RNNs with attention mechanisms
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Modern bidirectional architecture that evolved from RNNs
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Input representations for RNN models

**Within This Skill**
- [LSTM and GRU](lstm_gru.md) - Gated architectures that solve RNN's vanishing gradient problem
- [Sequence Classification](sequence_classification.md) - Using RNNs for classification tasks
- [Text Generation](text_generation.md) - Generating sequences with recurrent models
