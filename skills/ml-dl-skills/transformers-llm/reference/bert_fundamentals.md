# Transformers & BERT: Contextual Embeddings

מדריך מקיף לארכיטקטורת Transformers ואימון מודלי BERT.
<!-- Comprehensive guide to Transformers architecture and BERT model training -->

---

## Table of Contents

1. [When to Use](#when-to-use)
2. [Core Concepts](#core-concepts)
   - [Static vs Contextual Embeddings](#static-vs-contextual-embeddings)
   - [The Polysemy Problem](#the-polysemy-problem)
   - [Attention Mechanism](#attention-mechanism)
   - [Multi-Head Attention](#multi-head-attention)
3. [Architecture Selection](#architecture-selection)
4. [BERT Input Structure](#bert-input-structure)
5. [Pre-training Tasks](#pre-training-tasks)
   - [Masked Language Modelling (MLM)](#1-masked-language-modelling-mlm)
   - [Next Sentence Prediction (NSP)](#2-next-sentence-prediction-nsp)
6. [Implementation Steps](#implementation-steps)
7. [Key Parameters](#key-parameters)
8. [Troubleshooting](#troubleshooting)
9. [Critical Pitfalls](#critical-pitfalls)
10. [Optimization Tricks](#optimization-tricks)
11. [vs Alternatives](#vs-alternatives)
12. [Real Examples from Course](#real-examples-from-course)
13. [Quick Checklist](#quick-checklist)

---

## When to Use

Use Transformers when:
- **Polysemy:** נדרש פיענוח משמעות מילים המשתנה לפי הקשר (למשל "bank" - גדה מול בנק).
  <!-- Required to decode word meanings that change based on context (e.g., "bank" - riverbank vs financial institution) -->
- **Long-range Dependencies:** יש צורך לטפל בתלויות ארוכות טווח בטקסט.
  <!-- Need to handle long-range dependencies in text -->
- **Parallelization:** נדרש אימון מהיר על קורפוס עצום (חישוב מקבילי בניגוד ל-RNN/LSTM).
  <!-- Fast training on massive corpus required (parallel computation unlike RNN/LSTM) -->
- **Complex Relationships:** המשימה דורשת הבנת הקשר בין משפטים (QA, הסקת מסקנות).
  <!-- Task requires understanding relationships between sentences (QA, inference) -->
- **Transfer Learning:** רוצים להשתמש במודל שאומן מראש ולבצע Fine-tuning.
  <!-- Want to use a pre-trained model and perform fine-tuning -->

Don't use when:
- **Static Meaning:** משמעות המילים קבועה ואין חשיבות להקשר (Word2Vec/GloVe מספיקים).
  <!-- Word meanings are fixed and context doesn't matter (Word2Vec/GloVe sufficient) -->
- **Low Resources:** אין משאבי חומרה לאימון מודלים מרובי-ראשים.
  <!-- No hardware resources for training multi-head models -->
- **Simple Tasks:** המשימה פשוטה מספיק לפתרון בשיטות קלאסיות.
  <!-- Task is simple enough for classical methods -->

---

## Core Concepts

### Static vs Contextual Embeddings

| Type | Examples | Behavior | Limitation |
|------|----------|----------|------------|
| **Static** | Word2Vec, GloVe, TF-IDF | וקטור זהה למילה בכל הופעה <!-- Same vector for word in every occurrence --> | לא מבין דו-משמעות <!-- Doesn't understand ambiguity --> |
| **Contextual** | ELMo, BERT, GPT | וקטור שונה לפי הקשר <!-- Different vector based on context --> | דורש משאבי חישוב <!-- Requires compute resources --> |

### The Polysemy Problem
```
"I went to the bank to deposit money"  → bank = בנק (financial institution)
"I sat on the river bank"              → bank = גדה (riverbank)

Static Embedding: אותו וקטור לשני המקרים ❌
<!-- Static Embedding: Same vector for both cases ❌ -->
Contextual Embedding: וקטור שונה לכל הקשר ✅
<!-- Contextual Embedding: Different vector for each context ✅ -->
```

### Attention Mechanism
מנגנון ה-Attention מחשב **סכום משוקלל** של כל המילים במשפט:
<!-- The Attention mechanism computes a **weighted sum** of all words in the sentence: -->
- כל מילה "מתייחסת" (Attends) למילים אחרות
  <!-- Each word "attends" to other words -->
- המשקלים נלמדים לפי רלוונטיות
  <!-- Weights are learned based on relevance -->
- **בעיה:** אין מידע על סדר! → צריך Positional Encoding
  <!-- **Problem:** No order information! → Need Positional Encoding -->

### Multi-Head Attention
במקום Attention אחד גדול, מבצעים מספר Attentions קטנים **במקביל**:
<!-- Instead of one large Attention, perform multiple small Attentions **in parallel**: -->
- כל "ראש" (Head) מתמקד בהיבט אחר
  <!-- Each "head" focuses on a different aspect -->
- ראש אחד לומד תחביר, אחר לומד זמני פעלים, אחר לומד מיקום
  <!-- One head learns syntax, another learns verb tenses, another learns position -->
- אנלוגיה: כמו פילטרים שונים ב-CNN
  <!-- Analogy: Like different filters in CNN -->
- בסוף: משרשרים (Concatenate) ומטילים (Project)
  <!-- Finally: Concatenate and Project -->

---

## Architecture Selection

### Decision Logic: Embedding Type
```
Problem: בחירת ארכיטקטורת ייצוג מילים
<!-- Problem: Choosing word representation architecture -->
├─ If [משמעות המילה קבועה תמיד] → **Static Embeddings** (Word2Vec/GloVe)
│  <!-- If [word meaning is always fixed] -->
├─ If [נדרש הקשר אך הדאטה מוגבל] → **ELMo** (LSTM-based)
│  <!-- If [context needed but data limited] -->
└─ If [נדרש הקשר עמוק + מקביליות + Transfer Learning] → **Transformers** (BERT/GPT)
   <!-- If [deep context + parallelization + Transfer Learning needed] -->
```

### Decision Logic: Pre-training Task
```
Problem: בחירת משימת אימון
<!-- Problem: Choosing training task -->
├─ If [הבנת הקשר בתוך משפט בודד] → **Masked Language Modelling (MLM)**
│  <!-- If [understanding context within single sentence] -->
└─ If [הבנת הקשר בין משפטים (QA, הטמעה)] → **Next Sentence Prediction (NSP)**
   <!-- If [understanding context between sentences (QA, embedding)] -->
```

### Architecture Comparison

| Architecture | Processing | Context | Best For |
|--------------|------------|---------|----------|
| **RNN/LSTM** | Sequential | Unidirectional/Bidirectional | רצפים קצרים, משאבים מוגבלים <!-- Short sequences, limited resources --> |
| **ELMo** | Sequential (Bi-LSTM) | Bidirectional | Transfer Learning בסיסי <!-- Basic Transfer Learning --> |
| **Transformer** | Parallel | Full Attention | אימון מהיר, רצפים ארוכים <!-- Fast training, long sequences --> |
| **BERT** | Parallel (Encoder) | Bidirectional | סיווג, Q&A, NER <!-- Classification, Q&A, NER --> |
| **GPT** | Parallel (Decoder) | Unidirectional (Left-to-Right) | יצירת טקסט <!-- Text generation --> |

---

## BERT Input Structure

### Required Components
```
Input = Token Embedding + Segment Embedding + Position Embedding
```

### Token Structure
```
Raw:     "The cat sat"  [SEP]  "On the mat"
Tokens:  [CLS] The cat sat [SEP] On the mat [SEP]
Segment:   A    A   A   A    A    B   B   B    B
Position:  0    1   2   3    4    5   6   7    8
```

### Special Tokens
| Token | Purpose | Usage |
|-------|---------|-------|
| `[CLS]` | Classification | תחילת כל רצף. הייצוג שלו משמש לסיווג <!-- Start of every sequence. Its representation is used for classification --> |
| `[SEP]` | Separator | מפריד בין משפטים / סוף רצף <!-- Separates sentences / end of sequence --> |
| `[MASK]` | Masking | מסתיר מילים באימון MLM <!-- Hides words in MLM training --> |
| `[PAD]` | Padding | ריפוד לאורך אחיד <!-- Padding to uniform length --> |

---

## Pre-training Tasks

### 1. Masked Language Modelling (MLM)

**מטרה:** לחזות מילים מוסתרות על סמך ההקשר.
<!-- **Goal:** Predict hidden words based on context. -->

**אלגוריתם (80/10/10 Rule):**
<!-- **Algorithm (80/10/10 Rule):** -->
```python
def apply_bert_masking(tokens):
    """
    BERT MLM Masking Strategy.
    Select 15% of tokens for prediction.
    """
    # Step 1: Select 15% of tokens randomly
    selected_indices = random_sample(tokens, rate=0.15)

    masked_input = tokens.copy()
    labels = []  # Loss calculated only on selected tokens

    for idx in selected_indices:
        prob = random.random()

        # 80% → Replace with [MASK]
        if prob < 0.8:
            masked_input[idx] = "[MASK]"

        # 10% → Replace with RANDOM word
        # Forces model to verify context validity
        elif prob < 0.9:
            masked_input[idx] = get_random_word_from_vocab()

        # 10% → Keep UNCHANGED
        # Biases representation towards actual word
        else:
            masked_input[idx] = tokens[idx]

        # Always record original for loss calculation
        labels.append((idx, tokens[idx]))

    return masked_input, labels
```

**Why 80/10/10?**
- **80% [MASK]:** מלמד את המודל לחזות מילים חסרות
  <!-- Teaches model to predict missing words -->
- **10% Random:** מאלץ בדיקת תקינות ההקשר (לא רק "מצא את ה-MASK")
  <!-- Forces context validity check (not just "find the MASK") -->
- **10% Original:** שומר על קשר לייצוג המילה האמיתית
  <!-- Maintains connection to actual word representation -->

### 2. Next Sentence Prediction (NSP)

**מטרה:** ללמוד קשרים סמנטיים ברמת השיח.
<!-- **Goal:** Learn semantic relationships at discourse level. -->

**אלגוריתם:**
<!-- **Algorithm:** -->
```python
def prepare_nsp_data(corpus):
    """
    Create sentence pairs for NSP training.
    50% real consecutive pairs, 50% random pairs.
    """
    pairs = []

    for doc in corpus:
        sentences = split_to_sentences(doc)

        for i in range(len(sentences) - 1):
            # 50% → Real consecutive pair
            if random.random() < 0.5:
                pair = (sentences[i], sentences[i+1])
                label = "IsNext"

            # 50% → Random pair
            else:
                random_sentence = get_random_sentence(corpus)
                pair = (sentences[i], random_sentence)
                label = "NotNext"

            pairs.append((pair, label))

    return pairs
```

**Output:** הסתברות בטוקן `[CLS]` האם משפט B עוקב ל-A.
<!-- **Output:** Probability at `[CLS]` token whether sentence B follows A. -->

---

## Implementation Steps

### 1. Tokenization & Encoding
```python
# Pseudo-code for BERT input preparation
def prepare_bert_input(text_a, text_b=None):
    """
    Prepare input for BERT model.
    """
    # Tokenize
    tokens_a = tokenize(text_a)
    tokens = ["[CLS]"] + tokens_a + ["[SEP]"]
    segment_ids = [0] * len(tokens)

    # Add second sentence if exists
    if text_b:
        tokens_b = tokenize(text_b)
        tokens += tokens_b + ["[SEP]"]
        segment_ids += [1] * (len(tokens_b) + 1)

    # Convert to IDs
    token_ids = convert_to_ids(tokens)

    # Add positional encoding (handled by model)
    position_ids = list(range(len(tokens)))

    # Pad to max_length
    padding_length = max_length - len(tokens)
    token_ids += [0] * padding_length  # [PAD] = 0
    segment_ids += [0] * padding_length
    attention_mask = [1] * len(tokens) + [0] * padding_length

    return {
        'input_ids': token_ids,
        'segment_ids': segment_ids,
        'attention_mask': attention_mask,
        'position_ids': position_ids
    }
```

### 2. Using [CLS] for Classification
```python
def bert_classification_forward(bert_model, inputs, num_classes):
    """
    Use BERT for classification tasks.
    """
    # Get BERT outputs
    outputs = bert_model(**inputs)

    # Extract [CLS] token representation (first token)
    cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, hidden_dim)

    # Classification head
    classifier = nn.Linear(hidden_dim, num_classes)
    logits = classifier(cls_output)

    return logits
```

### 3. Fine-tuning Strategy (ULMFiT Style)
```python
def finetune_bert(bert_model, train_data, task_type):
    """
    Three-stage fine-tuning approach.
    """
    # Stage 1: Pre-trained model (already done - use from HuggingFace)

    # Stage 2: Domain adaptation (optional)
    # Continue MLM training on your specific domain
    domain_mlm_train(bert_model, domain_corpus, epochs=1, lr=1e-5)

    # Stage 3: Task-specific fine-tuning
    # Freeze most layers, train classifier head
    for param in bert_model.base_model.parameters():
        param.requires_grad = False

    # Unfreeze last few layers (gradual unfreezing)
    for param in bert_model.encoder.layer[-2:].parameters():
        param.requires_grad = True

    # Train with low learning rate
    task_train(bert_model, train_data, epochs=3, lr=2e-5)
```

---

## Key Parameters

| Parameter | Values | When to Change |
|-----------|--------|----------------|
| **Attention Heads** | 12 (Base), 24 (Large) | הגדל כשצריך לתפוס דקויות לינגוויסטיות מרובות <!-- Increase when need to capture multiple linguistic nuances --> |
| **Hidden Size** | 768 (Base), 1024 (Large) | גדול יותר = ייצוג עשיר יותר, אך כבד יותר <!-- Larger = richer representation, but heavier --> |
| **Num Layers** | 12 (Base), 24 (Large) | יותר שכבות = הפשטה גבוהה יותר <!-- More layers = higher abstraction --> |
| **Max Sequence Length** | 512 tokens | מגבלה ארכיטקטורית של BERT <!-- BERT's architectural limitation --> |
| **Masking Rate** | 15% | פרמטר סטנדרטי. נמוך מדי = אימון איטי <!-- Standard parameter. Too low = slow training --> |
| **Masking Split** | 80/10/10 | יחס קריטי ליציבות. אל תשנה! <!-- Critical ratio for stability. Don't change! --> |
| **Fine-tune LR** | 2e-5 to 5e-5 | נמוך מאוד! גבוה מדי הורס את ה-Pre-training <!-- Very low! Too high destroys pre-training --> |

---

## Troubleshooting

### Problem: המודל מאבד את סדר המילים
<!-- Problem: Model loses word order -->
→ **Cause:** מנגנון ה-Attention הוא Weighted Sum ללא "זיכרון" של סדר.
<!-- Attention mechanism is Weighted Sum without order "memory" -->
→ **Fix:** וודא הזרקת **Positional Encoding** לקלט.
<!-- Ensure **Positional Encoding** injection to input -->

### Problem: המודל מתקשה להבין הקשר בין פסקאות
<!-- Problem: Model struggles to understand context between paragraphs -->
→ **Cause:** אימון רק על MLM (מילים בודדות).
<!-- Training only on MLM (single words) -->
→ **Fix:** הוסף משימת **Next Sentence Prediction (NSP)**.
<!-- Add **Next Sentence Prediction (NSP)** task -->

### Problem: ביצועים טובים ב-MLM אך גרועים במשימה הספציפית
<!-- Problem: Good MLM performance but poor on specific task -->
→ **Cause:** Fine-tuning לא נכון או Learning Rate גבוה מדי.
<!-- Incorrect fine-tuning or too high Learning Rate -->
→ **Fix:** השתמש ב-LR נמוך (2e-5), הקפא שכבות ושחרר בהדרגה.
<!-- Use low LR (2e-5), freeze layers and unfreeze gradually -->

### Problem: המודל מזהה "dog bites man" = "man bites dog"
→ **Cause:** בעיה ב-Positional Encodings.
<!-- Problem with Positional Encodings -->
→ **Fix:** וודא הוספת וקטורי מיקום לקלט.
<!-- Ensure position vectors are added to input -->

---

## Critical Pitfalls

⚠️ **[טעות 1]: שימוש ב-One-Hot Encoding**
<!-- [Mistake 1]: Using One-Hot Encoding -->
```python
# ❌ Wrong - sparse, inefficient
input = one_hot_encode(tokens)  # (vocab_size,) per token

# ✅ Correct - dense Token IDs through Embedding layer
input_ids = tokenizer.convert_tokens_to_ids(tokens)
embeddings = embedding_layer(input_ids)  # (hidden_dim,) per token
```

⚠️ **[טעות 2]: התעלמות מ-[CLS] Token בסיווג**
<!-- [Mistake 2]: Ignoring [CLS] Token in classification -->
```python
# ❌ Wrong - using average of all tokens
sentence_repr = outputs.last_hidden_state.mean(dim=1)

# ✅ Correct - use [CLS] token (index 0)
sentence_repr = outputs.last_hidden_state[:, 0, :]
```

⚠️ **[טעות 3]: שכחת Special Tokens**
<!-- [Mistake 3]: Forgetting Special Tokens -->
```python
# ❌ Wrong - missing structure
tokens = tokenize(text)

# ✅ Correct - proper BERT structure
tokens = ["[CLS]"] + tokenize(text_a) + ["[SEP]"] + tokenize(text_b) + ["[SEP]"]
```

⚠️ **[טעות 4]: Fine-tuning עם Learning Rate גבוה**
<!-- [Mistake 4]: Fine-tuning with high Learning Rate -->
```python
# ❌ Wrong - destroys pre-trained weights
optimizer = Adam(model.parameters(), lr=1e-3)

# ✅ Correct - very low LR for fine-tuning
optimizer = Adam(model.parameters(), lr=2e-5)
```

⚠️ **[טעות 5]: שימוש ב-Static Embeddings למשימות מורכבות**
<!-- [Mistake 5]: Using Static Embeddings for complex tasks -->
- Word2Vec/GloVe נותנים וקטור **זהה** למילה בכל הופעה.
  <!-- Word2Vec/GloVe give **identical** vector for word in every occurrence -->
- למשימות עם דו-משמעות (Polysemy) - חובה להשתמש ב-Contextual Embeddings.
  <!-- For tasks with ambiguity (Polysemy) - must use Contextual Embeddings -->

---

## Optimization Tricks

### Multi-Head Specialization
```
Head 1: מתמקד ב"מי ביצע את הפעולה" (Subject)
<!-- Focuses on "who performed the action" -->
Head 2: מתמקד ב"מתי קרתה הפעולה" (Temporal)
<!-- Focuses on "when the action occurred" -->
Head 3: מתמקד ביחסי תחביר (Syntax)
<!-- Focuses on syntactic relationships -->
...
→ Concatenate all heads → Project to next layer
```

### Transfer Learning Pipeline
```
1. Pre-training (על קורפוס עצום - Wikipedia, Books)
   <!-- Pre-training (on massive corpus - Wikipedia, Books) -->
   └── MLM + NSP

2. Domain Adaptation (אופציונלי)
   <!-- Domain Adaptation (optional) -->
   └── המשך MLM על הדאטה שלך
       <!-- Continue MLM on your data -->

3. Fine-tuning (למשימה הספציפית)
   <!-- Fine-tuning (for specific task) -->
   └── הקפא בסיס + אמן classifier head
       <!-- Freeze base + train classifier head -->
   └── שחרר שכבות בהדרגה (Gradual Unfreezing)
       <!-- Release layers gradually -->
```

### Efficient Fine-tuning
- **Freeze & Unfreeze:** התחל עם הקפאת כל השכבות, אמן רק את ה-Head, ואז שחרר שכבות בהדרגה.
  <!-- Start by freezing all layers, train only the Head, then release layers gradually -->
- **Discriminative LR:** Learning Rate שונה לכל שכבה (נמוך יותר לשכבות עמוקות).
  <!-- Different Learning Rate per layer (lower for deeper layers) -->
- **Warmup:** התחל עם LR נמוך מאוד והגדל בהדרגה.
  <!-- Start with very low LR and increase gradually -->

---

## vs Alternatives

| This (Transformer) | Alternative | Prefer This When | Prefer Alt When |
|--------------------|-------------|------------------|-----------------|
| **Parallel** | RNN/LSTM (Sequential) | יש GPU חזק, רוצים אימון מהיר <!-- Strong GPU, want fast training --> | חומרה מוגבלת, רצפים פשוטים <!-- Limited hardware, simple sequences --> |
| **Contextual** | GloVe (Static) | מילים פוליסמיות נפוצות <!-- Polysemous words common --> | משמעות קבועה, משאבים דלים <!-- Fixed meaning, scarce resources --> |
| **BERT** | GPT | סיווג, Q&A, NER <!-- Classification, Q&A, NER --> | יצירת טקסט <!-- Text generation --> |
| **Full Attention** | Local Attention | רצפים קצרים (<512) <!-- Short sequences --> | רצפים ארוכים מאוד <!-- Very long sequences --> |

---

## Real Examples from Course

### Example 1: BERT MLM Training
→ **Task:** חיזוי מילים מוסתרות. <!-- Predicting hidden words -->
→ **Input:** "The [MASK] sat on the mat"
→ **Output:** Probability distribution over vocabulary for [MASK] position.
→ **Lesson:** על ידי הסתרה אקראית, המודל נאלץ ללמוד את המבנה הפנימי של השפה.
<!-- Through random masking, the model is forced to learn the internal structure of language -->

### Example 2: BERT NSP Training
→ **Task:** חיזוי האם משפט B עוקב למשפט A. <!-- Predicting if sentence B follows sentence A -->
→ **Input Positive:** "I went to the store." [SEP] "I bought some milk."
→ **Input Negative:** "I went to the store." [SEP] "The sun is yellow."
→ **Output:** Binary classification via [CLS] token.
→ **Lesson:** NSP מכריח את המודל ללמוד קשרים ברמת השיח.
<!-- NSP forces the model to learn discourse-level relationships -->

### Example 3: Polysemy Resolution
→ **Input 1:** "I deposited money in the bank"
→ **Input 2:** "I sat by the river bank"
→ **Result:** Different embedding vectors for "bank" in each context.
→ **Lesson:** Contextual embeddings פותרים את בעיית הדו-משמעות.
<!-- Contextual embeddings solve the polysemy problem -->

---

## Quick Checklist

### Data Preparation
- [ ] המרת טקסט ל-Token IDs (לא One-hot!) <!-- Convert text to Token IDs (not One-hot!) -->
- [ ] הוספת `[CLS]` בתחילת הרצף <!-- Add `[CLS]` at sequence start -->
- [ ] הוספת `[SEP]` בין משפטים ובסוף <!-- Add `[SEP]` between sentences and at end -->
- [ ] יצירת Segment IDs (0 למשפט A, 1 למשפט B) <!-- Create Segment IDs (0 for sentence A, 1 for sentence B) -->
- [ ] יצירת Attention Mask (1 לטוקנים אמיתיים, 0 ל-padding) <!-- Create Attention Mask (1 for real tokens, 0 for padding) -->

### Pre-training (MLM)
- [ ] בחירת 15% מהטוקנים להסתרה <!-- Select 15% of tokens for masking -->
- [ ] יישום יחס 80/10/10 (Mask/Random/Original) <!-- Apply 80/10/10 ratio -->
- [ ] חישוב Loss רק על הטוקנים שנבחרו <!-- Calculate Loss only on selected tokens -->

### Architecture
- [ ] הוספת Positional Encoding <!-- Add Positional Encoding -->
- [ ] הגדרת מספר Attention Heads (12 ל-Base) <!-- Define number of Attention Heads (12 for Base) -->
- [ ] הגדרת Max Sequence Length (512) <!-- Define Max Sequence Length (512) -->

### Fine-tuning
- [ ] שימוש ב-[CLS] לסיווג <!-- Use [CLS] for classification -->
- [ ] Learning Rate נמוך מאוד (2e-5) <!-- Very low Learning Rate (2e-5) -->
- [ ] הקפאה הדרגתית של שכבות (אופציונלי) <!-- Gradual layer freezing (optional) -->
- [ ] Warmup לשלבים הראשונים <!-- Warmup for initial steps -->

### Inference
- [ ] `model.eval()` לפני חיזוי <!-- `model.eval()` before prediction -->
- [ ] טיפול נכון ב-Special Tokens <!-- Proper handling of Special Tokens -->

---

## See Also

**Prerequisites**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Text cleaning and tokenization fundamentals
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Static embeddings that contextual models improve upon
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core deep learning training concepts

**Related Concepts**
- [Text Vectorization](../../nlp-classical/reference/text_vectorization.md) - TF-IDF and BoW methods
- [Transfer Learning](../../cnn-vision/reference/transfer_learning.md) - Fine-tuning pretrained models
- [Regularization](../../deep-learning-core/reference/regularization.md) - Dropout and other regularization in BERT

**Advanced Topics**
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Modern embedding approaches for retrieval
- [Sequence Classification](../../sequence-models/reference/sequence_classification.md) - Classification tasks using transformers
- [Dimensionality Reduction](../../ml-advanced/reference/dimensionality_reduction.md) - Visualizing BERT embeddings with t-SNE

**Within This Skill**
- [Transformer Architecture](transformer_architecture.md) - Core transformer mechanics
- [HuggingFace Guide](huggingface_guide.md) - Practical implementation with HuggingFace
- [Prompt Engineering](prompt_engineering.md) - Effective prompting for transformer models
