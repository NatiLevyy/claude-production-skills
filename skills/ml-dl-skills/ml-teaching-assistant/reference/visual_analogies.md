# Visual Analogies

ASCII diagrams and visual explanations for ML/DL concepts organized by topic.

---

## Table of Contents

1. [Training & Optimization](#1-training--optimization)
   - [Gradient Descent Landscape](#gradient-descent-landscape)
   - [Training Loop Flow](#training-loop-flow)
   - [Learning Rate Effects](#learning-rate-effects)
   - [Overfitting Visual](#overfitting-visual)
   - [Bias-Variance Targets](#bias-variance-targets)
2. [Neural Network Architecture](#2-neural-network-architecture)
   - [Neural Network Layer](#neural-network-layer)
   - [Forward and Backward Pass](#forward-and-backward-pass)
   - [The Three Pillars of Learning](#the-three-pillars-of-learning)
3. [Convolutional Neural Networks](#3-convolutional-neural-networks)
   - [Convolution Operation](#convolution-operation)
   - [CNN Layer Hierarchy](#cnn-layer-hierarchy)
   - [Transfer Learning Analogy](#transfer-learning-analogy)
4. [Sequence Models](#4-sequence-models)
   - [RNN Unrolled](#rnn-unrolled)
   - [LSTM Gates Analogy](#lstm-gates-analogy)
   - [Vanishing Gradients](#vanishing-gradients)
5. [Attention & Transformers](#5-attention--transformers)
   - [Self-Attention Matrix](#self-attention-matrix)
   - [Attention Spotlight Analogy](#attention-spotlight-analogy)
   - [BERT vs GPT](#bert-vs-gpt)
   - [Transformer Variants](#transformer-variants)
6. [Evaluation Metrics](#6-evaluation-metrics)
   - [Confusion Matrix](#confusion-matrix)
   - [ROC Curve](#roc-curve)
   - [Learning Curves](#learning-curves)
7. [Data Processing](#7-data-processing)
   - [Train/Test/Val Split](#traintestval-split)
   - [Cross-Validation](#cross-validation)
   - [Data Leakage Warning](#data-leakage-warning)
   - [Scaling Pipeline](#scaling-pipeline)
8. [Model Selection](#8-model-selection)
   - [Problem Type Decision Tree](#problem-type-decision-tree)
   - [Clustering Decision Tree](#clustering-decision-tree)
   - [Ensemble Methods Map](#ensemble-methods-map)
9. [NLP & RAG](#9-nlp--rag)
   - [RAG Architecture](#rag-architecture)
   - [Embedding Space](#embedding-space)
   - [Retrieval Pipeline](#retrieval-pipeline)
10. [PyTorch Specifics](#10-pytorch-specifics)
    - [Tensor Shapes](#tensor-shapes)
    - [GPU Memory Analogy](#gpu-memory-analogy)
    - [Model Modes](#model-modes)

---

## 1. Training & Optimization

### Gradient Descent Landscape

```
    Loss
    |
    |  *  Start (high loss)
    |   \
    |    \ Step 1
    |     *
    |      \
    |       \ Step 2
    |        *
    |         \
    |     X    * Step 3 (approaching minimum)
    |   Minimum
    +-------------------------> Parameters

    Gradient points "uphill" -> we go opposite direction
```

**Analogy**: You're blindfolded on a hilly landscape.
- Feel the slope under your feet (compute gradient)
- Take a step downhill (opposite of gradient)
- Repeat until flat (minimum)

---

### Training Loop Flow

```
+------------------------------------------+
|           TRAINING LOOP                   |
+------------------------------------------+
|                                           |
|  for epoch in epochs:                     |
|      for batch in dataloader:             |
|                                           |
|          (1) optimizer.zero_grad()        |
|             |                             |
|          (2) output = model(X)    Forward |
|             |                             |
|          (3) loss = criterion(output, y)  |
|             |                             |
|          (4) loss.backward()      Backward|
|             |                             |
|          (5) optimizer.step()     Update  |
|                                           |
+------------------------------------------+
```

**Key**:
- `zero_grad()` clears old gradients (they accumulate by default!)
- `backward()` computes gradients via backpropagation
- `step()` updates weights

---

### Learning Rate Effects

```
Learning Rate: Step size in gradient descent

TOO LARGE:                    TOO SMALL:                   JUST RIGHT:
    Loss                          Loss                         Loss
    |                             |                             |
    | * *                         |*                            |*
    |*   *                        | *                           | *
    |     *                       |  *                          |  *
    |    * *                      |   *                         |   *
    |   *   *                     |    *                        |    *
    |       *                     |     *                       |     *
    |        *                    |      *                      |      ---
    +---------                    |       *****...              +--------
    Oscillates!                   Never converges!              Converges!
```

**Rule of thumb**: Start with 0.001, if loss oscillates reduce by 10x, if too slow increase by 10x.

---

### Overfitting Visual

```
     Underfit              Good Fit              Overfit
    (High Bias)           (Balanced)          (High Variance)

        ---                  ~~~~                ~~~~~~~~
       * * *               *  *  *              ********
      *     *             *      *             *        *
     *       *           *        *

   "Too simple"        "Just right"        "Memorized noise"
   Train X  Test X     Train OK Test OK    Train OK Test X
```

**Analogy - Studying for exam**:
- Underfit: Student who barely studied - fails everything
- Good fit: Student who understood concepts - handles new questions
- Overfit: Student who memorized answers - fails when wording changes

---

### Bias-Variance Targets

```
                    Low Variance         High Variance
                +------------------+------------------+
                |                  |                  |
    Low Bias    |   * *            |    *   *         |
                |     * (X)        |  *   (X)   *     |
                |   *              |       *          |
                |   IDEAL          |  OVERFITTING     |
                +------------------+------------------+
                |                  |                  |
    High Bias   |   * * *          |  *      *        |
                |       (X)        |    (X)           |
                |                  |    *      *      |
                |  UNDERFITTING    |     WORST        |
                +------------------+------------------+

                (X) = Target (true value)
                *  = Predictions
```

**Interpretation**:
- Low Bias, Low Variance: Predictions clustered around target
- Low Bias, High Variance: Centered but scattered (overfitting)
- High Bias, Low Variance: Clustered but off-target (underfitting)
- High Bias, High Variance: Off-target and scattered (worst)

---

## 2. Neural Network Architecture

### Neural Network Layer

```
Input [x1, x2, x3]
        |
        v
    +-----------+
    |  Weights  |  W * x + b
    |     +     |
    |   Bias    |
    +-----------+
        |
        v
   Activation f()    <- Non-linearity (ReLU, sigmoid)
        |
        v
Output [y1, y2]

Without activation: All layers collapse to one linear transformation!
```

---

### Forward and Backward Pass

```
Forward Pass (compute output):
Input ---> Layer 1 ---> Layer 2 ---> Layer 3 ---> Loss
           w1          w2          w3

Backward Pass (compute gradients via chain rule):
dL/dw1 <-- dL/dw2 <-- dL/dw3 <-- dL/output
```

**Analogy**: Factory assembly line
- Forward: Raw materials -> finished product
- Backward: Trace blame for defects back through assembly line

---

### The Three Pillars of Learning

```
+------------------------------------------------------------+
|  1. ASSUMPTION (Model)     - What shape is the solution?    |
|     -> The function family (Linear, Polynomial, NN)         |
|                                                              |
|  2. CRITERION (Loss)       - What counts as "good"?         |
|     -> The Loss function (MSE, Cross-Entropy, etc.)        |
|                                                              |
|  3. SEARCH (Optimization)  - How to find the solution?      |
|     -> The Algorithm (Gradient Descent, Adam)               |
+------------------------------------------------------------+
```

---

## 3. Convolutional Neural Networks

### Convolution Operation

```
Convolution = Sliding window that detects patterns

Image:                  Filter (3x3):         Output:
+-----------+          +---------+           Multiply
| 1 2 3 4 5 |          | 1  0 -1 |           element-wise,
| 6 7 8 9 10|   *      | 1  0 -1 |    ->     sum up
| ...       |          | 1  0 -1 |
+-----------+          +---------+

This filter detects vertical edges!
```

**Output Size Formula**:
```
Output Size = (Input - Kernel + 2*Padding) / Stride + 1

Example: Input=28, Kernel=3, Padding=1, Stride=1
Output = (28 - 3 + 2*1) / 1 + 1 = 28 (same size)

"Same" padding rule: padding = kernel_size // 2
```

---

### CNN Layer Hierarchy

```
Layer 1: Edges        Layer 2: Textures     Layer 3: Parts        Layer 4: Objects
+-----+              +-----+               +-----+               +-----+
| / \ |              |#####|               | eye |               | cat |
| - | |              |=====|               | nose|               | dog |
+-----+              +-----+               +-----+               +-----+

Low-level             Mid-level             High-level            Semantic
features              features              features              features

Deeper = More abstract understanding
```

---

### Transfer Learning Analogy

```
Training from scratch:
"Learn to see from birth"
- Needs millions of images
- Takes days/weeks

Transfer learning:
"I already know what edges, textures, objects look like"
"Just teach me YOUR specific categories"
- Needs hundreds/thousands of images
- Takes hours

Pretrained Model:
[Frozen: edges] -> [Frozen: textures] -> [Frozen: parts] -> [Trainable: YOUR classes]
```

---

## 4. Sequence Models

### RNN Unrolled

```
Time:    t-1        t          t+1
          |         |           |
          v         v           v
Input:   x_{t-1}    x_t        x_{t+1}
          |         |           |
          v         v           v
        +---+     +---+       +---+
h_{t-2}->| h |---->| h |------>| h |-> h_{t+1}
        +---+     +---+       +---+
          |         |           |
          v         v           v
Output:  y_{t-1}    y_t        y_{t+1}

Hidden state h carries information through time
```

---

### LSTM Gates Analogy

```
LSTM = "Memory with bouncers at the door"

+------------------+
|  Forget Gate:    |  "Should I throw out old memories?"
|  [0 to 1 scale]  |
+------------------+
         |
         v
+------------------+
|  Input Gate:     |  "Should I let new info in?"
|  [0 to 1 scale]  |
+------------------+
         |
         v
+------------------+
|  Cell State:     |  "Long-term memory storage"
|  (updated)       |
+------------------+
         |
         v
+------------------+
|  Output Gate:    |  "What should I tell the next layer?"
|  [0 to 1 scale]  |
+------------------+

The cell state = "long-term memory"
The hidden state = "working memory"
```

---

### Vanishing Gradients

```
Problem with vanilla RNN:

Gradient:  1.0 -> 0.5 -> 0.25 -> 0.125 -> 0.0625 -> ~0
          Layer 1   2      3       4        5

Each layer multiplies gradient by <1
After many layers, gradient vanishes!
Network can't learn long-term dependencies.

LSTM solution: "Highway" for gradients through cell state
    Cell state passes through with only additions
    Gradients can flow freely backward
```

---

## 5. Attention & Transformers

### Self-Attention Matrix

```
Input: "The cat sat"

Attention Matrix (who attends to whom):
           The   cat   sat
    The   [0.1   0.3   0.6]  <- "The" looks mostly at "sat"
    cat   [0.2   0.1   0.7]  <- "cat" looks mostly at "sat"
    sat   [0.3   0.5   0.2]  <- "sat" looks at "cat" (subject)

Each word creates a weighted average of all value vectors
```

---

### Attention Spotlight Analogy

```
Query: "What's happening to the subject?"
                    |
                    v
Sentence: "The cat sat on the mat"
           |    |    |   |   |
           v    v    v   v   v
Keys:      k1   k2   k3  k4  k5
           |    |    |   |   |
Attention: 0.1  0.5  0.3 0.05 0.05  (sums to 1)
           |    |    |   |   |
Values:    v1   v2   v3  v4  v5
           |    |    |   |   |
           +----+----+---+---+
                    |
                    v
           Weighted sum of values
           (mostly about "cat" and "sat")

Analogy: Spotlight at a concert
- Query = You in audience (what you're looking for)
- Keys = Performers waving (what they offer)
- Values = Their music (what they contribute)
- Attention = How much spotlight each gets
```

---

### BERT vs GPT

```
BERT (Encoder - Bidirectional):
"The [MASK] sat on the mat"
  <------------------>
  Sees entire sentence bidirectionally
  Best for: Classification, NER, Q&A

GPT (Decoder - Autoregressive):
"The cat sat"
  --------->
  Only sees left context
  Best for: Text generation, chat
```

---

### Transformer Variants

```
+------------------------------------------------------------+
|                 TRANSFORMER VARIANTS                         |
+------------------------------------------------------------+
|                                                              |
|  Encoder-Only (BERT, RoBERTa)                               |
|  +-- Bidirectional (sees full context)                      |
|  +-- Best for: Classification, NER, Q&A                     |
|  +-- Pre-training: Masked Language Model (MLM)              |
|                                                              |
|  Decoder-Only (GPT, LLaMA, Claude)                          |
|  +-- Autoregressive (left-to-right)                         |
|  +-- Best for: Text generation, chat, code                  |
|  +-- Pre-training: Next token prediction                    |
|                                                              |
|  Encoder-Decoder (T5, BART)                                 |
|  +-- Full attention in encoder, causal in decoder           |
|  +-- Best for: Translation, summarization                   |
|  +-- Pre-training: Span corruption + reconstruction         |
|                                                              |
+------------------------------------------------------------+
```

---

## 6. Evaluation Metrics

### Confusion Matrix

```
                    PREDICTED
                 Positive    Negative
              +-----------+-----------+
    Positive  |    TP     |    FN     |  <- Actual Positives
ACTUAL        |  (Hit)    |  (Miss)   |
              +-----------+-----------+
    Negative  |    FP     |    TN     |  <- Actual Negatives
              | (False    | (Correct  |
              |  Alarm)   | Rejection)|
              +-----------+-----------+
                   ^
              Type I Error (FP): "See things that aren't there"
              Type II Error (FN): "Miss things that are there"
```

---

### ROC Curve

```
TPR
(Recall)
  1 |            ___---
    |         _--
    |       _-
    |     _-        Model
0.5 |   _-
    |  /
    | /
    |/____________________  Random (diagonal)
  0 +-----------+----------> FPR
    0          0.5         1

AUC = Area Under Curve
- AUC = 1.0: Perfect
- AUC = 0.5: Random (worthless)
- AUC > 0.8: Good
```

---

### Learning Curves

```
Error
  |
  |  \                    Underfitting
  |   \    ___________    region
  |    \  /Test Error \
  |     \/             \_________
  |      \
  |       \___Training Error____
  |
  +---------------------------------> Model Complexity
       Simple              Complex

       ^                    ^
    Underfitting        Overfitting
    (both high)         (gap between curves)
```

**Interpretation**:
- Large gap between train and test = Overfitting
- Both curves high = Underfitting
- Both curves low and close = Good fit

---

## 7. Data Processing

### Train/Test/Val Split

```
Full Dataset (100%)
+------------------+--------+--------+
|      Train       |  Val   |  Test  |
|      (70%)       | (15%)  | (15%)  |
+------------------+--------+--------+

Train: Learn patterns
Val:   Tune hyperparameters, early stopping
Test:  Final evaluation (touch ONCE!)
```

---

### Cross-Validation

```
5-Fold Cross-Validation:

Fold 1: [TEST] [TRAIN] [TRAIN] [TRAIN] [TRAIN]  -> Score1
Fold 2: [TRAIN] [TEST] [TRAIN] [TRAIN] [TRAIN]  -> Score2
Fold 3: [TRAIN] [TRAIN] [TEST] [TRAIN] [TRAIN]  -> Score3
Fold 4: [TRAIN] [TRAIN] [TRAIN] [TEST] [TRAIN]  -> Score4
Fold 5: [TRAIN] [TRAIN] [TRAIN] [TRAIN] [TEST]  -> Score5

Final Score = Average(Score1...Score5)

Benefits:
- Every sample used for both training and testing
- More robust performance estimate
- Reduces lucky/unlucky split effects
```

---

### Data Leakage Warning

```
WRONG (Data Leakage):
+---------------------------------------------------+
| Scale/Transform ALL data                          |
| X_scaled = scaler.fit_transform(ALL_X) <- BAD!   |
| Then split into train/test                        |
| Result: Scaler "sees" test data statistics!       |
+---------------------------------------------------+

CORRECT:
+---------------------------------------------------+
| Split FIRST                                       |
| X_train, X_test = train_test_split(X)            |
| Then fit scaler on train ONLY                     |
| scaler.fit(X_train)                              |
| X_train_scaled = scaler.transform(X_train)       |
| X_test_scaled = scaler.transform(X_test)         |
+---------------------------------------------------+
```

---

### Scaling Pipeline

```
Raw Data -> Split -> Scale -> Model -> Predict
             |         |
             |         +-> fit on TRAIN only
             |             transform on BOTH
             |
             +-> FIRST step!

scaler.fit_transform(X_train)  <- Learn + Apply
scaler.transform(X_test)       <- Apply only (DON'T fit!)
```

---

## 8. Model Selection

### Problem Type Decision Tree

```
What's your target variable?
|
+-- Continuous (price, temperature)
|   |
|   +-- Linear relationship? -> Linear Regression
|   +-- Non-linear? -> Polynomial, Tree-based, Neural Network
|
+-- Categorical (spam/not, classes)
|   |
|   +-- Binary (2 classes)
|   |   +-- Interpretable? -> Logistic Regression
|   |   +-- Performance? -> XGBoost, Neural Network
|   |
|   +-- Multi-class (3+ classes)
|       +-- Logistic Regression (one-vs-rest)
|       +-- Random Forest
|       +-- Neural Network
|
+-- No target (unsupervised)
    |
    +-- Grouping? -> Clustering (K-Means, DBSCAN)
    +-- Dimensionality? -> PCA, t-SNE, UMAP
```

---

### Clustering Decision Tree

```
Need to cluster data?
|
+-- Know number of clusters (k)?
|   +-- Yes -> K-Means
|   +-- No -> DBSCAN or Hierarchical
|
+-- Data has varying densities?
|   +-- Yes -> DBSCAN or HDBSCAN
|   +-- No -> K-Means
|
+-- Need hierarchical structure?
|   +-- Yes -> Hierarchical Clustering
|
+-- Geographic data?
    +-- Yes -> DBSCAN with Haversine distance
```

---

### Ensemble Methods Map

```
Ensemble Methods
|
+-- Bagging (Parallel - Reduce Variance)
|   |
|   +-- Random Forest
|   +-- Bagging Classifier
|   |
|   Training: Build many models on bootstrap samples
|   Prediction: Vote/Average
|
+-- Boosting (Sequential - Reduce Bias)
    |
    +-- AdaBoost
    +-- Gradient Boosting
    +-- XGBoost
    +-- CatBoost
    |
    Training: Each model focuses on previous errors
    Prediction: Weighted combination

+-------------+----------+----------+-----------------+
| Aspect      | Bagging  | Boosting | Use When        |
+-------------+----------+----------+-----------------+
| Training    | Parallel | Sequential|                 |
| Goal        | Reduce   | Reduce   |                 |
|             | variance | bias     |                 |
| Overfitting | Less     | More     | Bagging safer   |
| Speed       | Faster   | Slower   | Bagging faster  |
+-------------+----------+----------+-----------------+
```

---

## 9. NLP & RAG

### RAG Architecture

```
+------------------------------------------------------------+
|                    INDEXING STAGE (Offline)                  |
+------------------------------------------------------------+
|   Parse  ->  Chunk  ->  Embed  ->  Store                    |
|   (PDF)     (500t)    (384d)    (FAISS/Chroma)             |
+------------------------------------------------------------+
|                    RUNTIME STAGE (Online)                    |
+------------------------------------------------------------+
|   Query  ->  Embed  ->  Retrieve  ->  Inject  ->  Generate |
|   (user)    (384d)    (top-k)      (prompt)   (LLM)        |
+------------------------------------------------------------+
```

**Analogy**: RAG = "Open book exam" for LLMs

---

### Embedding Space

```
Similar documents are CLOSE in embedding space:

    * "machine learning tutorial"
        \
          * "ML course content"
            \
              * "deep learning basics"


    * "cooking recipes"
    (far away - different topic)

Word embeddings example:
    king -----> queen
      |           |
      | (male)    | (female)
      |           |
    man -------> woman
```

---

### Retrieval Pipeline

```
Query: "How do I train a neural network?"
            |
            v
       [Embed Query]
            |
            v
       [Search Vector DB]
            |
            v
    Top 3 relevant chunks:
    1. "Training neural networks involves..."
    2. "Use backpropagation to update..."
    3. "Choose optimizer like Adam..."
            |
            v
       [Inject into prompt]
            |
            v
    "Using the following context: [chunks]
     Answer: How do I train a neural network?"
            |
            v
       [LLM generates grounded answer]
```

---

## 10. PyTorch Specifics

### Tensor Shapes

```
Tensor = N-dimensional array

0D: scalar       42
1D: vector      [1, 2, 3]
2D: matrix      [[1,2], [3,4]]
3D: volume      [[[1,2],[3,4]], [[5,6],[7,8]]]
4D: batch+3D    Images: [batch, channels, height, width]

Image tensors: [Batch, Channels, Height, Width]
images = torch.randn(32, 3, 224, 224)
                     |   |   |    |
                     |   |   |    +-- Width
                     |   |   +-- Height
                     |   +-- Channels (RGB=3, Grayscale=1)
                     +-- Batch size

Sequence tensors: [Batch, Sequence, Features]
sequences = torch.randn(32, 100, 256)
                        |   |    |
                        |   |    +-- Feature/embedding dim
                        |   +-- Sequence length
                        +-- Batch size
```

---

### GPU Memory Analogy

```
GPU Memory = Hotel

- Tensors = Guests checking in
- .to(device) = Booking a room
- .cpu() = Checking out
- torch.cuda.empty_cache() = Cleaning empty rooms
- OOM Error = Hotel full!

Solutions:
- Smaller batch = fewer guests at once
- Gradient accumulation = guests take turns
- del tensor = force checkout

# Check GPU memory
torch.cuda.memory_allocated()  # Currently used
torch.cuda.memory_reserved()   # Total reserved
```

---

### Model Modes

```
+-------------------+-------------------+-------------------+
|                   |    model.train()  |    model.eval()   |
+-------------------+-------------------+-------------------+
| Dropout           | Active (zeros     | Disabled (all     |
|                   | random neurons)   | neurons active)   |
+-------------------+-------------------+-------------------+
| BatchNorm         | Uses batch stats  | Uses running      |
|                   | (mean, var)       | stats from train  |
+-------------------+-------------------+-------------------+
| When to use       | Training loop     | Validation,       |
|                   |                   | Testing, Inference|
+-------------------+-------------------+-------------------+

ALWAYS use with torch.no_grad() for inference:
    model.eval()
    with torch.no_grad():
        predictions = model(X_test)
```

---

## Quick Reference

### Visual Templates

When creating explanations:

```
1. FLOW DIAGRAMS: For processes
   Input -> Step1 -> Step2 -> Output

2. HIERARCHY DIAGRAMS: For relationships
   Parent
   +-- Child 1
   |   +-- Grandchild
   +-- Child 2

3. COMPARISON TABLES: For alternatives
   +----------+--------+--------+
   | Aspect   | OptionA| OptionB|
   +----------+--------+--------+

4. MATRIX DIAGRAMS: For 2D relationships
            Low      High
        +--------+--------+
   Low  | Cell   | Cell   |
        +--------+--------+
   High | Cell   | Cell   |
        +--------+--------+

5. SCATTER/PLOT: For data relationships
   y
   |  *
   | * *
   |*
   +-------> x
```

### Character Reference

```
Box drawing:
+---+  Top-left, top-right, bottom corners
|   |  Vertical borders
+---+  Horizontal borders

Arrows:
->  -->  Right arrow
<-  <--  Left arrow
|        Vertical
v        Down arrow

Tree structure:
+-- Branch
|   +-- Sub-branch
+-- Another branch

Bullets:
* Item
- Item
```

---

## See Also

### Prerequisites
- [../../ml-fundamentals/reference/model_evaluation.md](../../ml-fundamentals/reference/model_evaluation.md) - Understanding evaluation metrics visualized in confusion matrix and ROC curve diagrams
- [../../ml-fundamentals/reference/feature_engineering.md](../../ml-fundamentals/reference/feature_engineering.md) - Data preprocessing concepts that precede the scaling pipeline visuals

### Related Concepts
- [../../cnn-vision/reference/convolution_basics.md](../../cnn-vision/reference/convolution_basics.md) - Detailed visuals of convolution operations and filter mechanics
- [../../deep-learning-core/reference/optimization.md](../../deep-learning-core/reference/optimization.md) - Complements the gradient descent and learning rate visualizations with optimizer theory
- [../../rag-retrieval/reference/rag_architectures.md](../../rag-retrieval/reference/rag_architectures.md) - Expands on RAG architecture diagrams with implementation details

### Advanced Topics
- [../../transformers-llm/reference/transformer_architecture.md](../../transformers-llm/reference/transformer_architecture.md) - Full transformer architecture diagrams building on attention mechanism visuals
- [../../sequence-models/reference/rnn_fundamentals.md](../../sequence-models/reference/rnn_fundamentals.md) - More detailed RNN unrolling and LSTM gate visualizations
- [../../ml-advanced/reference/ensemble_methods.md](../../ml-advanced/reference/ensemble_methods.md) - Extends ensemble methods map with detailed bagging vs boosting comparisons
