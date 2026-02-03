# Practice Exercises Reference

> Self-test questions and exercises for ML/DL concepts.

## Table of Contents
1. [Machine Learning Fundamentals](#machine-learning-fundamentals)
2. [Deep Learning Basics](#deep-learning-basics)
3. [Neural Network Architecture](#neural-network-architecture)
4. [Training and Optimization](#training-and-optimization)
5. [Model Evaluation](#model-evaluation)
6. [Practical Scenarios](#practical-scenarios)

---

## Machine Learning Fundamentals

### Conceptual Questions

**Q1: Supervised vs Unsupervised**
```
Which of these tasks is unsupervised learning?
A) Predicting house prices from features
B) Classifying emails as spam/not spam
C) Grouping customers by purchasing behavior
D) Predicting whether a patient has diabetes

Answer: C - Clustering is unsupervised (no labels provided)
```

**Q2: Overfitting Detection**
```
Your model has:
- Training accuracy: 99%
- Validation accuracy: 75%

What is this called and how would you fix it?

Answer: This is overfitting. Solutions:
1. Add regularization (L1/L2, dropout)
2. Get more training data
3. Reduce model complexity
4. Use data augmentation
5. Early stopping
```

**Q3: Feature Scaling**
```
Why do we scale features before training?

Answer:
1. Gradient descent converges faster with similar scales
2. Distance-based algorithms (KNN, SVM) need it
3. Regularization penalizes features equally
4. Prevents numerical instability

When NOT to scale: Tree-based models (Random Forest, XGBoost)
```

### Quick Exercises

**Exercise 1: Bias-Variance Tradeoff**
```
Label each scenario as high bias, high variance, or good fit:

A) Training error: 25%, Test error: 26%
B) Training error: 1%, Test error: 20%
C) Training error: 3%, Test error: 5%

Answers:
A) High bias (underfitting) - both errors high
B) High variance (overfitting) - big gap
C) Good fit - low errors, small gap
```

**Exercise 2: Train/Val/Test Split**
```
You have 1000 samples. Design splits for:
A) Normal dataset
B) Very small dataset
C) Time series data

Answers:
A) 70/15/15 or 80/10/10 (700/150/150)
B) Use K-fold CV (5 or 10 folds)
C) Time-based split (no shuffling), or walk-forward validation
```

---

## Deep Learning Basics

### Conceptual Questions

**Q1: Activation Functions**
```
Match the activation function to its use case:

1. ReLU          a) Output for binary classification
2. Sigmoid       b) Hidden layers in most networks
3. Softmax       c) Output for multi-class classification
4. Tanh          d) Output for multi-label classification

Answers: 1-b, 2-a/d, 3-c, 4-sometimes hidden layers
```

**Q2: Vanishing Gradient**
```
Why do deep networks with sigmoid activations suffer from
vanishing gradients?

Answer:
- Sigmoid squashes values to [0, 1]
- Gradient of sigmoid is max 0.25 (at x=0)
- Gradients multiply through layers
- 0.25^N becomes very small for deep networks
- Solution: Use ReLU (gradient = 1 for x > 0)
```

**Q3: BatchNorm Purpose**
```
List 3 benefits of Batch Normalization:

Answer:
1. Faster training (can use higher learning rates)
2. Reduces internal covariate shift
3. Has regularization effect
4. Makes network less sensitive to initialization
5. Helps with vanishing/exploding gradients
```

### Calculation Exercises

**Exercise 1: Parameter Count**
```
Calculate the number of trainable parameters:

Input: 784 → Dense(256) → Dense(128) → Dense(10)

Answer:
Layer 1: 784 × 256 + 256 = 200,960
Layer 2: 256 × 128 + 128 = 32,896
Layer 3: 128 × 10 + 10 = 1,290
Total: 235,146 parameters
```

**Exercise 2: CNN Output Size**
```
Input: 28×28×1
Conv2d(32, kernel=5, padding=0, stride=1)
MaxPool(2)

What's the output size after each layer?

Answer:
After Conv: (28-5)/1 + 1 = 24 → 24×24×32
After Pool: 24/2 = 12 → 12×12×32
```

**Exercise 3: Receptive Field**
```
Calculate the receptive field:
Conv(3×3) → Conv(3×3) → Conv(3×3)

Answer:
Layer 1: 3×3
Layer 2: 3 + (3-1) = 5×5
Layer 3: 5 + (3-1) = 7×7

Final receptive field: 7×7
```

---

## Neural Network Architecture

### Design Questions

**Q1: Architecture Choice**
```
What architecture for each task?

A) Image classification (1000 classes)
B) Sentiment analysis
C) Machine translation
D) Object detection

Answers:
A) CNN (ResNet, EfficientNet)
B) LSTM/Transformer (BERT)
C) Encoder-Decoder Transformer
D) CNN with detection head (YOLO, Faster R-CNN)
```

**Q2: Skip Connections**
```
Why do ResNets use skip connections?

Answer:
1. Enable gradient flow to early layers
2. Allow training of very deep networks (100+ layers)
3. Enable learning identity function easily
4. Provide "gradient highways"
5. Help with vanishing gradient problem
```

**Q3: Attention Mechanism**
```
In the attention formula: Attention(Q,K,V) = softmax(QK^T/√d_k)V

Why divide by √d_k?

Answer:
Without scaling:
- Dot products grow with dimension d_k
- Large values push softmax to extreme values
- Gradients become very small

Scaling keeps variance ≈ 1, keeping softmax in sensitive region
```

### Architecture Exercises

**Exercise 1: Design a Network**
```
Design a CNN for CIFAR-10 (32×32×3 → 10 classes):
Requirements: <500K parameters, >85% accuracy

Sample Answer:
Conv(32, 3×3) → BN → ReLU → Pool
Conv(64, 3×3) → BN → ReLU → Pool
Conv(128, 3×3) → BN → ReLU → Pool
Flatten → Dense(256) → Dropout(0.5) → Dense(10)

Parameters: ~400K
```

**Exercise 2: Fix the Architecture**
```
What's wrong with this network?

Input(100) → Dense(10) → ReLU → Dense(10) → ReLU → Output(100)

Answer:
Bottleneck too narrow!
100 → 10 → 10 → 100 loses too much information.
Should be: 100 → 64 → 64 → 100 (gradual reduction)
```

---

## Training and Optimization

### Conceptual Questions

**Q1: Learning Rate**
```
Your loss curve looks like this:
- First 10 epochs: Loss decreases slowly
- Then: Loss plateaus at high value

What might be wrong and how to fix it?

Answer:
Learning rate too low. Solutions:
1. Increase learning rate
2. Use learning rate finder
3. Use warm-up + decay schedule
4. Try different optimizer (Adam)
```

**Q2: Batch Size Trade-offs**
```
Compare training with batch_size=16 vs batch_size=256:

Batch 16:
+ More updates per epoch
+ More regularization (noise)
- Slower (less parallelism)
- Less stable gradients

Batch 256:
+ Faster (GPU utilization)
+ More stable gradients
- Fewer updates per epoch
- May need higher learning rate
```

**Q3: Optimizer Selection**
```
When would you use SGD+Momentum over Adam?

Answer:
SGD+Momentum:
- Final fine-tuning (often generalizes better)
- Image classification (traditional choice)
- When computational budget is not a concern

Adam:
- Default choice for most tasks
- NLP/Transformers
- Quick experimentation
```

### Debugging Exercises

**Exercise 1: Loss is NaN**
```
Your loss becomes NaN after a few batches. List debugging steps:

Answer:
1. Check for log(0) or division by zero
2. Lower the learning rate
3. Add gradient clipping
4. Check for inf values in data
5. Verify data normalization
6. Check if labels are correct range
7. Use BCEWithLogitsLoss instead of BCE + sigmoid
```

**Exercise 2: No Learning**
```
Loss is not decreasing at all. What to check?

Answer:
1. Verify data is loaded correctly (visualize)
2. Check labels match inputs
3. Verify model.train() is set
4. Check gradients are flowing (not zero)
5. Try higher learning rate
6. Check loss function is correct
7. Verify optimizer.zero_grad() is called
```

---

## Model Evaluation

### Metrics Questions

**Q1: Metric Selection**
```
Choose the best metric for each scenario:

A) Cancer detection (false negatives are costly)
B) Spam filter (false positives are annoying)
C) Balanced multi-class classification
D) Imbalanced fraud detection

Answers:
A) Recall (catch all positive cases)
B) Precision (avoid wrong spam labels)
C) Accuracy or Macro-F1
D) PR-AUC or F1 (not accuracy!)
```

**Q2: Confusion Matrix**
```
Given this confusion matrix for binary classification:

           Predicted
           Neg  Pos
Actual Neg  85   15
       Pos  25   75

Calculate: Accuracy, Precision, Recall, F1

Answer:
Accuracy = (85+75)/200 = 80%
Precision = 75/(75+15) = 83.3%
Recall = 75/(75+25) = 75%
F1 = 2×(0.833×0.75)/(0.833+0.75) = 78.9%
```

**Q3: Cross-Validation**
```
When should you use stratified K-fold?

Answer:
When classes are imbalanced.
Stratified K-fold ensures each fold has same class distribution
as the full dataset, giving more reliable estimates.
```

### Evaluation Exercises

**Exercise 1: Interpret ROC Curve**
```
Model A: AUC = 0.95
Model B: AUC = 0.85

Which model is better and why might you still choose B?

Answer:
A has better AUC but might choose B if:
1. B is much faster (real-time requirements)
2. B is simpler (Occam's razor)
3. B is more interpretable
4. B calibrates better at your threshold
5. B performs better on specific error type
```

**Exercise 2: When Accuracy Lies**
```
Dataset: 950 negative, 50 positive
Model predicts all negative
Accuracy = 95%

Why is this bad? What metric to use instead?

Answer:
95% accuracy but 0% recall on positives!
The model learned nothing.

Better metrics:
- F1-score (balances precision/recall)
- PR-AUC (focuses on positive class)
- Balanced accuracy
```

---

## Practical Scenarios

### Real-World Problems

**Scenario 1: Model Deployment**
```
Your model works great in development (98% accuracy)
but poorly in production (70% accuracy).

What could cause this and how to investigate?

Answer:
Causes:
1. Distribution shift (production data differs)
2. Data leakage in training
3. Preprocessing differences
4. Feature computation bugs

Investigation:
1. Compare feature distributions
2. Check data pipeline consistency
3. Sample production data for testing
4. Look for temporal drift
```

**Scenario 2: Limited Data**
```
You have only 500 labeled images for 10-class classification.
How would you approach this?

Answer:
1. Use pretrained model (transfer learning)
2. Freeze most layers, fine-tune last few
3. Heavy data augmentation
4. Consider few-shot learning approaches
5. Use simpler model (less parameters)
6. Cross-validation (no separate test set)
7. Self-supervised pretraining if unlabeled data available
```

**Scenario 3: Slow Training**
```
Training takes 3 days per experiment.
How can you speed up iteration?

Answer:
1. Use smaller subset for initial experiments
2. Reduce model size during prototyping
3. Use learning rate finder (fewer epochs)
4. Enable mixed precision (FP16)
5. Use gradient accumulation (smaller batches)
6. Profile and fix bottlenecks
7. Use faster data loading (num_workers, pin_memory)
```

---

## Answer Key Summary

### Key Formulas to Remember

```
# Metrics
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2 × (Precision × Recall) / (Precision + Recall)
Accuracy = (TP + TN) / (TP + TN + FP + FN)

# Neural Networks
Output = Activation(Wx + b)
Conv output size = (input + 2×padding - kernel) / stride + 1
Parameters (Dense) = input_dim × output_dim + output_dim
Parameters (Conv) = kernel_h × kernel_w × in_channels × out_channels + out_channels
```

---

## See Also

### Prerequisites
- [../../ml-fundamentals/reference/classification_basics.md](../../ml-fundamentals/reference/classification_basics.md) - Foundation concepts needed to solve classification exercises
- [../../ml-fundamentals/reference/regression_models.md](../../ml-fundamentals/reference/regression_models.md) - Regression fundamentals required for supervised learning exercises

### Related Concepts
- [./concept_explanations.md](./concept_explanations.md) - Detailed concept explanations for topics covered in exercises
- [./common_misconceptions.md](./common_misconceptions.md) - Common mistakes to avoid when solving exercises
- [./visual_analogies.md](./visual_analogies.md) - Visual learning aids to reinforce exercise concepts
- [../../ml-fundamentals/reference/model_evaluation.md](../../ml-fundamentals/reference/model_evaluation.md) - Evaluation metrics formulas and theory for metrics questions

### Advanced Topics
- [../../pytorch-mastery/reference/code_templates.md](../../pytorch-mastery/reference/code_templates.md) - Ready-to-use templates for implementing exercise solutions
- [../../deep-learning-core/reference/training_fundamentals.md](../../deep-learning-core/reference/training_fundamentals.md) - Deeper training theory for debugging exercises
- [../../cnn-vision/reference/mnist_patterns.md](../../cnn-vision/reference/mnist_patterns.md) - Practical CNN patterns for image classification exercises
