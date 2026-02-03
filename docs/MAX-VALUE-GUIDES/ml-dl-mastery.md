# ML/DL Skills - Mastery Guide

> How to get maximum value from ml-dl-skills (17 sub-skills)

## Understanding the System

ML/DL Skills is a **routing system** with 17 specialized sub-skills. Ask any ML/DL question and it routes to the right expertise.

## The 17 Sub-Skills Map

### Quick Navigation

| If you need... | Use this sub-skill |
|----------------|-------------------|
| Basic ML (regression, classification) | ml-fundamentals |
| Ensembles, clustering, PCA | ml-advanced |
| Training loops, loss functions | deep-learning-core |
| PyTorch tensors, GPU | pytorch-mastery |
| TF-IDF, Word2Vec | nlp-classical |
| Transformers, BERT | transformers-llm |
| RAG, vector stores | rag-retrieval |
| APIs, PDF parsing | data-pipeline |
| CNNs, image models | cnn-vision |
| RNN, LSTM, time series | sequence-models |
| LoRA, QLoRA, PEFT | fine-tuning-peft |
| GANs, diffusion | generative-models |
| Q-learning, PPO | reinforcement-learning |
| MLflow, W&B | mlops-experiment |
| SHAP, Grad-CAM | model-interpretability |
| Route any topic | ml-knowledge-index |
| Explanations | ml-teaching-assistant |

## Task Skills (Slash Commands)

### /debug-training

For training issues:
```
/debug-training "loss is NaN after 10 epochs"
```

4-phase debugging:
1. Error pattern recognition
2. Common cause check
3. Data/model inspection
4. Solution implementation

### /explain-concept

For understanding:
```
/explain-concept "attention mechanism"
```

8-step explanation:
1. One-line summary
2. Intuitive analogy
3. Visual diagram (ASCII)
4. Mathematical formulation
5. Code example
6. Common variations
7. Pitfalls to avoid
8. Related concepts

### /find-dataset

For data sourcing:
```
/find-dataset "sentiment analysis"
```

Searches:
- Public repositories (Kaggle, HuggingFace, UCI)
- Academic datasets
- Synthetic generation options
- Augmentation strategies

## Pro Tips

### 1. Be Specific About Your Stack

```
# Vague
"How do I train a model?"

# Specific (better routing)
"How do I train a PyTorch transformer for text classification?"
```

Routes to: pytorch-mastery + transformers-llm

### 2. Use Hebrew When Helpful

The system supports Hebrew explanations:
```
"הסבר לי מה זה backpropagation"
```

Gets Hebrew explanation with diagrams.

### 3. Ask for Code Examples

Every sub-skill has production-ready patterns:
```
"Show me the complete training loop for image classification"
```

Gets full, runnable code.

### 4. Check Common Mistakes

Each sub-skill documents anti-patterns:
```
"What mistakes should I avoid when using BCELoss?"
```

Gets: Use `BCEWithLogitsLoss` instead (numerically stable).

## Learning Paths

### Path 1: ML Beginner
```
1. ml-fundamentals → Regression, Classification
2. ml-advanced → Ensembles, Clustering
3. deep-learning-core → Neural network basics
4. pytorch-mastery → PyTorch fundamentals
```

### Path 2: NLP Focus
```
1. nlp-classical → TF-IDF, Word2Vec basics
2. transformers-llm → BERT, modern transformers
3. rag-retrieval → RAG systems
4. fine-tuning-peft → Efficient fine-tuning
```

### Path 3: Computer Vision
```
1. cnn-vision → CNN architectures
2. deep-learning-core → Training techniques
3. model-interpretability → Grad-CAM visualization
4. generative-models → GANs, diffusion
```

### Path 4: Production ML
```
1. mlops-experiment → MLflow, W&B
2. model-interpretability → SHAP, explainability
3. data-pipeline → Data processing at scale
4. fine-tuning-peft → Efficient deployment
```

## Common Workflows

### Workflow 1: Image Classifier
```
1. cnn-vision → Select architecture (ResNet, EfficientNet)
2. pytorch-mastery → Set up DataLoader
3. deep-learning-core → Configure training loop
4. mlops-experiment → Track with MLflow
5. model-interpretability → Analyze with Grad-CAM
```

### Workflow 2: RAG System
```
1. data-pipeline → Parse PDFs, chunk text
2. rag-retrieval → Set up vector store (FAISS/ChromaDB)
3. transformers-llm → Select embedding model
4. data-pipeline → Implement retrieval + generation
```

### Workflow 3: Fine-tune LLM
```
1. transformers-llm → Select base model
2. fine-tuning-peft → Choose method (LoRA vs QLoRA)
3. mlops-experiment → Track training
4. model-interpretability → Evaluate quality
```

## Integration with GSD

When PROJECT.md contains ML keywords:
1. GSD auto-loads relevant sub-skills
2. `/debug-training` available during execute
3. ML-specific verification checklist
4. Domain patterns in planning

## Quick Debugging Guide

| Symptom | Likely Sub-skill | First Check |
|---------|------------------|-------------|
| Loss is NaN | deep-learning-core | Learning rate too high |
| OOM errors | pytorch-mastery | Batch size, gradient accumulation |
| Model not learning | ml-fundamentals | Data leakage, wrong metric |
| Slow training | pytorch-mastery | GPU utilization, DataLoader |
| Poor accuracy | model-interpretability | Feature importance, data quality |
| Overfitting | ml-fundamentals | Regularization, data augmentation |

## Reference Documents

Each sub-skill has 4-7 reference files covering:
- Quick patterns
- Detailed explanations
- Code templates
- Common mistakes
- Debugging guides

Total: 78 reference documents
