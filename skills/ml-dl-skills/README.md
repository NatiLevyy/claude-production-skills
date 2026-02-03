# ML/DL Skills

> Expert ML/DL teaching assistant with 17 specialized sub-skills

[![Version](https://img.shields.io/badge/version-1.0.0-blue)]()
[![Sub-skills](https://img.shields.io/badge/sub--skills-17-green)]()
[![Languages](https://img.shields.io/badge/languages-EN%20%7C%20HE-orange)]()

## Overview

A comprehensive ML/DL expertise system designed for the Hebrew University AI Engineering course. Routes to 17 specialized sub-skills covering the entire ML/DL spectrum.

## Sub-Skills

### Foundation (4 skills)
| Skill | Topics |
|-------|--------|
| **ml-fundamentals** | Regression, Classification, Evaluation, Feature Engineering |
| **ml-advanced** | Ensembles, Clustering, PCA, Recommender Systems |
| **deep-learning-core** | Training Loop, Loss Functions, Backpropagation, Optimizers |
| **pytorch-mastery** | Tensors, DataLoader, GPU Memory, Training Patterns |

### NLP & Language (4 skills)
| Skill | Topics |
|-------|--------|
| **nlp-classical** | TF-IDF, Word2Vec, Topic Modeling, Text Similarity |
| **transformers-llm** | Transformer Architecture, BERT, HuggingFace, Prompt Engineering |
| **rag-retrieval** | RAG Architectures, Embeddings, FAISS, ChromaDB, Hybrid Search |
| **data-pipeline** | LLM APIs, PDF Parsing, Chunking, Function Calling |

### Vision & Sequences (2 skills)
| Skill | Topics |
|-------|--------|
| **cnn-vision** | CNN Architectures, Transfer Learning, Image Preprocessing |
| **sequence-models** | RNN, LSTM/GRU, Time Series, Text Generation |

### Advanced Deep Learning (3 skills)
| Skill | Topics |
|-------|--------|
| **fine-tuning-peft** | LoRA, QLoRA, PEFT, Quantization, DPO/RLHF |
| **generative-models** | GANs, VAEs, Diffusion Models, Stable Diffusion |
| **reinforcement-learning** | Q-Learning, DQN, PPO, Actor-Critic |

### Operations & Understanding (2 skills)
| Skill | Topics |
|-------|--------|
| **mlops-experiment** | MLflow, W&B, TensorBoard, Optuna, Model Registry |
| **model-interpretability** | SHAP, LIME, Grad-CAM, Feature Importance |

### Meta Skills (2 skills)
| Skill | Topics |
|-------|--------|
| **ml-knowledge-index** | A-Z topic index, routes to correct sub-skill |
| **ml-teaching-assistant** | Explanations, Analogies, ASCII Diagrams |

## Quick Start

The skill routes automatically based on your question:

```bash
# Ask about any ML/DL topic
"How do I implement a CNN for image classification?"
→ Routes to: cnn-vision

"My PyTorch model is running out of memory"
→ Routes to: pytorch-mastery

"Explain transformers to me"
→ Routes to: transformers-llm + ml-teaching-assistant
```

## Task Skills

Special slash commands for common tasks:

```bash
# Debug training issues
/debug-training "loss is NaN after 10 epochs"

# Get concept explanations
/explain-concept "attention mechanism"

# Find datasets
/find-dataset "sentiment analysis"
```

## Features

- **Automatic Routing**: Questions routed to relevant sub-skills
- **Hebrew Support**: Explanations in Hebrew when requested
- **ASCII Diagrams**: Visual explanations for complex concepts
- **Code Examples**: Production-ready patterns
- **Common Mistakes**: Anti-patterns to avoid
- **Cross-References**: Links between related sub-skills

## Integration

### With gsd-orchestration
ML/DL keywords in PROJECT.md trigger automatic skill loading during `gsd discuss`.

### With agent-architect
When building ML/DL agents, these patterns are suggested in Phase 2.

## Documentation

Each sub-skill has:
- `SKILL.md` - Main documentation
- `reference/` - Detailed reference files (4-7 per skill)

Total: ~78 reference documents covering the entire ML/DL curriculum.

## Requirements

- Claude Code CLI
- Python 3.8+ (for code examples)
- PyTorch 2.0+ (recommended)

## License

MIT
