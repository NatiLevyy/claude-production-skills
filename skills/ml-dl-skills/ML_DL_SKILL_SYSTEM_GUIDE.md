# ML/DL Skill System - Complete Guide

## Hebrew University AI Engineering Course

---

## 1. System Overview

This is a comprehensive ML/DL teaching skill system for Claude Code, built for the Hebrew University AI Engineering course. It contains **17 specialized sub-skills** with **77 reference files** covering the entire ML/DL curriculum.

### Architecture

```
User asks ML/DL question
        │
        ▼
┌──────────────────────┐
│  ml-dl-expert        │  Root skill - activates on ANY ML/DL keyword
│  (SKILL.md)          │  Routes to the right sub-skill
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Sub-Skill SKILL.md  │  Quick Start code + Core Patterns + Common Mistakes
│  (< 500 lines)       │  Loads only when topic matches
└──────────┬───────────┘
           │ (if more depth needed)
           ▼
┌──────────────────────┐
│  reference/*.md      │  4-6 detailed files per sub-skill
│  (unlimited length)  │  Loaded on demand
└──────────────────────┘
```

### How Routing Works

1. Each sub-skill has a `description` field with activation keywords
2. When user asks a question, Claude matches keywords to the right sub-skill
3. Claude loads the SKILL.md (level 2) for patterns and code examples
4. If more depth is needed, Claude loads specific reference files (level 3)

---

## 2. All 17 Sub-Skills

### Foundation Skills (Start Here)

| # | Skill | Topics | Reference Files |
|---|-------|--------|-----------------|
| 1 | **ml-fundamentals** | Regression, Classification, Evaluation, Feature Engineering | 4 |
| 2 | **ml-advanced** | Ensembles, Clustering, PCA, Recommender Systems | 5 |
| 3 | **deep-learning-core** | Training Loop, Loss, Optimizer, Backprop, Autoencoders | 6 |
| 4 | **pytorch-mastery** | Tensors, DataLoader, GPU, Debugging, Environment Setup | 6 |

### NLP & Language Skills

| # | Skill | Topics | Reference Files |
|---|-------|--------|-----------------|
| 5 | **nlp-classical** | TF-IDF, Word2Vec, Topic Modeling, Text Similarity | 5 |
| 6 | **transformers-llm** | Transformers, BERT, HuggingFace, LLMs, Prompt Engineering | 5 |
| 7 | **rag-retrieval** | RAG, Embeddings, Vector Stores, Semantic Search | 6 |
| 8 | **data-pipeline** | LLM APIs, PDF Parsing, Chunking, Function Calling | 6 |

### Computer Vision & Sequences

| # | Skill | Topics | Reference Files |
|---|-------|--------|-----------------|
| 9 | **cnn-vision** | CNNs, Transfer Learning, Multi-modal, Image Captioning | 6 |
| 10 | **sequence-models** | RNN, LSTM, Time Series, Text Generation | 4 |

### Advanced Deep Learning

| # | Skill | Topics | Reference Files |
|---|-------|--------|-----------------|
| 11 | **fine-tuning-peft** | LoRA, QLoRA, Quantization, DPO/RLHF, SFTTrainer | 4 |
| 12 | **generative-models** | GANs, VAEs, Diffusion Models, Stable Diffusion | 4 |
| 13 | **reinforcement-learning** | Q-Learning, DQN, PPO, Gymnasium, Stable-Baselines3 | 4 |

### Operations & Understanding

| # | Skill | Topics | Reference Files |
|---|-------|--------|-----------------|
| 14 | **mlops-experiment** | MLflow, W&B, TensorBoard, Optuna, Model Registry | 4 |
| 15 | **model-interpretability** | SHAP, LIME, Grad-CAM, Feature Importance, Error Analysis | 4 |

### Meta Skills

| # | Skill | Topics | Reference Files |
|---|-------|--------|-----------------|
| 16 | **ml-knowledge-index** | Router skill - maps ANY question to the right sub-skill | 1 |
| 17 | **ml-teaching-assistant** | Concept Explanations, Analogies, Diagrams, Anti-patterns | 4 |

---

## 3. Learning Paths

### For Complete Beginners
```
ml-fundamentals → ml-advanced → deep-learning-core → pytorch-mastery
"What is ML?"    "Advanced"    "Neural networks"     "Code it!"
```

### Deep Learning Track
```
deep-learning-core → pytorch-mastery → cnn-vision OR sequence-models
"Theory"            "Implementation"   "Images"        "Text/Time"
```

### NLP Track
```
nlp-classical → transformers-llm → rag-retrieval
"TF-IDF"       "BERT, GPT"        "RAG systems"
```

### LLM Engineering Track
```
transformers-llm → fine-tuning-peft → mlops-experiment
"Understand LLMs"  "Fine-tune them"   "Track & deploy"
```

### Generative AI Track
```
deep-learning-core → generative-models → fine-tuning-peft
"Foundations"        "GAN/VAE/Diffusion"  "Fine-tune SD"
```

### Reinforcement Learning Track
```
deep-learning-core → reinforcement-learning
"Neural networks"    "RL agents"
```

### Production ML Track
```
mlops-experiment → model-interpretability → fine-tuning-peft
"Track experiments"  "Explain predictions"   "Optimize for deploy"
```

---

## 4. File Structure

```
ml-dl-skills/                              # Root directory
├── SKILL.md                               # Root router (17 sub-skills)
├── MIGRATION_AUDIT.md                     # Migration audit report
├── ML_DL_SKILL_SYSTEM_GUIDE.md            # This file
│
├── ml-knowledge-index/                    # Router skill
│   ├── SKILL.md
│   └── reference/full_topic_index.md      # Complete A-Z topic index
│
├── ml-fundamentals/                       # 4 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── regression_models.md
│       ├── classification_basics.md
│       ├── model_evaluation.md
│       └── feature_engineering.md
│
├── ml-advanced/                           # 5 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── ensemble_methods.md
│       ├── clustering_algorithms.md
│       ├── dimensionality_reduction.md
│       ├── geospatial_analysis.md
│       └── recommender_systems.md
│
├── deep-learning-core/                    # 6 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── training_fundamentals.md
│       ├── loss_functions.md
│       ├── optimization.md
│       ├── regularization.md
│       ├── classification_nn.md
│       └── autoencoders.md
│
├── pytorch-mastery/                       # 6 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── tensors_operations.md
│       ├── training_patterns.md
│       ├── memory_management.md
│       ├── code_templates.md
│       ├── debugging_tips.md
│       └── environment_setup.md
│
├── nlp-classical/                         # 5 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── text_preprocessing.md
│       ├── text_vectorization.md
│       ├── word_embeddings.md
│       ├── topic_modeling.md
│       └── text_similarity.md
│
├── transformers-llm/                      # 5 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── transformer_architecture.md
│       ├── bert_fundamentals.md
│       ├── huggingface_guide.md
│       ├── prompt_engineering.md
│       └── llm_ecosystem.md
│
├── cnn-vision/                            # 6 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── convolution_basics.md
│       ├── cnn_architectures.md
│       ├── image_preprocessing.md
│       ├── mnist_patterns.md
│       ├── transfer_learning.md
│       └── multimodal_captioning.md
│
├── sequence-models/                       # 4 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── rnn_fundamentals.md
│       ├── lstm_gru.md
│       ├── text_generation.md
│       └── sequence_classification.md
│
├── rag-retrieval/                         # 6 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── embeddings_guide.md
│       ├── rag_architectures.md
│       ├── rag_evaluation.md
│       ├── hybrid_search.md
│       ├── rag_memory.md
│       └── vector_stores.md
│
├── data-pipeline/                         # 7 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── llm_api_setup.md
│       ├── pdf_extraction.md
│       ├── chunking_strategies.md
│       ├── function_calling.md
│       ├── structured_output.md
│       ├── data_foundations.md
│       └── data_sourcing.md
│
├── fine-tuning-peft/                      # 4 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── lora_qlora.md
│       ├── quantization_methods.md
│       ├── dataset_preparation.md
│       └── training_recipes.md
│
├── mlops-experiment/                      # 4 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── experiment_tracking.md
│       ├── hyperparameter_tuning.md
│       ├── model_registry.md
│       └── tensorboard_guide.md
│
├── model-interpretability/                # 4 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── shap_explainability.md
│       ├── feature_importance.md
│       ├── model_debugging.md
│       └── visualization_tools.md
│
├── reinforcement-learning/                # 4 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── rl_fundamentals.md
│       ├── q_learning_dqn.md
│       ├── policy_gradient.md
│       └── gym_environments.md
│
├── generative-models/                     # 4 reference files
│   ├── SKILL.md
│   └── reference/
│       ├── gan_fundamentals.md
│       ├── vae_architecture.md
│       ├── diffusion_models.md
│       └── image_generation.md
│
└── ml-teaching-assistant/                 # 4 reference files
    ├── SKILL.md
    └── reference/
        ├── concept_explanations.md
        ├── visual_analogies.md
        ├── common_misconceptions.md
        └── practice_exercises.md
```

**Totals: 17 SKILL.md files + 78 reference files + 1 audit + 1 guide = 97 files**

---

## 5. Each SKILL.md Contains

Every sub-skill SKILL.md follows a consistent structure:

```
---
name: skill-name
description: >
  Activation keywords and topic description.
  USE WHEN user asks about 'keyword1', 'keyword2', ...
---

# Title - Hebrew subtitle

## Quick Start (working code example)
## When This Skill Activates (use cases)
## Core Patterns (5-7 numbered patterns with code)
## Reference Navigation (links to reference/*.md files)
## Common Mistakes to Avoid (with WRONG/CORRECT examples)
## Teaching Mode (intuitive explanations with ASCII diagrams)
## Cross-References (links to related sub-skills)
```

---

## 6. Cross-Referencing System

Every reference file ends with a **See Also / Cross-References** section linking to:
- **Prerequisites**: Skills you should know first
- **Related Concepts**: Skills covering adjacent topics
- **Within This Skill**: Other reference files in the same sub-skill

This creates a knowledge graph where any entry point leads to all related content.

---

## 7. Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| SKILL.md < 500 lines | Fast loading, stays within context budget |
| YAML frontmatter with keywords | Enables auto-routing by Claude Code |
| 4-6 reference files per skill | Deep content without bloating SKILL.md |
| Hebrew subtitles in every skill | Bilingual support for Hebrew University |
| Cross-references in every file | Knowledge graph navigation |
| Common Mistakes section | Prevents known anti-patterns |
| Teaching Mode section | Intuitive explanations for beginners |
| Quick Start with working code | Immediate practical value |

---

## 8. Active Components (Beyond Reference Data)

### Rules (Always-On Guardrails)
- [x] `.claude/rules/ml-best-practices.md` - Critical anti-patterns always enforced on all .py files:
  - Never fit scaler before split (data leakage)
  - Always use BCEWithLogitsLoss
  - Always model.eval() + no_grad() for inference
  - Always set random seeds
  - 5-Step ML workflow enforcement

### Agents (Specialized Workers)
- [x] `.claude/agents/ml-debugger.md` - Read-only ML debugging specialist
  - Has Read, Grep, Glob tools (no Write/Edit)
  - Pre-loaded skills: pytorch-mastery, deep-learning-core, model-interpretability
  - Systematic 4-phase debugging: Identify → Locate → Diagnose → Recommend

### Task Skills (Slash Commands)
- [x] `/debug-training` - Invokes ml-debugger agent in forked context for systematic training debugging
- [x] `/explain-concept` - Explains any ML concept with analogy, ASCII diagram, code, Hebrew translation
- [x] `/find-dataset` - Finds or creates data: public datasets, synthetic generation, augmentation, zero-shot approaches

### Data Sourcing (Integrated into Workflow)
- [x] `data-pipeline/reference/data_sourcing.md` - 1600+ line comprehensive guide:
  - Public dataset repositories (Kaggle, HuggingFace, Papers With Code, UCI, etc.)
  - Synthetic data generation (Faker, SDV/CTGAN, LLM bootstrap)
  - Data augmentation (Albumentations, nlpaug, SMOTE)
  - Web scraping ethics and tools
  - Data quality assessment
  - Minimum dataset size guidelines
  - Task-specific data source mapping
  - "No Data" problem solutions (zero-shot, few-shot, transfer learning, active learning)

---

## 9. Claude Code Compliance

All skills comply with the official Claude Code Skill Guide:

| Requirement | Status |
|-------------|--------|
| SKILL.md < 500 lines | All 17 SKILL.md files verified |
| YAML frontmatter between `---` | All files have proper frontmatter |
| `name` field: lowercase, hyphens, max 64 chars | Compliant |
| `description` field with activation keywords | All skills have USE WHEN keywords |
| Reference files in skill directory | 78 reference files across 17 skills |
| Cross-references in all files | All 78 reference files have See Also sections |
| `disable-model-invocation` for manual skills | `/debug-training` uses it |
| `context: fork` for subagent skills | `/debug-training` uses forked ml-debugger |
| `allowed-tools` for restricted access | ml-debugger agent restricts to Read/Grep/Glob |
| Context budget: 15,000 chars for descriptions | Descriptions optimized for routing |

---

## 10. Enhancement Roadmap (Future)

### Phase 1: More Task Skills
- [ ] `/build-classifier` - Step-by-step classifier building workflow
- [ ] `/setup-rag` - RAG system setup with checklist
- [ ] `/review-ml-code` - ML code review against best practices

### Phase 2: Hooks & Automation
- [ ] Stop hook - Quality gate ensuring complete ML answers
- [ ] UserPromptSubmit hook - Smart routing to sub-skills
- [ ] PreToolUse hook - Validate ML code before writing

### Phase 3: Scripts & MCP
- [ ] Bundled visualization scripts (architecture diagrams, training curves)
- [ ] HuggingFace MCP server integration
- [ ] Code execution sandbox for safe experimentation

### Phase 4: Continuous Learning
- [ ] Claudeception pattern - Auto-extract skills from usage patterns
- [ ] Student progress tracking
