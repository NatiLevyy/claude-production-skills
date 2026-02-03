# LLM API Setup Guide

> **Source**: Hebrew University AI Engineering Course - Lecture 2
> **Topic**: LLM API configuration and provider comparison
> **Instructor**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [Learning Objectives](#learning-objectives)
2. [API Providers Setup](#api-providers-setup)
3. [Model Selection Guide](#model-selection-guide)
4. [Basic Chat Completions](#basic-chat-completions)
5. [LiteLLM - Unified API](#litellm---unified-api)
6. [Quick Reference Card](#quick-reference-card)

---

## Learning Objectives

<!-- Hebrew: Learning objectives from the lecture -->
<!-- מטרות הלקצ'ר: -->
- **Use LLMs to extract & structure data** - שימוש ב-LLMs לחילוץ ומיבנון דאטה
- **Call external functions/tools from an LLM** - קריאה לפונקציות חיצוניות מ-LLM
- **Produce & validate structured output** (JSON, YAML, Markdown)
- **Compare OpenAI API, Gemini, Ollama** - השוואה בין ספקים

### Prerequisites
```
- Python >= 3.8
- pip packages installed
- API keys ready (OpenAI, Gemini, Ollama)
- Colab/GitHub access
```

---

## API Providers Setup

### Authentication & Environment Variables

<!-- Hebrew: Golden rule - never store API keys in code! -->
**כלל זהב: לעולם אל תשמור API keys בקוד!**

```bash
# Store keys in environment variables
export OPENAI_API_KEY="your-openai-key"
export GEMINI_API_KEY="your-gemini-key"
```

#### Option 1: .env file with python-dotenv
```python
# .env file
OPENAI_API_KEY=your-openai-key
GEMINI_API_KEY=your-gemini-key

# Python code
from dotenv import load_dotenv
load_dotenv()
```

#### Option 2: Secret Manager (Production)
- **AWS Secrets Manager**
- **Azure Key Vault**
- **GCP Secret Manager**
- Fetch at runtime rather than committing to code

#### Verifying Environment Variables
```python
import os
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY not set!"
assert os.getenv("GEMINI_API_KEY"), "GEMINI_API_KEY not set!"
```

### Installation

```bash
# Install LLM APIs
pip install openai
pip install google-generativeai  # For Gemini
pip install ollama

# Verify versions
import openai, google.generativeai as genai
print("OpenAI version:", openai.__version__)          # e.g., 1.79.0
print("Google GenerativeAI version:", genai.__version__)  # e.g., 0.8.5

import importlib.metadata
print("Ollama version:", importlib.metadata.version("ollama"))  # e.g., 0.4.8
```

### OpenAI Setup
- **Setup account**: https://platform.openai.com/docs/overview
- Navigate to: Settings -> API Keys -> Create new key
- Store in environment variable

### Gemini Setup
- **Setup Google Cloud account**: https://console.cloud.google.com/
- Enable "Generative Language API"
- Create credentials -> API Key

### Ollama Setup (Local)
- **Download**: https://ollama.com/download
- **GitHub**: https://github.com/ollama/ollama
- **Python client**: https://github.com/ollama/ollama-python
- Available for Windows/Mac/Linux
- Runs models locally - no API key needed!

---

## Model Selection Guide

### Choosing The Right Model

**Core Principle:** LLMs vary in capabilities, performance, and deployment options. Choose based on your use case, latency needs, privacy requirements, and cost tolerance.

### Selection Criteria Table

| Criteria | When It Matters | Recommended Models |
|----------|-----------------|-------------------|
| **Multimodal & Input Types** | Need to process images, videos, or PDFs | Gemini 2.5 Pro, GPT-4o, Claude Opus 4 |
| **Speed vs. Cost** | Real-time apps or budget-sensitive high-volume usage | Gemini Flash, Claude Sonnet 4, GPT-4o Mini, DeepSeek V3 (~20x cheaper) |
| **Structured Output & Tools** | API calls, JSON, or function calling / integration | GPT-4o, Claude Sonnet 4, Gemini Pro (robust tool support) |
| **Local Deployment & Privacy** | Offline, self-hosted, or private environments | Llama 4, DeepSeek V3, Qwen 2.5 (open-source models) |
| **Advanced Reasoning** | Coding, math, or domain-specific language tasks | Claude Opus 4, Claude Sonnet 4, GPT-4o, Gemini Pro (Claude leads in code/math) |
| **Long Context Understanding** | Processing long documents, books, research | Gemini Pro (2M tokens), Claude Sonnet (200K), GPT-4o (128K) |

### Goal-Strategy Matrix

| Goal | Strategy |
|------|----------|
| **Minimize cost** | Use smaller, faster models for tasks like classification and extraction |
| **Maximize speed** | Prefer Flash models (e.g., Gemini Flash, Claude Sonnet 4) or local inference |
| **Maximize accuracy** | Apply re-ranking and use domain-specialized models (e.g., GPT-4o, Claude Opus) |
| **Combine strengths** | Use multiple models: e.g., GPT-4o for structured output, MiniLM for retrieval |

### Core Guidelines

1. **Start with your goals and constraints** - not the biggest model
2. **Evaluate models using real-world tasks** and standard metrics:
   - Recall@k
   - MRR (Mean Reciprocal Rank)
   - Latency
3. **Compare providers easily** with tools like: LiteLLM, LangChain, PromptLayer
4. **Balance performance, cost, and complexity**
5. **Choose the simplest model that meets your needs** - and optimize from there

---

## Basic Chat Completions

### OpenAI Chat Completions

```python
from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Why is the sky blue?"}
]

response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=messages
)

print(response.choices[0].message.content.strip())
```

**Output:**
> The sky appears blue because of the way sunlight interacts with Earth's atmosphere. When sunlight reaches the Earth's atmosphere, it is scattered in all directions by the gases and particles in the air. Blue light is scattered more than other colors because it travels in shorter, smaller waves. This is known as Rayleigh scattering.

### Gemini Chat Completions

```python
import os
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("models/gemini-2.0-flash")
chat = model.start_chat()
response = chat.send_message("Why is the sky blue?")

print(response.text)
```

**Output includes:**
- **Rayleigh scattering** explanation
- Bullet points about sunlight colors
- Why blue not violet (less violet in sunlight, eye sensitivity)

### Ollama Chat Completions (Local)

```python
from ollama import chat

response = chat(
    model="llama3.2",  # or gemma3:1b
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Why is the sky blue?"}
    ]
)

print(response['message']['content'])
```

### Listing Available Models

#### OpenAI Models
```python
from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
models = client.models.list()

print('OpenAI Models:')
for m in models:
    print(m.id)

# Example output:
# gpt-4o-realtime-preview-2024-12-17
# gpt-4-1106-preview
# dall-e-3
# text-embedding-3-small
# o3-2025-04-16
# ...
```

#### Gemini Models
```python
import os
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
models = genai.list_models()

for m in models:
    print(f"- {m.name} ({getattr(m, 'description', 'no description')})")

# Example output:
# - models/embedding-gecko-001
# - models/gemini-1.5-pro-latest (supports up to 2 million tokens)
# - models/gemini-2.0-flash
# ...
```

#### Ollama Models (Local)
```python
from ollama import list as list_models

models_dict = dict(list_models())
models = models_dict["models"]

print("Installed Ollama models:")
for m in models:
    print("-", m.model)

# Example output:
# - llama3.2:latest
# - gemma3:1b
```

**Browse more models:** https://ollama.com/library

---

## LiteLLM - Unified API

### What is LiteLLM?

**LiteLLM** is an open-source drop-in replacement for OpenAI's Python SDK that routes requests to OpenAI, Azure, Anthropic, Gemini, Mistral, Ollama, and more.

### Why Use LiteLLM?

1. **Switch between models/providers easily** - same code, different backend
2. **Monitor usage and cost per call**
3. **Built-in support for logging, rate limiting, caching**

### Installation & Basic Usage

```bash
pip install litellm
```

```python
from litellm import completion

# Same interface for any provider!
response = completion(model="gpt-3.5-turbo", messages=[...])
```

### Multi-Provider Example

```python
import os
from litellm import completion

assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY not set!"
assert os.getenv("GEMINI_API_KEY"), "GEMINI_API_KEY not set!"

# Use OpenAI model
response_openai = completion(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the benefit of using LiteLLM?"}
    ],
    api_key=os.getenv("OPENAI_API_KEY"),
)

# Use Gemini model (same interface!)
response_gemini = completion(
    model="gemini/gemini-1.5-pro",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain LiteLLM in one sentence."}
    ],
    api_key=os.getenv("GEMINI_API_KEY")
)

print("OpenAI Response:", response_openai['choices'][0]['message']['content'])
print("Gemini Response:", response_gemini['choices'][0]['message']['content'])
```

**OpenAI Response:**
> LiteLLM is a software tool designed to help manage software licenses...

**Gemini Response:**
> LiteLLM is a Python library that simplifies the process of interacting with and managing various large language models (LLMs) through a unified, streamlined interface.

### Resources
- **Website**: https://www.litellm.ai/
- **Docs**: https://docs.litellm.ai/

---

## Quick Reference Card

### API Setup Checklist

```bash
# 1. Set environment variables
export OPENAI_API_KEY="sk-..."
export GEMINI_API_KEY="..."

# 2. Install packages
pip install openai google-generativeai ollama litellm

# 3. Verify setup
python -c "import os; assert os.getenv('OPENAI_API_KEY')"
```

### Model Selection Quick Guide

```
+-------------------------------------------------------------+
|                    WHEN TO USE WHAT                         |
+-------------------------------------------------------------+
| Cheap & Fast   -> GPT-4o Mini, Gemini Flash, DeepSeek       |
| Best Quality   -> GPT-4o, Claude Opus 4, Gemini Pro         |
| Privacy/Local  -> Ollama + Llama/Qwen/DeepSeek              |
| Long Documents -> Gemini (2M), Claude (200K), GPT (128K)    |
| Coding Tasks   -> Claude Sonnet/Opus (leads benchmarks)     |
| Structured JSON-> GPT-4o, Claude Sonnet (tool support)      |
+-------------------------------------------------------------+
```

### LiteLLM Provider Syntax

```python
# OpenAI
completion(model="gpt-3.5-turbo", ...)

# Gemini
completion(model="gemini/gemini-1.5-pro", ...)

# Anthropic
completion(model="claude-3-opus-20240229", ...)

# Ollama (local)
completion(model="ollama/llama3.2", ...)
```

---

## Related Files

- `pdf_extraction.md` - PDF parsing with pdfplumber, PyMuPDF, OCR
- `chunking_strategies.md` - Document chunking for LLMs
- `function_calling.md` - Function calling and tools
- `structured_output.md` - Pydantic validation and JSON output

---

## See Also

### Prerequisites
- [Data Foundations](data_foundations.md) - Python basics, environment setup, and data handling fundamentals needed before working with LLM APIs

### Related Concepts
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - Understanding the landscape of LLMs, including local vs cloud deployment
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Using Transformers library for local model inference as alternative to APIs
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Optimizing prompts for better API responses
- [Function Calling](function_calling.md) - Extending LLM APIs with tool use capabilities

### Advanced Topics
- [Structured Output](structured_output.md) - Validating and parsing LLM responses with Pydantic
- [RAG Architectures](../../rag-retrieval/reference/rag_architectures.md) - Building retrieval-augmented generation systems on top of LLM APIs
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU considerations when running local models via Ollama

---

## Changelog

- **2026-01**: Initial version from Hebrew University AI Engineering Lecture 2
