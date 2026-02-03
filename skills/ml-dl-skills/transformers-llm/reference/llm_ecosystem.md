# LLM Ecosystem Reference

> Complete guide to the Large Language Model landscape.

## Table of Contents
1. [LLM Overview](#llm-overview)
2. [Model Families](#model-families)
3. [Model Selection](#model-selection)
4. [API Usage](#api-usage)
5. [Local Deployment](#local-deployment)
6. [Fine-tuning Options](#fine-tuning-options)

---

## LLM Overview

### What are LLMs?

```
Large Language Models:
- Transformer-based models with billions of parameters
- Trained on massive text corpora
- Capable of understanding and generating human-like text
- Can perform diverse tasks without task-specific training

Key Capabilities:
- Text generation
- Question answering
- Summarization
- Translation
- Code generation
- Reasoning
- Following instructions
```

### The LLM Spectrum

```
Model Size Comparison (approximate):

Small (1-7B):
├── Phi-2 (2.7B)
├── Mistral-7B
├── LLaMA-2-7B
└── Gemma-7B

Medium (7-30B):
├── LLaMA-2-13B
├── Mixtral-8x7B
└── Code Llama-34B

Large (30B+):
├── LLaMA-2-70B
├── GPT-4 (est. 1.7T)
├── Claude 3 (unknown)
└── Gemini Ultra (unknown)

Trade-offs:
Larger → Better performance, slower, more expensive
Smaller → Faster, cheaper, can run locally
```

---

## Model Families

### OpenAI GPT Family

```python
from openai import OpenAI

client = OpenAI()

# GPT-4 - Most capable
response = client.chat.completions.create(
    model="gpt-4-turbo-preview",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing."}
    ],
    temperature=0.7,
    max_tokens=500
)

# GPT-3.5 - Fast and affordable
response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "user", "content": "Summarize this text..."}
    ]
)

# Model comparison:
# gpt-4-turbo: Most capable, 128K context, vision
# gpt-4: Very capable, 8K context
# gpt-3.5-turbo: Fast, affordable, 16K context
```

### Anthropic Claude Family

```python
from anthropic import Anthropic

client = Anthropic()

# Claude 3 Opus - Most capable
response = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Analyze this code for bugs."}
    ]
)

# Claude 3 Sonnet - Balanced
response = client.messages.create(
    model="claude-3-sonnet-20240229",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Write a Python function."}
    ]
)

# Claude 3 Haiku - Fast
response = client.messages.create(
    model="claude-3-haiku-20240307",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Quick question..."}
    ]
)

# Claude models:
# claude-3-opus: Highest capability, complex tasks
# claude-3-sonnet: Balanced performance/speed
# claude-3-haiku: Fastest, simple tasks
# All have 200K context window
```

### Meta LLaMA Family

```python
# LLaMA models are open-weight, run locally

from transformers import AutoModelForCausalLM, AutoTokenizer

# LLaMA 2 (open weights, commercial license)
model_name = "meta-llama/Llama-2-7b-chat-hf"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Format for chat
prompt = """<s>[INST] <<SYS>>
You are a helpful assistant.
<</SYS>>

What is machine learning? [/INST]"""

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=200)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)

# LLaMA variants:
# Llama-2-7b, 13b, 70b: Base models
# Llama-2-*-chat: Fine-tuned for dialogue
# Code Llama: Specialized for code
```

### Mistral Family

```python
# Mistral models - high efficiency

from transformers import AutoModelForCausalLM, AutoTokenizer

# Mistral 7B - Outperforms LLaMA 2 13B
model_name = "mistralai/Mistral-7B-Instruct-v0.2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Mixtral 8x7B - Mixture of Experts
# Uses only 2 experts per token (efficient)
model_name = "mistralai/Mixtral-8x7B-Instruct-v0.1"

# Chat format
messages = [
    {"role": "user", "content": "Explain neural networks."}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False)
```

### Google Gemini Family

```python
import google.generativeai as genai

genai.configure(api_key="your-api-key")

# Gemini Pro
model = genai.GenerativeModel('gemini-pro')
response = model.generate_content("Explain recursion.")

# Gemini Pro Vision (multimodal)
model = genai.GenerativeModel('gemini-pro-vision')
response = model.generate_content([
    "What's in this image?",
    image_data
])

# Gemini models:
# gemini-ultra: Most capable
# gemini-pro: Balanced
# gemini-nano: On-device
```

---

## Model Selection

### Decision Matrix

```
Use Case                    | Recommended Model
----------------------------|---------------------------
General assistant           | GPT-4-turbo, Claude 3 Opus
Cost-sensitive              | GPT-3.5-turbo, Claude 3 Haiku
Local/private deployment    | Mistral 7B, LLaMA 2
Code generation            | GPT-4, Code Llama, Claude 3
Long documents (100K+)     | Claude 3, GPT-4-turbo
Multimodal (vision)        | GPT-4V, Gemini Pro Vision
Real-time applications     | GPT-3.5-turbo, Claude 3 Haiku
Research/open weights      | LLaMA 2, Mistral, Falcon
```

### Cost Comparison (Approximate)

```
Model                  | Input $/1M tokens | Output $/1M tokens
-----------------------|-------------------|-------------------
GPT-4-turbo           | $10.00            | $30.00
GPT-4                 | $30.00            | $60.00
GPT-3.5-turbo         | $0.50             | $1.50
Claude 3 Opus         | $15.00            | $75.00
Claude 3 Sonnet       | $3.00             | $15.00
Claude 3 Haiku        | $0.25             | $1.25
Gemini Pro            | Free (limits)     | Free (limits)
Local models          | Compute cost only | Compute cost only
```

---

## API Usage

### Streaming Responses

```python
# OpenAI streaming
from openai import OpenAI

client = OpenAI()

stream = client.chat.completions.create(
    model="gpt-4-turbo-preview",
    messages=[{"role": "user", "content": "Tell me a story."}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")


# Anthropic streaming
from anthropic import Anthropic

client = Anthropic()

with client.messages.stream(
    model="claude-3-sonnet-20240229",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Tell me a story."}]
) as stream:
    for text in stream.text_stream:
        print(text, end="")
```

### Function/Tool Calling

```python
# OpenAI function calling
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City and state, e.g., San Francisco, CA"
                    }
                },
                "required": ["location"]
            }
        }
    }
]

response = client.chat.completions.create(
    model="gpt-4-turbo-preview",
    messages=[{"role": "user", "content": "What's the weather in Paris?"}],
    tools=tools,
    tool_choice="auto"
)

# Check if model wants to call a function
if response.choices[0].message.tool_calls:
    tool_call = response.choices[0].message.tool_calls[0]
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)
```

### Error Handling

```python
from openai import OpenAI, RateLimitError, APIError
import time

client = OpenAI()

def call_with_retry(messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4-turbo-preview",
                messages=messages
            )
            return response

        except RateLimitError:
            wait_time = 2 ** attempt  # Exponential backoff
            print(f"Rate limited. Waiting {wait_time}s...")
            time.sleep(wait_time)

        except APIError as e:
            print(f"API error: {e}")
            if attempt == max_retries - 1:
                raise

    return None
```

---

## Local Deployment

### Using Ollama

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull models
ollama pull llama2
ollama pull mistral
ollama pull codellama

# Run model
ollama run llama2
```

```python
# Python API
import ollama

response = ollama.chat(model='llama2', messages=[
    {'role': 'user', 'content': 'Why is the sky blue?'}
])
print(response['message']['content'])

# Streaming
for chunk in ollama.chat(
    model='llama2',
    messages=[{'role': 'user', 'content': 'Tell me a story'}],
    stream=True
):
    print(chunk['message']['content'], end='')
```

### Using llama.cpp

```python
# Efficient CPU/GPU inference
from llama_cpp import Llama

# Load GGUF model
llm = Llama(
    model_path="./models/llama-2-7b-chat.Q4_K_M.gguf",
    n_ctx=4096,  # Context window
    n_gpu_layers=35  # Layers to offload to GPU
)

# Generate
output = llm(
    "Q: What is machine learning? A:",
    max_tokens=256,
    temperature=0.7,
    stop=["Q:", "\n\n"]
)

print(output['choices'][0]['text'])
```

### Using vLLM (Production)

```python
# High-throughput serving
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-2-7b-chat-hf")
sampling_params = SamplingParams(temperature=0.7, max_tokens=256)

prompts = [
    "What is AI?",
    "Explain quantum computing.",
    "How do neural networks work?"
]

outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(output.outputs[0].text)
```

---

## Fine-tuning Options

### Parameter-Efficient Fine-tuning (PEFT)

```python
# LoRA - Low-Rank Adaptation
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,                    # Rank
    lora_alpha=32,           # Scaling
    target_modules=["q_proj", "v_proj"],  # Which layers
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(base_model, lora_config)

# Only ~0.1% of parameters are trainable!
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable_params / total_params:.2%}")
```

### QLoRA (Quantized LoRA)

```python
from transformers import BitsAndBytesConfig
import torch

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Load quantized model
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto"
)

# Add LoRA
model = get_peft_model(model, lora_config)
```

### OpenAI Fine-tuning

```python
from openai import OpenAI

client = OpenAI()

# 1. Prepare training data (JSONL format)
# {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

# 2. Upload file
file = client.files.create(
    file=open("training_data.jsonl", "rb"),
    purpose="fine-tune"
)

# 3. Create fine-tuning job
job = client.fine_tuning.jobs.create(
    training_file=file.id,
    model="gpt-3.5-turbo"
)

# 4. Monitor progress
status = client.fine_tuning.jobs.retrieve(job.id)
print(status.status)

# 5. Use fine-tuned model
response = client.chat.completions.create(
    model=job.fine_tuned_model,  # Your custom model
    messages=[{"role": "user", "content": "..."}]
)
```

---

## Model Selection: Leaderboards & Benchmarks

### Open LLM Leaderboard (LLMs כלליים)
**URL**: https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard

מעריך ומדרג מודלי שפה גדולים בקוד פתוח על benchmarks סטנדרטיים.

**Benchmarks עיקריים:** ARC, HellaSwag, MMLU, TruthfulQA

**פילטרים זמינים:** Model Type (Pretrained, Fine-tuned, Merged), Architecture, License, Precision

### MTEB Leaderboard (Embedding Models)
**URL**: https://huggingface.co/spaces/mteb/leaderboard

הסטנדרט להשוואת מודלי embedding ב-8 קטגוריות:
1. Classification - סיווג טקסט
2. Clustering - קיבוץ מסמכים
3. Pair Classification - זיהוי יחסים בין זוגות
4. Reranking - דירוג מחדש
5. Retrieval - שליפת מידע (RAG)
6. STS (Semantic Textual Similarity) - דמיון סמנטי
7. Summarization - סיכום
8. Bitext Mining - התאמה בין שפות

**Leaderboards נוספים:**
- **LLM-Perf**: ביצועים (latency, throughput, memory)
- **Code Generation**: HumanEval, SWE-bench
- **Multilingual**: EuroEval לשפות אירופאיות

### HuggingFace Hub Selection Criteria

**קריטריונים לבחירת מודל:**
1. **Downloads & Likes** - בחר מודלים עם הרבה downloads, בדוק טאב Community
2. **מי העלה** - חברות מוכרות (Google, Meta, Microsoft) > מודלים אנונימיים
3. **תיעוד (Model Card)** - דלג על מודלים בלי תיעוד
4. **שיקולי Hardware** - בדוק גודל מודל, דרישות VRAM, quantization availability

**כלים לבחירה:**
- **AutoTrain** - התאמה אוטומטית של מודלים על הדאטה שלך
- **HuggingGPT** - שימוש ב-LLM לבחירת מודלים אוטומטית

---

## See Also

**Prerequisites**
- [Transformer Architecture](transformer_architecture.md) - Understanding transformer fundamentals
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core deep learning concepts
- [Optimization](../../deep-learning-core/reference/optimization.md) - Optimizers for LLM training

**Related Concepts**
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory for large models
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Training loop patterns
- [Regularization](../../deep-learning-core/reference/regularization.md) - LoRA and other fine-tuning techniques

**Advanced Topics**
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Embedding models for retrieval
- [RAG Architectures](../../rag-retrieval/reference/rag_architectures.md) - Retrieval-augmented generation
- [Chunking Strategies](../../data-pipeline/reference/chunking_strategies.md) - Document chunking for LLMs

**Within This Skill**
- [Prompt Engineering](prompt_engineering.md) - How to write effective prompts
- [HuggingFace Guide](huggingface_guide.md) - Using HuggingFace models
- [BERT Fundamentals](bert_fundamentals.md) - Encoder-based transformers
