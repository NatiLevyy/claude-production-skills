# Embeddings Guide for RAG

> **Source**: Hebrew University AI Engineering Course - Lecture 3
> **Topic**: Embedding APIs, Model Comparison, Bi-Encoder vs Cross-Encoder
> **Lecturer**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [Overview](#overview)
2. [What are Embedding APIs?](#what-are-embedding-apis)
3. [Popular Embedding Services](#popular-embedding-services)
4. [Embedding with OpenAI API](#embedding-with-openai-api)
5. [Embedding with Gemini API](#embedding-with-gemini-api)
6. [Embedding Model Comparison](#embedding-model-comparison)
7. [Selection Guidelines](#selection-guidelines)
8. [Embedding with Sentence Transformers (Local)](#embedding-with-sentence-transformers-local)
9. [Bi-Encoder vs Cross-Encoder](#bi-encoder-vs-cross-encoder)
10. [Re-ranking for Relevance Boost](#re-ranking-for-relevance-boost)
11. [Prompt Engineering for RAG](#prompt-engineering-for-rag)
12. [Retrieval Evaluation Metrics](#retrieval-evaluation-metrics)
13. [Pitfalls to Avoid](#pitfalls-to-avoid)
14. [Installation Requirements](#installation-requirements)
15. [Further Resources](#further-resources)

---

## Overview

By the end of this guide, you will be able to:

- **Compare embedding models** and understand their tradeoffs
- **Apply advanced chunking strategies** for optimal document retrieval
- **Implement semantic retrieval** using embedding APIs
- **Understand bi-encoder and cross-encoder** differences and use cases
- **Apply re-ranking strategies** to boost retrieval precision
- **Evaluate retrieval systems** using Recall@k, MRR, and nDCG
- **Build core components for RAG pipelines**

---

## What are Embedding APIs?

Embedding APIs are services that convert text into **high-dimensional vectors** used for semantic similarity search.

### Key Considerations

- **Dimensionality**: Higher dims = more precision but more storage/compute
- **Task type**: Some models optimized for retrieval vs classification
- **Language support**: Check multilingual capabilities
- **Cost**: API calls vs local inference

---

## Popular Embedding Services

| Provider | Models | Strengths |
|----------|--------|-----------|
| **OpenAI** | `text-embedding-3-small`, `text-embedding-3-large` | Low-cost, high-quality, supports dimensionality reduction |
| **Cohere** | `embed-v3` | Optimized for retrieval and classification, multilingual |
| **Voyage AI** | `voyage-3-large`, `voyage-3-lite` | Industry-tuned, top-tier accuracy |
| **HuggingFace** | `all-MiniLM-L6-v2`, `bge-base`, `e5-base` | Open-source, local deployment |

---

## Embedding with OpenAI API

### Basic Usage

```python
import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Crohn's disease management"
)

embedding = response.data[0].embedding

print('Embedding len:', len(embedding))  # -> 1536
print('Embedding:', embedding[:5])       # -> [0.006, 0.034, 0.041, ...]
```

### Batch Embedding

```python
# Embed multiple texts at once (more efficient)
texts = [
    "Crohn's disease is a chronic inflammatory condition.",
    "Treatment options include biologics and steroids.",
    "Dietary modifications can help manage symptoms."
]

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts
)

embeddings = [item.embedding for item in response.data]
print(f"Embedded {len(embeddings)} texts, dim={len(embeddings[0])}")
```

### Dimensionality Reduction

```python
# OpenAI supports reducing dimensions (cost/storage savings)
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Crohn's disease management",
    dimensions=512  # Reduce from 1536 to 512
)
```

**Trade-off:** Lower dimensions = faster search, less storage, but potentially lower accuracy.

---

## Embedding with Gemini API

### Basic Usage

```python
import os
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

response = genai.embed_content(
    model="models/embedding-001",
    content="Crohn's disease management",
    task_type="retrieval_document"  # or "retrieval_query"
)

embedding = response["embedding"]

print('Embedding len:', len(embedding))  # -> 768
print('Embedding:', embedding[:5])
```

### Task Types

| Task Type | Use Case |
|-----------|----------|
| `retrieval_document` | Embedding documents for storage |
| `retrieval_query` | Embedding search queries |
| `semantic_similarity` | General similarity comparisons |
| `classification` | Text classification tasks |

**Important:** Use matching task types for queries and documents for optimal retrieval.

---

## Embedding Model Comparison

### Comprehensive Model Table

| Model | Dim | Provider | Strengths | Trade-offs |
|-------|-----|----------|-----------|------------|
| **text-embedding-3-small** | 1536 | OpenAI | Low cost, high quality, fast. Supports dim reduction (e.g., 512). | Proprietary |
| **text-embedding-3-large** | 3072 | OpenAI | Better on long documents & multilingual. Supports dim reduction (256-1024). | Higher cost, slower. Proprietary |
| **gemini-embedding-001** | 3072 | Google | State-of-the-art across English, multilingual, and code. Tuned for RAG. Dim reduction (e.g., 768). | High default dimension. Proprietary |
| **embed-v3** | 1024 | Cohere | Excellent for retrieval and classification. Multilingual support. | May underperform on niche queries. Proprietary |
| **all-MiniLM-L6-v2** | 384 | HuggingFace | Open-source, lightweight, fast. Great for short texts. | Not tuned for long documents (>256 tokens) |
| **bge-base-en-v1.5** | 768 | HuggingFace | High precision on English tasks. Strong open-source baseline. | Slightly slower than MiniLM |
| **intfloat/e5-base** | 768 | HuggingFace | Tuned for instruction-style queries. Open-source. | Large memory. Max 512 tokens. Weaker on non-English |
| **voyage-3-large** | 2048 | Voyage AI | Top-tier accuracy. Excellent for general retrieval. | Proprietary |
| **voyage-3-lite** | 512 | Voyage AI | Great cost-performance ratio. Nearly matches OpenAI v3-large. | Proprietary |
| **Stella-400M-v5** | 1024 | HuggingFace | Strong open-source performance. Competitive in benchmarks. | May need fine-tuning for domain-specific use |

---

## Selection Guidelines

```
+------------------------------------------------------------------+
|              EMBEDDING MODEL SELECTION GUIDE                      |
+------------------------------------------------------------------+
|                                                                   |
|   Need open-source?                                               |
|      +-- YES -> all-MiniLM-L6-v2 (fast) or bge-base (accurate)   |
|      +-- NO  -> Continue...                                       |
|                                                                   |
|   Budget constrained?                                             |
|      +-- YES -> text-embedding-3-small or voyage-3-lite          |
|      +-- NO  -> Continue...                                       |
|                                                                   |
|   Long documents or multilingual?                                 |
|      +-- YES -> text-embedding-3-large or gemini-embedding-001   |
|      +-- NO  -> text-embedding-3-small                           |
|                                                                   |
|   Need top-tier accuracy?                                         |
|      +-- YES -> voyage-3-large or gemini-embedding-001           |
|                                                                   |
+------------------------------------------------------------------+
```

---

## Embedding with Sentence Transformers (Local)

```python
from sentence_transformers import SentenceTransformer

# Load model (downloads once, then cached)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Embed single text
embedding = model.encode("Crohn's disease management")
print(f"Shape: {embedding.shape}")  # -> (384,)

# Embed batch
texts = ["Document 1", "Document 2", "Document 3"]
embeddings = model.encode(texts, convert_to_numpy=True)
print(f"Shape: {embeddings.shape}")  # -> (3, 384)

# With progress bar for large batches
embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
```

---

## Bi-Encoder vs Cross-Encoder

Understanding the difference between these two encoding approaches is **critical** for building effective retrieval systems.

### Bi-Encoder

| Aspect | Details |
|--------|---------|
| **Mechanism** | Encodes query and documents **independently** using the same encoder |
| **Storage** | Embeddings stored in vector DB, compared via cosine similarity or dot product |
| **Speed** | Very fast at retrieval time (precompute & index vectors) |
| **Use Case** | Large-scale search, real-time systems |
| **Limitation** | Lower accuracy - no interaction between query and document during scoring |

**Pros:**
- Very fast at retrieval time
- Easy to scale to millions of documents

**Cons:**
- Lower accuracy (no interaction between query and document during scoring)

### Cross-Encoder

| Aspect | Details |
|--------|---------|
| **Mechanism** | Both query and document are input **together** into a transformer model |
| **Scoring** | Model directly scores relevance based on interaction between query and doc |
| **Speed** | Slower at inference (no precomputed vectors) |
| **Use Case** | Reranking top-k candidates for accuracy |
| **Advantage** | Higher semantic precision |

**Pros:**
- High accuracy
- Better at understanding nuanced matches

**Cons:**
- Slow at inference (not scalable to large corpora)

### Use Case Selection Table

| Use Case | Encoder Type |
|----------|--------------|
| Large corpus, real-time | Bi-Encoder |
| Reranking top-k candidates | Cross-Encoder |
| Offline fine-tuning | Cross-Encoder |
| Production search pipelines | Hybrid (Bi + Cross) |

### Latency vs Accuracy Trade-off

```
Accuracy (%)
    80 --+                                           * Cross-Encoder
    75 --+                                    *
    70 --+                             *
    65 --+
    60 --+                   *  *
    55 --+            *
    50 --+     * Bi-Encoder
       +--+----+----+----+----+----+----+----+------>
          2    4    6    8   10   ...    Latency
```

**Best Practice:** Use **Bi-Encoder for initial retrieval** and **Cross-Encoder for reranking** top results.

---

## Re-ranking for Relevance Boost

### Problem with Pure Vector Search

- Nearest neighbors by embedding similarity can return **semantically close but contextually irrelevant** chunks
- Initial retrieval often uses bi-encoders, which are fast but limited in nuance

### Goal of Re-ranking

- Improve quality of top-k results **before** sending to LLM
- Use a cross-encoder that jointly considers the query and candidate document for deeper relevance assessment

### When to Use Re-ranking

| USE IT WHEN | DON'T USE IT WHEN |
|-------------|-------------------|
| Precision matters more than speed | You retrieve entire documents or transcripts |
| LLM input is constrained (4-6 chunks) | Doing broad exploratory search |
| Domain is high-stakes (Healthcare, Legal, Financial) | Low latency is your priority |
| You observed hallucinations or poor grounding | |

### Re-ranking Flow

```
1. Query Embedding
   +-- Embed input using same model as DB (e.g., text-embedding-3-small)

2. Vector Retrieval
   +-- Pull top-20 chunks from Vector DB using cosine similarity

3. Cross-Encoder Re-ranking
   +-- Use a model like BGE-Reranker or Cohere Reranker
   +-- Score relevance between query and each chunk

4. Top-k Selection
   +-- Take top-5 re-ranked chunks as final context
```

### Re-ranking Implementation

```python
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import numpy as np

# -----------------------------------------------------------------
# Step 1: Embed corpus using a bi-encoder
# -----------------------------------------------------------------
bi_encoder = SentenceTransformer('all-MiniLM-L6-v2')
corpus_embeddings = bi_encoder.encode(documents, convert_to_tensor=False)

# -----------------------------------------------------------------
# Step 2: Index embeddings in FAISS
# -----------------------------------------------------------------
dimension = corpus_embeddings[0].shape[0]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(corpus_embeddings))

# -----------------------------------------------------------------
# Step 3: Embed the query
# -----------------------------------------------------------------
query = "What are treatment options for Crohn's?"
query_embedding = bi_encoder.encode([query])

# -----------------------------------------------------------------
# Step 4: Retrieve top-10 similar documents (vector search)
# -----------------------------------------------------------------
top_k = 10
D, I = index.search(np.array(query_embedding), top_k)

# Gather candidates
candidate_texts = [documents[i] for i in I[0]]

# -----------------------------------------------------------------
# Step 5: Re-rank with cross-encoder
# -----------------------------------------------------------------
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
pair_inputs = [[query, doc] for doc in candidate_texts]
cross_scores = cross_encoder.predict(pair_inputs)

# -----------------------------------------------------------------
# Step 6: Sort and select top-3 based on cross-encoder scores
# -----------------------------------------------------------------
reranked = sorted(zip(candidate_texts, cross_scores),
                  key=lambda x: x[1], reverse=True)
top_chunks = [doc for doc, score in reranked[:3]]

# Output top-ranked chunks for final LLM input
print("Top Chunks for LLM Input:")
for i, chunk in enumerate(top_chunks, 1):
    print(f"{i}. {chunk[:100]}...")
```

---

## Prompt Engineering for RAG

### Why Prompt Clarity Matters for RAG

When context is retrieved from a vector store, prompt clarity becomes **crucial** for accurate LLM responses.

### Generic vs Structured Prompts

| Type | Example | Problem |
|------|---------|---------|
| **Generic** | "Summarize this." | Vague, inconsistent output |
| **Structured** | "Extract diagnosis and return in JSON format from the note below." | Clear, reproducible |

### Structured Prompt Components

1. **Context injection** - Where retrieved text goes
2. **Explicit instruction** - What to do with it
3. **Output schema specification** - Format of response
4. **Persona** - Tone, expertise, style

### Example: Clinical Documentation

```python
# Bad - Generic prompt
prompt = f"""
Context:
{retrieved_text}

Task:
Summarize in JSON with: diagnosis, medications, labs.
"""

# Good - Structured prompt with persona
prompt = f"""
You are a clinical documentation assistant. Your task is to extract
structured information.

Context:
{retrieved_text}

Instructions:
Extract and return:
- Diagnosis
- Medications
- Follow-up Plan

Output format:
JSON with fields: diagnosis, medications, plan.
"""
```

**Key Benefits:**
- Promotes consistency and control over LLM behavior
- Reproducible outputs across different contexts
- Easier validation of structured responses

---

## Retrieval Evaluation Metrics

### Why Evaluation is Essential

- Retrieval is the **first step** in a RAG pipeline - poor results here lead to irrelevant or hallucinated LLM outputs
- Systematic evaluation helps improve chunking strategies, embedding models, similarity functions, and re-ranking logic
- Metrics provide a consistent way to compare different pipelines, embedding providers, or configurations

### Practical Guidance

1. **Build a set of benchmark queries** with known relevant documents ("ground truth")
2. **Evaluate retrieval independently** before testing downstream LLM performance
3. **Use metrics to guide** model selection, parameter tuning, and architectural decisions

### Core Retrieval Metrics

| Metric | Formula | Description | Use Case |
|--------|---------|-------------|----------|
| **Recall@k** | `any(relevant in top_k)` | Measures whether at least one relevant document appears in top-k | Medical retrieval - critical not to miss relevant content |
| **Precision@k** | `relevant_in_top_k / k` | Proportion of relevant documents among top-k | When only a few top documents are sent to LLM |
| **MRR** | `1 / rank_of_first_relevant` | How early the first relevant document appears | QA systems and search assistants |
| **nDCG** | Weighted by position | Full ranking quality - all relevant results' positions | Multi-label or graded relevance settings |

### Evaluation Code Examples

```python
def recall_at_k(relevant: set, retrieved: list, k: int) -> bool:
    """
    Measures whether at least one relevant document appears in top-k.

    Args:
        relevant: Set of ground-truth relevant document IDs
        retrieved: List of retrieved document IDs (ordered by rank)
        k: Number of top results to consider

    Returns:
        True if any relevant doc is in top-k, False otherwise
    """
    return any(item in relevant for item in retrieved[:k])


def mrr(relevant: set, retrieved: list) -> float:
    """
    Mean Reciprocal Rank - measures how early the first relevant doc appears.

    Args:
        relevant: Set of ground-truth relevant document IDs
        retrieved: List of retrieved document IDs (ordered by rank)

    Returns:
        1/rank if found, 0 if no relevant doc found
    """
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1 / rank
    return 0.0


# -----------------------------------------------------------------
# Example Usage
# -----------------------------------------------------------------
relevant_docs = {"doc2", "doc4"}  # known ground-truth
retrieved_docs = ["doc5", "doc1", "doc4", "doc3"]  # model output

recall = recall_at_k(relevant_docs, retrieved_docs, k=3)
mrr_score = mrr(relevant_docs, retrieved_docs)

print(f"Recall@3: {recall}")   # -> Recall@3: True
print(f"MRR: {mrr_score:.2f}")  # -> MRR: 0.33
```

### Benchmark Results: Chunking x Embedding Strategies

Real evaluation results from SQuAD v2 dataset (30 samples):

| Chunking Strategy | Embedding Model | Recall@3 | MRR |
|-------------------|-----------------|----------|-----|
| **Overlap-500-100** | **BGE-Base (768)** | **100.00%** | **0.983** |
| Overlap-500-100 | E5-Base (768) | 96.67% | 0.951 |
| Overlap-500-100 | MiniLM (384) | 96.67% | 0.904 |
| Fixed-500 | BGE-Base (768) | 90.00% | 0.905 |
| Fixed-500 | E5-Base (768) | 86.67% | 0.854 |
| Semantic-GPT | BGE-Base (768) | 83.33% | 0.783 |
| Fixed-500 | MiniLM (384) | 80.00% | 0.798 |
| Short-256 | BGE-Base (768) | 73.33% | 0.728 |
| Short-256 | E5-Base (768) | 73.33% | 0.750 |
| Short-256 | MiniLM (384) | 70.00% | 0.703 |
| Semantic-GPT | E5-Base (768) | 73.33% | 0.686 |
| Semantic-GPT | MiniLM (384) | 66.67% | 0.589 |

**Key Insights:**
- **Overlap-500-100 + BGE-Base** = Best combination (100% Recall, 0.983 MRR)
- **Overlapping chunks** consistently outperform fixed chunks
- **BGE-Base** outperforms MiniLM and E5-Base across all chunking strategies
- **Short-256** chunks perform poorly - too little context
- **Semantic-GPT** chunking didn't outperform simpler strategies in this test

---

## Pitfalls to Avoid

### Embedding Mistakes

| Pitfall | Problem | Solution |
|---------|---------|----------|
| **Mixing models** | Using different embedding models for queries and documents. | Use the **same embedding model** for both. |
| **Embedding long documents as one vector** | Long documents dilute semantic focus. | **Always chunk before embedding.** |

### Re-ranking Confusion

| Pitfall | Problem | Solution |
|---------|---------|----------|
| **Re-ranking irrelevant candidates** | Cross-encoders can't help if initial retrieval is garbage. | Ensure **first-stage retrieval has sufficient recall**. |
| **Using re-ranking when latency is critical** | Cross-encoders add overhead and are slow. | Use only when **precision matters more than speed**. |

### Evaluation Oversights

| Pitfall | Problem | Solution |
|---------|---------|----------|
| **Skipping retrieval evaluation** | You can't debug the LLM if retrieval is broken. | **Always evaluate with Recall@k, MRR, nDCG** using known relevant docs. |

---

## Installation Requirements

```bash
# Core libraries
pip install sentence-transformers
pip install faiss-cpu  # or faiss-gpu for GPU support

# Embedding APIs
pip install openai
pip install google-generativeai

# Cross-encoder for re-ranking (included in sentence-transformers)
# pip install sentence-transformers  # already installed above
```

---

## Further Resources

### Documentation & Guides

| Resource | URL |
|----------|-----|
| **OpenAI Text Embedding Models** | https://platform.openai.com/docs/guides/embeddings |
| **Gemini (Google) API Docs** | https://ai.google.dev/docs |
| **Cohere Reranker API** | https://docs.cohere.com/docs/rerank-overview |
| **SentenceTransformers** (HuggingFace) | https://github.com/UKPLab/sentence-transformers |

### Evaluation Tools

| Tool | URL |
|------|-----|
| **BEIR Benchmark** (retrieval evaluation) | https://github.com/beir-cellar/beir |

### Tutorials & Articles

| Article | URL |
|---------|-----|
| **Understanding Embedding Similarity** (Sebastian Raschka) | https://sebastianraschka.com/blog/2023/similarity-metrics.html |

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core optimization concepts used in embedding training
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - Contrastive loss and similarity metrics

**Related Concepts**
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Traditional embeddings (Word2Vec, GloVe) as foundation
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Transformer-based embeddings for semantic understanding
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Text cleaning before embedding

**Advanced Topics**
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - How modern embedding models work internally
- [Hugging Face Guide](../../transformers-llm/reference/huggingface_guide.md) - Loading and using embedding models from Hub
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - Efficient batch embedding on GPU

**Within This Skill**
- [Vector Stores](vector_stores.md) - Storing and searching embeddings
- [Hybrid Search](hybrid_search.md) - Combining embeddings with keyword search
- [RAG Architectures](rag_architectures.md) - Using embeddings in RAG pipelines

---

## Related Files

- `vector_stores.md` - FAISS, ChromaDB, Pinecone vector databases
- `hybrid_search.md` - BM25 + Semantic search strategies
- `rag_architectures.md` - RAG variants and patterns

---

## Changelog

- **2026-01-22**: Extracted from embeddings_vector_stores.md for rag-retrieval skill
- **2026-01-22**: Original content from Hebrew University AI Engineering Lecture 3
