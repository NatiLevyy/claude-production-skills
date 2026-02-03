# Hybrid Search: BM25 + Semantic Vectors

> **Source**: Hebrew University AI Engineering Course - Lecture 3
> **Topic**: Combining Keyword (BM25) and Semantic Vector Search
> **Lecturer**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [Overview](#overview)
2. [What is Hybrid Search?](#what-is-hybrid-search)
3. [Why Use Hybrid Search?](#why-use-hybrid-search)
4. [Why Combine Semantic and Keyword Search?](#why-combine-semantic-and-keyword-search)
5. [How Hybrid Search Works (Late Fusion)](#how-hybrid-search-works-late-fusion)
6. [Score Fusion Options](#score-fusion-options)
7. [Good Defaults (Practical)](#good-defaults-practical)
8. [When to Use Hybrid Search](#when-to-use-hybrid-search)
9. [Pitfalls to Avoid](#pitfalls-to-avoid)
10. [Hybrid Search Implementation (Basic)](#hybrid-search-implementation-basic)
11. [Hybrid Search with LangChain](#hybrid-search-with-langchain)
12. [Tools That Support Hybrid Search](#tools-that-support-hybrid-search)
13. [Installation Requirements](#installation-requirements)
14. [Further Resources](#further-resources)

---

## Overview

Hybrid search combines the strengths of two retrieval approaches:

- **BM25 (Keyword Search)**: Excellent for exact term matching, entity names, IDs
- **Semantic Vector Search**: Captures meaning and paraphrases

Together, they provide **higher recall without sacrificing precision**.

---

## What is Hybrid Search?

Combines **keyword (BM25)** + **semantic vector** retrieval to cover both exact terms and paraphrases.

---

## Why Use Hybrid Search?

| Method | Strength | Example |
|--------|----------|---------|
| **BM25** | Anchors on exact entities/phrases | IDs, drug names, error codes |
| **Vectors** | Captures meaning & paraphrase | "therapy for IBD" = "Crohn's treatment" |
| **Together** | Higher recall without sacrificing precision | Best of both worlds |

---

## Why Combine Semantic and Keyword Search?

```
Query: "How do I optimize my resume to pass an ATS system?"

Corpus:
* D1: "ATS resume job title match exact keywords .docx format filter pass"
* D2: "Make your resume reflect the role's core responsibilities..."
* D3: "Use relevant job post terms to help your resume pass through ATS filters."
* D4: "Morning sunlight regulates circadian rhythm..." (irrelevant)

+-------------+------------------+------------------+
| Rank Method | Found Documents  | Search Result    |
+-------------+------------------+------------------+
| BM25        | D1, D2           | Misses rephrasing|
| Semantic    | D2, D3           | Misses keywords  |
| Hybrid      | D1, D2, D3       | Recovers both    |
+-------------+------------------+------------------+
```

**Key Insight**: Neither BM25 nor semantic search alone captures all relevant documents. Hybrid search combines their strengths.

---

## How Hybrid Search Works (Late Fusion)

```
1. Retrieve top-N with BM25
2. Retrieve top-M with Vector search
3. Merge & deduplicate candidates
4. Re-rank the merged set (cross-encoder or MMR)
5. Take final top-k
```

This is called **late fusion** because the two retrieval methods run independently and their results are combined afterward.

---

## Score Fusion Options

| Method | Formula | Notes |
|--------|---------|-------|
| **Weighted blend** | `score = a*BM25_norm + (1-a)*Cosine_norm` | Start with a=0.5 |
| **Reciprocal Rank Fusion (RRF)** | `RRF = Sum(1/(k + rank_i))` | Robust across scales |

**Important:** Normalize BM25/cosine scores first (min-max works fine for demos).

### Weighted Blend Example

```python
# Normalize scores to 0-1 range
def normalize(scores):
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        return [0.5] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]

# Combine with weighting
alpha = 0.5  # Equal weight to both methods
bm25_norm = normalize(bm25_scores)
cosine_norm = normalize(cosine_scores)
hybrid_scores = [alpha * b + (1 - alpha) * c for b, c in zip(bm25_norm, cosine_norm)]
```

### Reciprocal Rank Fusion (RRF)

```python
def rrf_score(ranks: list[int], k: int = 60) -> float:
    """
    Compute RRF score from a list of ranks.
    k is a constant (typically 60) to avoid division by small numbers.
    """
    return sum(1 / (k + rank) for rank in ranks)

# Example: document appears at rank 3 in BM25, rank 5 in semantic
rrf = rrf_score([3, 5], k=60)  # = 1/63 + 1/65 = 0.0314
```

---

## Good Defaults (Practical)

- **N, M = 50-100 each**; final k = 5-10
- **Re-rank with** `cross-encoder/ms-marco-MiniLM-L6-v2`
- **If latency matters**, use MMR or skip re-rank

### Maximal Marginal Relevance (MMR)

MMR balances relevance with diversity in the final results:

```python
from langchain_community.vectorstores import Chroma

# Use MMR instead of simple similarity search
results = vectorstore.max_marginal_relevance_search(
    query="treatment options",
    k=5,
    fetch_k=20,  # Fetch 20, then select 5 diverse ones
    lambda_mult=0.5  # 0 = max diversity, 1 = max relevance
)
```

---

## When to Use Hybrid Search

**Use when:**
- Ambiguous queries, mixed vocab, long docs
- High-stakes recall (medical, legal, compliance)
- Heterogeneous corpora (reports + FAQs + tickets)

**Examples:**
| Domain | Why Hybrid Helps |
|--------|------------------|
| **Medical** | Drug names (exact) + symptom descriptions (semantic) |
| **Legal** | Case IDs (exact) + legal concepts (semantic) |
| **Customer Support** | Error codes (exact) + user descriptions (semantic) |
| **Enterprise Search** | Document IDs (exact) + content meaning (semantic) |

---

## Pitfalls to Avoid

| Pitfall | Problem | Solution |
|---------|---------|----------|
| **Averaging raw scores** | BM25 and cosine have different scales | Normalize first |
| **No deduplication** | Duplicates crowd out diversity | Dedupe before re-ranking |
| **Re-ranking garbage** | Cross-encoder can't fix bad first-stage | Ensure first-stage recall (N,M high enough) |
| **Wrong weighting** | Imbalanced results | Start with a=0.5, tune based on evaluation |

---

## Hybrid Search Implementation (Basic)

```python
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
import numpy as np

# -----------------------------------------------------------------
# Step 1: Setup corpus
# -----------------------------------------------------------------
documents = [
    "Crohn's disease affects the digestive tract.",
    "Steroids are used in treatment of IBD.",
    "Python is a modern programming tool.",
    "Some patients respond well to anti-TNF therapy."
]
tokenized_docs = [doc.split() for doc in documents]

# -----------------------------------------------------------------
# Step 2: Setup BM25
# -----------------------------------------------------------------
bm25 = BM25Okapi(tokenized_docs)

# -----------------------------------------------------------------
# Step 3: Setup Bi-encoder
# -----------------------------------------------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = model.encode(documents, convert_to_tensor=True)

# -----------------------------------------------------------------
# Step 4: Hybrid Search
# -----------------------------------------------------------------
query = "treatment for Crohn's"
bm25_scores = bm25.get_scores(query.split())
query_embedding = model.encode(query, convert_to_tensor=True)
cosine_scores = util.cos_sim(query_embedding, doc_embeddings)[0].cpu().numpy()

# Combine scores (e.g., average)
hybrid_scores = (bm25_scores + cosine_scores) / 2
top_idx = np.argsort(hybrid_scores)[::-1][:3]

# -----------------------------------------------------------------
# Step 5: Show results
# -----------------------------------------------------------------
print("Hybrid Search Results:")
for rank, idx in enumerate(top_idx):
    print(f"{rank+1}. {documents[idx]} (Score: {hybrid_scores[idx]:.2f})")

# Output:
# 1. Steroids are used in treatment of IBD. (Hybrid Score: 0.66)
# 2. Crohn's disease affects the digestive tract. (Hybrid Score: 0.34)
# 3. Some patients respond well to anti-TNF therapy. (Hybrid Score: 0.14)
```

---

## Hybrid Search with LangChain

LangChain provides `EnsembleRetriever` for easy hybrid search:

```python
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# BM25 Retrieval
bm25 = BM25Retriever.from_documents(docs)
bm25.k = 2
bm25_results = bm25.invoke(query)

# Embedding-based Retrieval
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
chroma = Chroma.from_documents(docs, embedding)
chroma_retriever = chroma.as_retriever(search_kwargs={"k": 2})
chroma_results = chroma_retriever.invoke(query)

# Hybrid Retrieval with EnsembleRetriever
ensemble = EnsembleRetriever(
    retrievers=[bm25, chroma_retriever],
    weights=[0.5, 0.5]
)
hybrid_results = ensemble.invoke(query)

# Show results
print("\nBM25 Results:")
for doc in bm25_results:
    print(f"[{doc.metadata['id']}] {doc.page_content}")

print("\nSemantic Embedding Results:")
for doc in chroma_results:
    print(f"[{doc.metadata['id']}] {doc.page_content}")

print("\nHybrid Results:")
for doc in hybrid_results:
    print(f"[{doc.metadata['id']}] {doc.page_content}")
```

### EnsembleRetriever Parameters

| Parameter | Description |
|-----------|-------------|
| `retrievers` | List of retriever objects |
| `weights` | Weight for each retriever (must sum to 1.0) |

### Tuning Weights

```python
# Favor semantic search (better for paraphrases)
ensemble = EnsembleRetriever(
    retrievers=[bm25, chroma_retriever],
    weights=[0.3, 0.7]
)

# Favor BM25 (better for exact matches)
ensemble = EnsembleRetriever(
    retrievers=[bm25, chroma_retriever],
    weights=[0.7, 0.3]
)
```

---

## Tools That Support Hybrid Search

| Tool | Features |
|------|----------|
| **Weaviate** | Native hybrid / RRF |
| **Elasticsearch/OpenSearch** | BM25 + dense vectors |
| **Qdrant** | Text + vector; hybrid via fusion |
| **Chroma** | App-level fusion + re-rank |

### Weaviate Native Hybrid Search

```python
import weaviate

client = weaviate.Client("http://localhost:8080")

result = client.query.get(
    "Document",
    ["content", "title"]
).with_hybrid(
    query="treatment for Crohn's disease",
    alpha=0.5  # 0 = pure BM25, 1 = pure vector
).with_limit(5).do()
```

### Elasticsearch Hybrid Search

```python
# Elasticsearch 8.x+ with dense_vector field
query = {
    "query": {
        "bool": {
            "should": [
                # BM25 component
                {"match": {"content": "treatment Crohn's"}},
                # KNN component
                {
                    "knn": {
                        "field": "embedding",
                        "query_vector": query_embedding,
                        "k": 10,
                        "num_candidates": 100
                    }
                }
            ]
        }
    }
}
```

---

## Complete Hybrid Search Pipeline

```python
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder, util
import numpy as np
from typing import List, Tuple

class HybridSearcher:
    """Complete hybrid search with BM25 + semantic + re-ranking."""

    def __init__(
        self,
        documents: List[str],
        embed_model: str = "all-MiniLM-L6-v2",
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        self.documents = documents

        # BM25 setup
        self.tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)

        # Semantic setup
        self.bi_encoder = SentenceTransformer(embed_model)
        self.doc_embeddings = self.bi_encoder.encode(
            documents, convert_to_tensor=True
        )

        # Re-ranker setup
        self.cross_encoder = CrossEncoder(rerank_model)

    def search(
        self,
        query: str,
        top_k_initial: int = 20,
        top_k_final: int = 5,
        alpha: float = 0.5,
        use_reranking: bool = True
    ) -> List[Tuple[str, float]]:
        """
        Perform hybrid search with optional re-ranking.

        Args:
            query: Search query
            top_k_initial: Number of candidates from each method
            top_k_final: Final number of results
            alpha: Weight for BM25 (1-alpha for semantic)
            use_reranking: Whether to use cross-encoder re-ranking

        Returns:
            List of (document, score) tuples
        """
        # ---------------------------------------------------------
        # Step 1: BM25 retrieval
        # ---------------------------------------------------------
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_top_idx = np.argsort(bm25_scores)[::-1][:top_k_initial]

        # ---------------------------------------------------------
        # Step 2: Semantic retrieval
        # ---------------------------------------------------------
        query_embedding = self.bi_encoder.encode(query, convert_to_tensor=True)
        cosine_scores = util.cos_sim(
            query_embedding, self.doc_embeddings
        )[0].cpu().numpy()
        semantic_top_idx = np.argsort(cosine_scores)[::-1][:top_k_initial]

        # ---------------------------------------------------------
        # Step 3: Merge and deduplicate
        # ---------------------------------------------------------
        all_idx = list(set(bm25_top_idx.tolist() + semantic_top_idx.tolist()))

        # ---------------------------------------------------------
        # Step 4: Score fusion (normalized weighted average)
        # ---------------------------------------------------------
        # Normalize scores
        bm25_norm = self._normalize(bm25_scores)
        cosine_norm = self._normalize(cosine_scores)

        # Compute hybrid scores for merged candidates
        hybrid_scores = {
            idx: alpha * bm25_norm[idx] + (1 - alpha) * cosine_norm[idx]
            for idx in all_idx
        }

        # Sort by hybrid score
        sorted_idx = sorted(
            hybrid_scores.keys(),
            key=lambda x: hybrid_scores[x],
            reverse=True
        )

        # ---------------------------------------------------------
        # Step 5: Optional re-ranking with cross-encoder
        # ---------------------------------------------------------
        if use_reranking:
            candidates = sorted_idx[:top_k_initial]
            pairs = [[query, self.documents[idx]] for idx in candidates]
            rerank_scores = self.cross_encoder.predict(pairs)

            # Sort by re-rank score
            reranked = sorted(
                zip(candidates, rerank_scores),
                key=lambda x: x[1],
                reverse=True
            )[:top_k_final]

            return [(self.documents[idx], float(score)) for idx, score in reranked]
        else:
            final_idx = sorted_idx[:top_k_final]
            return [
                (self.documents[idx], hybrid_scores[idx])
                for idx in final_idx
            ]

    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        """Min-max normalization."""
        min_s, max_s = scores.min(), scores.max()
        if max_s == min_s:
            return np.full_like(scores, 0.5)
        return (scores - min_s) / (max_s - min_s)


# -----------------------------------------------------------------
# Usage Example
# -----------------------------------------------------------------
documents = [
    "Crohn's disease is a chronic inflammatory bowel disease.",
    "Steroids and biologics are common IBD treatments.",
    "Python is a versatile programming language.",
    "Anti-TNF therapy helps many Crohn's patients.",
    "The gut microbiome plays a role in IBD.",
]

searcher = HybridSearcher(documents)

results = searcher.search(
    query="treatment options for Crohn's",
    top_k_final=3,
    alpha=0.5,
    use_reranking=True
)

print("Hybrid Search Results (with re-ranking):")
for doc, score in results:
    print(f"  [{score:.3f}] {doc}")
```

---

## Installation Requirements

```bash
# Core libraries
pip install sentence-transformers
pip install rank-bm25
pip install numpy

# For LangChain integration
pip install langchain langchain-community langchain-huggingface
pip install chromadb

# For Weaviate integration
pip install weaviate-client
```

---

## Further Resources

### Documentation & Guides

| Resource | URL |
|----------|-----|
| **LangChain EnsembleRetriever** | https://docs.langchain.com/docs/modules/retrievers/ensemble |
| **Weaviate Hybrid Search** | https://weaviate.io/developers/weaviate/search/hybrid |
| **Elasticsearch Dense Vectors** | https://www.elastic.co/guide/en/elasticsearch/reference/current/dense-vector.html |

### Repositories

| Library | URL |
|---------|-----|
| **rank-bm25** | https://github.com/dorianbrown/rank_bm25 |
| **SentenceTransformers** | https://github.com/UKPLab/sentence-transformers |

### Papers

| Paper | Description |
|-------|-------------|
| **Reciprocal Rank Fusion** | Cormack et al., "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods" |

---

## See Also

**Prerequisites**
- [Text Vectorization](../../nlp-classical/reference/text_vectorization.md) - TF-IDF and BM25 fundamentals
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Tokenization for keyword search

**Related Concepts**
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Semantic vectors for dense retrieval
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Cross-encoders for re-ranking
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Retrieval metrics (MRR, NDCG)

**Advanced Topics**
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - How cross-encoders work
- [Hugging Face Guide](../../transformers-llm/reference/huggingface_guide.md) - Loading retrieval models from Hub
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Training custom retrieval models

**Within This Skill**
- [Embeddings Guide](embeddings_guide.md) - Semantic embedding models
- [Vector Stores](vector_stores.md) - Vector databases for dense retrieval
- [RAG Architectures](rag_architectures.md) - Using hybrid search in RAG

---

## Related Files

- `embeddings_guide.md` - Embedding APIs and model comparison
- `vector_stores.md` - FAISS, ChromaDB, Pinecone vector databases
- `rag_architectures.md` - RAG variants and patterns

---

## Changelog

- **2026-01-22**: Extracted from embeddings_vector_stores.md for rag-retrieval skill
- **2026-01-22**: Original content from Hebrew University AI Engineering Lecture 3
