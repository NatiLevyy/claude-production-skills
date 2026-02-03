# Vector Stores for RAG

> **Source**: Hebrew University AI Engineering Course - Lecture 3
> **Topic**: FAISS, ChromaDB, Pinecone, and Cloud-Managed Vector Stores
> **Lecturer**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [Overview](#overview)
2. [What is a Vector Store?](#what-is-a-vector-store)
3. [Why Not Use a Regular Database?](#why-not-use-a-regular-database)
4. [Key Features of Vector Stores](#key-features-of-vector-stores)
5. [Popular Vector Store Tools](#popular-vector-store-tools)
6. [FAISS - Facebook AI Similarity Search](#faiss---facebook-ai-similarity-search)
7. [ChromaDB (LangChain Native)](#chromadb-langchain-native)
8. [Using Tags (Metadata) in Vector Stores](#using-tags-metadata-in-vector-stores)
9. [Save, Load, and Modify ChromaDB](#save-load-and-modify-chromadb)
10. [FAISS vs ChromaDB Comparison](#faiss-vs-chromadb-comparison)
11. [Cloud-Managed Vector Stores](#cloud-managed-vector-stores)
12. [When to Use What?](#when-to-use-what)
13. [End-to-End Retrieval Pipeline](#end-to-end-retrieval-pipeline)
14. [Advanced Topics](#advanced-topics)
15. [Pitfalls to Avoid](#pitfalls-to-avoid)
16. [Installation Requirements](#installation-requirements)
17. [Further Resources](#further-resources)

---

## Overview

This guide covers vector databases used for semantic search in RAG pipelines:

- **FAISS** - Facebook AI Similarity Search for high-performance local search
- **ChromaDB** - Python-native vector database with LangChain integration
- **Pinecone, Qdrant, Weaviate** - Cloud-managed options for production scale

---

## What is a Vector Store?

A **Vector Store** (or Vector Database) is a database designed to store and query high-dimensional vectors (embeddings).

**Key capability:** Enables semantic search using similarity metrics (e.g., cosine similarity, L2 distance).

---

## Why Not Use a Regular Database?

| Feature | Traditional SQL DB | Vector Store |
|---------|-------------------|--------------|
| **Primary use** | Structured data, exact matches | Semantic similarity search |
| **Indexing** | B-tree, hash indexes | ANN (Approximate Nearest Neighbor) |
| **Query type** | WHERE column = value | Find k most similar vectors |
| **Scale** | Good for exact lookups | Optimized for million+ vectors |

---

## Key Features of Vector Stores

1. **Fast similarity search** - FAISS, Annoy, HNSW algorithms
2. **Metadata filtering** - Filter by doc type, date, source
3. **Scalable** - Handle millions of documents
4. **Hybrid search** - Combine semantic + keyword search

---

## Popular Vector Store Tools

| Tool | Type | Best For |
|------|------|----------|
| **FAISS** | Local library | Fast prototyping, offline apps, GPU acceleration |
| **ChromaDB** | Local DB | Python-native, LangChain integration, easy API |
| **Pinecone** | Cloud-managed | Production scale, fully managed |
| **Weaviate** | Self-hosted/Cloud | GraphQL API, hybrid search built-in |
| **Qdrant** | Self-hosted/Cloud | High performance, filtering |
| **Milvus** | Self-hosted | Large-scale distributed systems |
| **PGVector** | PostgreSQL extension | When you already use Postgres |

---

## FAISS - Facebook AI Similarity Search

### Why FAISS?

- **Built by Facebook AI** for fast vector similarity search
- **Works entirely offline** - no cloud dependency
- **Highly performant** - GPU support, optimized algorithms
- **Great for prototyping** and local applications

### Index Types

| Index | Description | Use Case |
|-------|-------------|----------|
| `IndexFlatL2` | Exact nearest neighbors (no compression) | Small datasets, need exact results |
| `IndexIVFFlat` | Inverted file index | Medium datasets, faster approximate search |
| `IndexIVFPQ` | Product quantization | Large datasets, memory-efficient |
| `IndexHNSW` | Hierarchical navigable small world | High recall, fast search |

### Basic FAISS Example

```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Step 1: Prepare corpus and embeddings
documents = [
    "Crohn's disease is a chronic condition affecting the gut.",
    "Biologics and steroids are common treatments.",
    "Python is a versatile programming language.",
    "Dietary fiber can support gut health.",
    "LLMs are changing the way we search information."
]

bi_encoder = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = bi_encoder.encode(documents, convert_to_numpy=True)

# Step 2: Create FAISS index
dimension = doc_embeddings.shape[1]  # 384 for MiniLM
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

print(f"Index contains {index.ntotal} vectors")

# Step 3: Embed query and search
query = "How to treat Crohn's?"
query_embedding = bi_encoder.encode([query], convert_to_numpy=True)

# Search for k=3 nearest neighbors
D, I = index.search(query_embedding, k=3)

# D = distances, I = indices
# Step 4: Show results
print(f"Top results for query: {query}")
for rank, idx in enumerate(I[0]):
    print(f"{rank+1}. {documents[idx]} (Score: {D[0][rank]:.2f})")
```

**Output:**
```
Top results for query: How to treat Crohn's?
1. Crohn's disease is a chronic condition affecting the gut. (Score: 0.74)
2. Biologics and steroids are common treatments. (Score: 1.45)
3. Dietary fiber can support gut health. (Score: 1.45)
```

### FAISS with IVF Index (Faster for Large Datasets)

```python
import faiss

# For larger datasets: use IVF index
nlist = 100  # Number of clusters
quantizer = faiss.IndexFlatL2(dimension)
index_ivf = faiss.IndexIVFFlat(quantizer, dimension, nlist)

# Must train before adding vectors
index_ivf.train(doc_embeddings)
index_ivf.add(doc_embeddings)

# Search with nprobe (number of clusters to search)
index_ivf.nprobe = 10  # Higher = more accurate but slower
D, I = index_ivf.search(query_embedding, k=3)
```

### Save and Load FAISS Index

```python
# Save index to disk
faiss.write_index(index, "my_index.faiss")

# Load index from disk
loaded_index = faiss.read_index("my_index.faiss")
```

---

## ChromaDB (LangChain Native)

### What is ChromaDB?

- **Python-native** vector database
- **Easy-to-use** API for add/query/update
- **Integrates seamlessly** with LangChain and RAG apps
- **Stores documents, embeddings, and metadata** together
- **Supports persistence** to disk

### Basic ChromaDB Example

```python
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Prepare documents
documents = [
    "Crohn's disease is a chronic condition affecting the gut.",
    "Biologics and steroids are common treatments.",
    "Python is a versatile programming language.",
    "Dietary fiber can support gut health.",
    "LLMs are changing the way we search information."
]

# Create embeddings function
embedding_fn = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create Chroma store (in-memory by default)
db = Chroma.from_texts(texts=documents, embedding=embedding_fn)

# Perform similarity search
results = db.similarity_search("IBD treatment", k=3)

print("Top matches:")
for res in results:
    print(f"  - {res.page_content}")
```

**Output:**
```
Top matches:
  - Crohn's disease is a chronic condition affecting the gut.
  - Biologics and steroids are common treatments.
  - Dietary fiber can support gut health.
```

### ChromaDB with Scores

```python
# Get results with similarity scores
results_with_scores = db.similarity_search_with_score("IBD treatment", k=3)

for doc, score in results_with_scores:
    print(f"[Score: {score:.4f}] {doc.page_content}")
```

---

## Using Tags (Metadata) in Vector Stores

### What are Tags?

**Metadata key-value pairs** stored alongside each document in the vector store.

```python
{"topic": "photography", "source": "Photo Magazine", "year": 2024}
```

### Why Use Tags?

| Benefit | Description |
|---------|-------------|
| **Improve precision** | Limit retrieval to relevant subsets |
| **Faster search** | Smaller filtered index |
| **Structured pipelines** | Enforce domain, source, or date constraints |
| **Security** | Restrict by user group or clearance level |

### How Metadata Filtering Works

```
1. Embed the document
2. Store: text + embedding + metadata
3. Query with optional filter
4. Return only matching documents
```

### ChromaDB with Metadata

```python
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Documents with metadata (tags)
docs = [
    ("Top 10 tips for beginner photographers.",
     {"topic": "photography", "source": "Photo Magazine"}),
    ("How to troubleshoot common Python errors.",
     {"topic": "programming", "source": "Dev Blog"}),
    ("Advanced portrait lighting techniques.",
     {"topic": "photography", "source": "Photo Weekly"}),
    ("Python best practices for data science.",
     {"topic": "programming", "source": "Data Blog"}),
]

texts, metadatas = zip(*docs)

# Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create store with metadata
db = Chroma.from_texts(
    texts=list(texts),
    embedding=embeddings,
    metadatas=list(metadatas)
)

# Search WITH filter - only photography documents
results = db.similarity_search(
    "beginner photography tips",
    k=3,
    filter={"topic": "photography"}  # <- Metadata filter
)

for r in results:
    print(f"{r.page_content}")
    print(f"  Metadata: {r.metadata}")
```

### When to Use Metadata Filtering

- **Multi-domain knowledge bases** - Filter by domain
- **Multi-client document stores** - Filter by client_id
- **Role-based content access** - Filter by access_level
- **Large collections with mixed topics** - Filter by topic/source

### Best Practices for Metadata

```
+------------------------------------------------------------------+
|              METADATA BEST PRACTICES                              |
+------------------------------------------------------------------+
|                                                                   |
| * Keep tag vocabulary consistent                                  |
|   -> Use "photography" everywhere, not "photo" vs "photography"  |
|                                                                   |
| * Use multiple tags when applicable                               |
|   -> {topic, source, year, author, access_level}                 |
|                                                                   |
| * Combine semantic search + tag filtering                         |
|   -> Filter first, then semantic search for high precision       |
|                                                                   |
| * In high-stakes domains: filter -> retrieve -> re-rank           |
|                                                                   |
| ! Don't over-filter                                               |
|   -> Too strict filters may exclude relevant documents           |
|                                                                   |
+------------------------------------------------------------------+
```

---

## Save, Load, and Modify ChromaDB

### Persistent Storage

```python
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from uuid import uuid4

# Configuration
PERSIST_DIR = "chroma_db_demo"  # On-disk location
COLLECTION = "demo_tags"        # Collection name

# Prepare data
docs = [
    ("Top 10 tips for beginner photographers.",
     {"topic": "photography", "source": "Photo Magazine"}),
    ("How to troubleshoot common Python errors.",
     {"topic": "programming", "source": "Dev Blog"}),
]
texts, metadatas = zip(*docs)

# Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create persistent store
db = Chroma.from_texts(
    texts=list(texts),
    embedding=embeddings,
    metadatas=list(metadatas),
    collection_name=COLLECTION,
    persist_directory=PERSIST_DIR,  # <- Makes it persistent
)

# Flush to disk
db.persist()
print(f"Saved to {PERSIST_DIR}")
```

### Loading Existing Store

```python
# Reload from disk
db_reloaded = Chroma(
    collection_name=COLLECTION,
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings,  # MUST be same model as creation
)

print(f"Loaded {db_reloaded._collection.count()} documents")
```

### Adding New Documents

```python
# Generate unique IDs
new_ids = [str(uuid4())]

# Add new documents
db_reloaded.add_texts(
    texts=["A beginner's guide to landscape photography composition."],
    metadatas=[{"topic": "photography", "source": "Photo Blog"}],
    ids=new_ids,
)

# Persist changes
db_reloaded.persist()
print("Added new document and saved")
```

### Deleting Documents

```python
# Delete by ID
db_reloaded.delete(ids=["specific-document-id"])

# Delete by filter (if supported)
# Note: Check ChromaDB version for filter-based deletion support
```

---

## FAISS vs ChromaDB Comparison

### Feature Comparison

| Feature | FAISS | ChromaDB |
|---------|-------|----------|
| **Type** | ANN library (not a DB) | Full vector database |
| **Metadata** | You manage separately | Built-in metadata store |
| **Filtering** | Pre-filter with external DB | Native metadata filters |
| **Persistence** | Manual index save/load | Built-in persistence |
| **API** | Low-level, NumPy-based | High-level, Python-friendly |
| **LangChain** | Requires wrapper | Native integration |

### Scale & Speed

| Aspect | FAISS | ChromaDB |
|--------|-------|----------|
| **Small-medium corpus** | Fast | Fast, easier |
| **Large corpus (millions)** | Excellent with GPU | Consider Qdrant/Milvus |
| **GPU acceleration** | Supported | Not supported |
| **Precise recall/latency control** | Full control | Limited |

### Filtering & Hybrid Search

| Aspect | FAISS | ChromaDB |
|--------|-------|----------|
| **Metadata filtering** | Pre-filter externally (SQL WHERE) | Native: `filter={"team": "GI"}` |
| **Hybrid search** | Two-stage: filter -> embed -> search | Straightforward patterns |
| **Flexibility** | Maximum control | Easier implementation |

### Operations

| Aspect | FAISS | ChromaDB |
|--------|-------|----------|
| **Deployment** | Ship index file | On-disk persistence |
| **Versioning** | Handle yourself | Collection management |
| **Multi-user** | Implement yourself | Per-collection isolation |

### When to Use Which?

```
+------------------------------------------------------------------+
|                    WHEN TO USE WHICH?                             |
+------------------------------------------------------------------+
|                                                                   |
| Use FAISS when:                                                   |
|   * You need GPU acceleration                                     |
|   * Very large corpus (10M+ vectors)                              |
|   * You want precise control over index types                     |
|   * Building a custom retrieval system                            |
|   * Offline/embedded applications                                 |
|                                                                   |
| Use ChromaDB when:                                                |
|   * Quick prototyping and experimentation                         |
|   * LangChain/RAG integration needed                              |
|   * Metadata filtering is important                               |
|   * Small-medium corpus (<1M vectors)                             |
|   * Team collaboration with persistence                           |
|                                                                   |
| Consider cloud options (Pinecone/Qdrant/Weaviate) when:           |
|   * Production deployment at scale                                |
|   * Need managed infrastructure                                   |
|   * Multi-region, high availability required                      |
|                                                                   |
+------------------------------------------------------------------+
```

---

## Cloud-Managed Vector Stores

For production deployments at scale, consider these managed options:

### Pinecone

| Aspect | Details |
|--------|---------|
| **Type** | Fully managed vector database |
| **Strengths** | Low latency, high availability, built-in filtering |
| **Integration** | Easy with OpenAI and LangChain |
| **Deployment** | Cloud only (no local mode) |
| **Use Case** | Scalable semantic search for large corpora (product recommendations, RAG APIs) |

### Qdrant

| Aspect | Details |
|--------|---------|
| **Type** | Open-source vector database |
| **Strengths** | Strong support for metadata filtering, HNSW indexing |
| **API** | REST & gRPC |
| **Deployment** | Local Docker or Qdrant Cloud (SaaS) |
| **Use Case** | Hybrid search, custom similarity pipelines with strong metadata filtering |

### Weaviate

| Aspect | Details |
|--------|---------|
| **Type** | Cloud-native or local vector DB |
| **Strengths** | Hybrid search (BM25 + semantic) out-of-the-box, built-in ML modules |
| **API** | GraphQL |
| **Deployment** | Local, Docker, or managed cloud |
| **Use Case** | Text + metadata search for semantic QA or knowledge graphs |

---

## When to Use What?

### Comprehensive Guide

| Use Case | Recommended Tool / Strategy |
|----------|----------------------------|
| Fast local prototyping | HuggingFace embeddings + FAISS (offline, fast, open source) |
| LLM + vector DB integration | ChromaDB (Python-native, LangChain-native, great for RAG demos) |
| Production-scale vector search | Pinecone, Qdrant, or Weaviate (scalable, cloud-managed) |
| Multilingual embeddings | OpenAI text-embedding-3-large or Voyage AI |
| Low-cost, good enough embeddings | OpenAI text-embedding-3-small or BGE-small from HuggingFace |
| Reranking based on query-document match | Cohere Reranker or BGE-Reranker (cross-encoder style) |
| Fast retrieval without re-ranking | Bi-encoder only + ANN index (e.g., FAISS IVF or HNSW) |
| Domain-specific language use | Fine-tuned bge-* or intfloat/e5-* models on HuggingFace |
| Exact keyword relevance needed | Combine with BM25 (Hybrid Search using Weaviate or Elasticsearch) |
| Offline or air-gapped environment | HuggingFace + FAISS + local documents only |

---

## End-to-End Retrieval Pipeline

### LLM Processing Pipeline Overview

```
PDF/HTML -> Clean -> Chunk -> Embed -> Store -> Retrieve -> Re-rank -> LLM -> Structured Output
```

### Complete Workflow: Load -> Chunk -> Embed -> Store -> Retrieve -> Re-rank

```python
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
import re

# -----------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------
SOURCE = "medical_guidelines.pdf"
EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RETRIEVE = 10  # Initial retrieval
TOP_K_FINAL = 3      # After re-ranking
QUERY = "What are treatment options for Crohn's disease?"

# -----------------------------------------------------------------
# Helper function
# -----------------------------------------------------------------
def clean_text(text):
    """Remove extra whitespace and normalize text."""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# -----------------------------------------------------------------
# Step 1: LOAD (PDF/HTML)
# -----------------------------------------------------------------
loader = PyMuPDFLoader(SOURCE)
docs = loader.load()
print(f"Loaded {len(docs)} pages")

# -----------------------------------------------------------------
# Step 2: CLEAN
# -----------------------------------------------------------------
for d in docs:
    d.page_content = clean_text(d.page_content)
docs = [d for d in docs if len(d.page_content.split()) > 30]  # drop boilerplate

# -----------------------------------------------------------------
# Step 3: CHUNK
# -----------------------------------------------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

# -----------------------------------------------------------------
# Step 4: EMBED
# -----------------------------------------------------------------
emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

# -----------------------------------------------------------------
# Step 5: STORE
# -----------------------------------------------------------------
# Add persist_directory="chroma_db" to persist between runs
vstore = Chroma.from_documents(
    chunks,
    embedding=emb,
    collection_name="pipeline_demo"
)
print(f"Stored {len(chunks)} chunks in ChromaDB")

# -----------------------------------------------------------------
# Step 6: RETRIEVE (Initial - Bi-Encoder)
# -----------------------------------------------------------------
candidates = vstore.similarity_search(QUERY, k=TOP_K_RETRIEVE)
print(f"Retrieved {len(candidates)} candidates")

# -----------------------------------------------------------------
# Step 7: RE-RANK (Cross-Encoder)
# -----------------------------------------------------------------
reranker = CrossEncoder(RERANK_MODEL)
pairs = [[QUERY, c.page_content] for c in candidates]
scores = reranker.predict(pairs)
reranked = [c for _, c in sorted(
    zip(scores, candidates),
    key=lambda x: x[0],
    reverse=True
)][:TOP_K_FINAL]

print(f"\nQuery: {QUERY}\n")
print("Top re-ranked chunks for LLM input:")
for i, doc in enumerate(reranked, 1):
    print(f"\n[Chunk {i}]")
    print(f"Source: {doc.metadata.get('source', 'unknown')}")
    print(f"Content: {doc.page_content[:200]}...")

# -----------------------------------------------------------------
# Step 8: Use in RAG (pass to LLM)
# -----------------------------------------------------------------
context = "\n\n".join([doc.page_content for doc in reranked])

rag_prompt = f"""
You are a medical assistant. Answer the question based ONLY on the
provided context.

Context:
{context}

Question: {QUERY}

Answer:
"""

# Send to LLM...
# response = llm.invoke(rag_prompt)
```

### Simple Workflow (Without Re-ranking)

```python
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# -----------------------------------------------------------------
# Step 1: Load Document
# -----------------------------------------------------------------
loader = PyMuPDFLoader("medical_guidelines.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} pages")

# -----------------------------------------------------------------
# Step 2: Chunk Documents
# -----------------------------------------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", "!", "?", " "]
)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# -----------------------------------------------------------------
# Step 3: Create Embeddings & Vector Store
# -----------------------------------------------------------------
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./medical_db",
    collection_name="guidelines"
)
db.persist()
print(f"Stored {len(chunks)} chunks in ChromaDB")

# -----------------------------------------------------------------
# Step 4: Query and Retrieve
# -----------------------------------------------------------------
query = "What are the treatment options for Crohn's disease?"

# Retrieve top-k relevant chunks
results = db.similarity_search_with_score(query, k=5)

print(f"\nQuery: {query}\n")
print("Retrieved chunks:")
for doc, score in results:
    print(f"\n[Score: {score:.4f}]")
    print(f"Source: {doc.metadata.get('source', 'unknown')}")
    print(f"Content: {doc.page_content[:200]}...")

# -----------------------------------------------------------------
# Step 5: Use in RAG (pass to LLM)
# -----------------------------------------------------------------
context = "\n\n".join([doc.page_content for doc, _ in results])

rag_prompt = f"""
You are a medical assistant. Answer the question based ONLY on the
provided context.

Context:
{context}

Question: {query}

Answer:
"""

# Send to LLM...
# response = llm.invoke(rag_prompt)
```

---

## Advanced Topics

### PubMed Clinical Retrieval (Real API Integration)

**Production example** of fetching biomedical abstracts from NCBI's PubMed API and building a searchable vector store.

```python
import os, json, time, re
from datetime import date, timedelta
import xml.etree.ElementTree as ET
import requests
from requests.adapters import HTTPAdapter, Retry

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_API_KEY = os.getenv("NCBI_API_KEY")  # optional but recommended
TOOL = "my_app"
EMAIL = os.getenv("CONTACT_EMAIL", "you@example.com")

# -----------------------------------------------------------------
# Robust session with retries
# -----------------------------------------------------------------
retry = Retry(
    total=5, backoff_factor=0.5,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    raise_on_status=False,
)
sess = requests.Session()
sess.headers.update({"User-Agent": f"{TOOL} ({EMAIL})"})
sess.mount("https://", HTTPAdapter(max_retries=retry))

# -----------------------------------------------------------------
# Search for PMIDs
# -----------------------------------------------------------------
def esearch_pmids(query: str, retmax: int = 20) -> list[str]:
    params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": retmax,
        "sort": "relevance",
        "tool": TOOL,
        "email": EMAIL,
    }
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    r = sess.get(f"{BASE}/esearch.fcgi", params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("esearchresult", {}).get("idlist", [])

# -----------------------------------------------------------------
# Fetch abstracts XML
# -----------------------------------------------------------------
def efetch_xml(pmids: list[str]) -> str:
    if not pmids:
        return ""
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
        "tool": TOOL,
        "email": EMAIL,
    }
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    r = sess.get(f"{BASE}/efetch.fcgi", params=params, timeout=60)
    r.raise_for_status()
    return r.text

# -----------------------------------------------------------------
# Extract abstract text from XML
# -----------------------------------------------------------------
def extract_abstract(article: ET.Element) -> str:
    parts = []
    for el in article.findall(".//Abstract/AbstractText"):
        label = el.attrib.get("Label")
        text = "".join(el.itertext()).strip()
        if not text:
            continue
        parts.append(f"{label}: {text}" if label else text)
    return "\n".join(parts).strip()

# -----------------------------------------------------------------
# Build query and fetch
# -----------------------------------------------------------------
five_years_ago = (date.today() - timedelta(days=5*365)).strftime("%Y/%m/%d")
today = date.today().strftime("%Y/%m/%d")
query = f"(Crohn's disease[Title/Abstract]) AND ({five_years_ago}[PDAT] : {today}[PDAT])"

pmids = esearch_pmids(query, retmax=50)
if not NCBI_API_KEY:
    time.sleep(0.35)  # ~3 req/s guideline without API key

xml_text = efetch_xml(pmids)
root = ET.fromstring(xml_text) if xml_text else ET.Element("root")

# Parse to records
records = []
for art in root.findall(".//PubmedArticle"):
    pmid = (art.findtext(".//PMID") or "").strip()
    title = (art.findtext(".//ArticleTitle") or "").strip()
    abstract = extract_abstract(art)
    if abstract:
        records.append({"pmid": pmid, "title": title, "abstract": abstract})

print(f"Fetched {len(records)} abstracts from PubMed")
```

**API Rate Limits:**
- Without API key: ~3 requests/second
- With API key: ~10 requests/second
- Always include `tool` and `email` parameters (polite crawling)

---

### Advanced ChromaDB Filters

ChromaDB supports complex query filters using MongoDB-style operators.

```python
# -----------------------------------------------------------------
# $or filter - match multiple topics
# -----------------------------------------------------------------
results = db.similarity_search(
    "composition tips for photos",
    k=3,
    filter={"$or": [
        {"topic": {"$eq": "photography"}},
        {"topic": {"$eq": "art"}}
    ]}
)

# -----------------------------------------------------------------
# $and filter - combine conditions
# -----------------------------------------------------------------
results = db.similarity_search(
    "treatment guidelines",
    k=5,
    filter={"$and": [
        {"topic": {"$eq": "medical"}},
        {"source": {"$ne": "wikipedia"}}
    ]}
)

# -----------------------------------------------------------------
# Comparison operators
# -----------------------------------------------------------------
results = db.similarity_search(
    "recent research",
    k=10,
    filter={"year": {"$gte": 2023}}
)
```

**Available Operators:**

| Operator | Meaning |
|----------|---------|
| `$eq` | Equal to |
| `$ne` | Not equal to |
| `$gt` | Greater than |
| `$gte` | Greater than or equal |
| `$lt` | Less than |
| `$lte` | Less than or equal |
| `$in` | In list |
| `$nin` | Not in list |
| `$and` | Logical AND |
| `$or` | Logical OR |

---

### Semantic-GPT Chunking

Using an LLM to create semantically meaningful chunks (better than fixed-size for complex documents).

```python
from openai import OpenAI

client = OpenAI()

def semantic_chunk_gpt(text: str, window_size=3000, step=2800) -> list[str]:
    """Split text into semantic chunks using GPT."""
    windows = [text[i:i + window_size] for i in range(0, len(text), step)]
    semantic_chunks = []

    for idx, chunk in enumerate(windows):
        prompt = (
            "Split the following document excerpt into 2-3 meaningful "
            "and self-contained semantic chunks. Label each chunk clearly "
            "(e.g., 1. ..., 2. ..., etc). Do not add commentary.\n\n" + chunk
        )
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            result = response.choices[0].message.content.strip()
            lines = result.split("\n")
            for line in lines:
                if line.strip() and line[0].isdigit():
                    semantic_chunks.append(line.lstrip("1234567890. ").strip())
        except Exception as e:
            print(f"Failed on window {idx + 1}: {e}")

    return semantic_chunks
```

**When to Use Semantic Chunking:**

| Use Case | Recommended |
|----------|-------------|
| Technical documentation | Yes |
| Legal contracts | Yes |
| Research papers | Yes |
| Simple FAQs | Fixed-size is fine |
| Chat logs | Fixed-size is fine |

**Trade-offs:**
- Better semantic boundaries
- More coherent chunks
- Higher cost (API calls)
- Slower processing
- Non-deterministic results

---

### LLM-Assisted PDF Title Extraction

For long PDFs with sections, use an LLM to detect true headings and chunk accordingly.

```python
from pydantic import BaseModel
from typing import List
import fitz  # PyMuPDF

class TitlesResponse(BaseModel):
    titles: List[str]

SYSTEM_PROMPT = """You are an expert at identifying section titles in documents.
Given a list of candidate lines, return ONLY the true section headings.
Exclude: page numbers, footers, headers, captions, list items.
Return as JSON: {"titles": ["Title 1", "Title 2", ...]}"""

def propose_heading_candidates(pages) -> list[str]:
    """Extract lines that might be headings based on formatting."""
    candidates = set()
    for page in pages:
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                text = "".join(span["text"] for span in line["spans"]).strip()
                # Heuristics: short lines, larger font, bold
                if 3 < len(text) < 100:
                    avg_size = sum(s["size"] for s in line["spans"]) / len(line["spans"])
                    if avg_size > 12:  # Larger than body text
                        candidates.add(text)
    return list(candidates)

def chunk_by_titles(full_text: str, titles: list[str]) -> list[dict]:
    """Split document by detected titles."""
    import re
    chunks = []
    pattern = "|".join(re.escape(t) for t in titles)
    parts = re.split(f"({pattern})", full_text)

    current_title = "Introduction"
    current_body = ""

    for part in parts:
        if part in titles:
            if current_body.strip():
                chunks.append({"title": current_title, "body": current_body.strip()})
            current_title = part
            current_body = ""
        else:
            current_body += part

    if current_body.strip():
        chunks.append({"title": current_title, "body": current_body.strip()})

    return chunks
```

**Workflow:**
1. Extract candidate headings from PDF (font size, bold, position)
2. Send candidates to LLM to filter true headings
3. Split document by validated headings
4. Each chunk = one section with title metadata

---

## Pitfalls to Avoid

### Chunking Issues

| Pitfall | Problem | Solution |
|---------|---------|----------|
| **Overlapping too much** | Increases token usage, adds redundancy. Can confuse LLM with repeated phrases. | Use **10-20% overlap** as baseline. Increase only when answers span sections. |
| **Chunks too small** | Risk of splitting key ideas. Poor context leads to hallucination. | Aim for **~500-800 token** chunks for typical use cases. |
| **Ignoring natural boundaries** | Breaking mid-sentence or mid-section reduces coherence. | Prefer **sentence or heading-aware** chunking strategies. |

### Vector Store Misuse

| Pitfall | Problem | Solution |
|---------|---------|----------|
| **Using generic DB for vector search** | SQL/NoSQL are not optimized for high-dimensional ANN. | Use **purpose-built vector DBs** (FAISS, Chroma, Pinecone). |
| **Not filtering by metadata** | Retrieval may return off-topic documents. | **Filter by domain, document type, or section** when possible. |

---

## Installation Requirements

```bash
# Core libraries
pip install sentence-transformers
pip install faiss-cpu  # or faiss-gpu for GPU support
pip install chromadb
pip install langchain langchain-community langchain-huggingface

# For PDF loading
pip install pymupdf

# Cross-encoder for re-ranking (included in sentence-transformers)
# pip install sentence-transformers  # already installed above
```

---

## Further Resources

### Documentation & Guides

| Resource | URL |
|----------|-----|
| **LangChain Documentation** | https://docs.langchain.com/ |

### Repositories

| Library | URL |
|---------|-----|
| **FAISS** - Facebook AI Similarity Search | https://github.com/facebookresearch/faiss |
| **Chroma** - Python-native Vector DB | https://github.com/chroma-core/chroma |

### Vector DBs & Hybrid Search

| Service | URL |
|---------|-----|
| **Qdrant Vector DB** | https://qdrant.tech/ |
| **Weaviate Hybrid Search** | https://weaviate.io/developers/weaviate |
| **Pinecone Vector DB** | https://www.pinecone.io/ |

### Tutorials & Articles

| Article | URL |
|---------|-----|
| **Introduction to RAG** (Pinecone) | https://www.pinecone.io/learn/retrieval-augmented-generation/ |
| **LangChain RAG Tutorial** | https://docs.langchain.com/docs/use-cases/question-answering/ |

---

## See Also

**Prerequisites**
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Data preparation concepts for indexing
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Understanding batch processing for embedding

**Related Concepts**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Document cleaning before chunking
- [Text Vectorization](../../nlp-classical/reference/text_vectorization.md) - TF-IDF and sparse representations
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - Efficient indexing for large document collections

**Advanced Topics**
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Embedding models for semantic chunking
- [Hugging Face Guide](../../transformers-llm/reference/huggingface_guide.md) - Loading embedding models from Hub
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Optimizing retrieval prompts

**Within This Skill**
- [Embeddings Guide](embeddings_guide.md) - Creating vector representations
- [Hybrid Search](hybrid_search.md) - Combining with BM25 keyword search
- [RAG Architectures](rag_architectures.md) - Using vector stores in RAG pipelines

---

## Related Files

- `embeddings_guide.md` - Embedding APIs and model comparison
- `hybrid_search.md` - BM25 + Semantic search strategies
- `rag_architectures.md` - RAG variants and patterns

---

## Changelog

- **2026-01-22**: Extracted from embeddings_vector_stores.md for rag-retrieval skill
- **2026-01-22**: Original content from Hebrew University AI Engineering Lecture 3
