# Chunking Strategies for LLMs

> **Source**: Hebrew University AI Engineering Course - Lecture 2
> **Topic**: Document chunking, semantic splitting, and RAG pipeline integration
> **Instructor**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [Why Chunking?](#why-chunking)
2. [Chunking Strategies Overview](#chunking-strategies-overview)
3. [Advanced Chunking Strategies](#advanced-chunking-strategies)
4. [Chunking Code Examples](#chunking-code-examples)
5. [LLM-Assisted PDF Title/Section Extraction](#llm-assisted-pdf-titlesection-extraction)
6. [Chunk Enrichment](#chunk-enrichment)
7. [RAG Pipeline Integration](#rag-pipeline-integration)
8. [Quick Reference Card](#quick-reference-card)

---

## Why Chunking?

LLMs have a **limited context window** - they can't process large documents all at once. Chunking solves this by splitting documents into manageable segments.

```
Document -> Chunks -> Embeddings -> Retrieval -> LLM
```

### Benefits of Chunking

| Benefit | Description |
|---------|-------------|
| **Fitting into context window** | Enables processing of long documents within token limits |
| **Improved retrieval granularity** | Allows semantic search at paragraph/idea level, not whole document |
| **Reduces hallucinations** | Ensures the LLM gets coherent and relevant context |
| **Enhances RAG accuracy** | Better chunks -> better retrieval -> better answers |
| **Supports partial updates** | Only update/re-embed modified chunks, not whole document |
| **Enables re-ranking** | Fine-grained chunks can be more accurately scored |

> **Think of chunking as preparing high-quality bite-sized content for your LLM - not too small, not too long, just right for comprehension and relevance.**

### Chunk Size Guidelines

| Chunk Size (tokens) | Pros | Cons |
|--------------------|------|------|
| **256** | High precision, low noise | May miss context, too fragmented |
| **512** | Balanced context and size | Might still split related content |
| **1024+** | Richer context, fewer chunks | Slower embedding + higher costs |

### Poor Chunking Leads To:
- Retrieval of irrelevant snippets
- Incomplete answers
- Hallucination due to lack of context

---

## Chunking Strategies Overview

### Strategy Comparison Table

| Strategy | How it Works | Pros | Cons |
|----------|-------------|------|------|
| **Fixed Chunking** | Splits text into equally sized blocks (e.g., 300 tokens) | Fast and easy to implement, Deterministic | May split important context, Ignores sentence/section boundaries |
| **Overlapping** | Adds partial overlap between chunks (e.g., 20-30%) | Preserves context across chunks, Improves answer continuity | Increases total tokens, Redundant content fed to LLM |
| **Semantic Chunking** | Uses LLM or rules to split at meaningful boundaries | Maintains logical flow, Reduces hallucination risk | Slower (requires LLM/API), Chunk sizes are non-uniform |

### When to Use Each Strategy

- **Fixed** -> when you need speed and simplicity
- **Overlapping** -> for improved retrieval accuracy with minimal complexity
- **Semantic** -> when accuracy and coherence are more important than performance

### Overlap Strategy Details

| Overlap | Description | Use When |
|---------|-------------|----------|
| **No overlap** | Each chunk is isolated | Speed matters, low context needed |
| **20-50% overlap** | Repeats part of previous chunk | Answers span across boundaries |

### Tools by Strategy

| Strategy | Description | Tool(s) |
|----------|-------------|---------|
| Fixed-size chunking | Split by tokens (e.g. 512 tokens) | `RecursiveCharacterTextSplitter` |
| Semantic chunking | Break at headings, section titles | `MarkdownHeaderTextSplitter` |
| Sentence-based | Split by punctuation or linguistic boundaries | `nltk`, `spaCy`, LangChain |

---

## Advanced Chunking Strategies

### Why Advanced Chunking?

> **Chunking affects what the retriever sees and what the LLM understands.**
> Better chunks = better retrieval = fewer hallucinations.

### Key Techniques

#### 1. Unstructured Library (Unstructured.io)
- Layout-aware chunking for PDFs, HTML, etc.
- Supports visual breaks, headers, lists
- Great for messy data (scanned docs, web pages)

#### 2. Anthropic's Semantic Strategy
- "Don't chunk for token size - chunk for understanding"
- Chunk by idea, sentence, or discourse unit
- Works well with recursive chunking (chunk -> subchunk)

#### 3. Overlap Percentage
- **Purpose**: Maintain context continuity across chunks
- **How**: Repeat 10-30% of previous chunk
- **Use When**: Answers may span multiple chunks (QA, long paragraphs)

#### 4. LLM-Assisted Chunking
- **Idea**: Use an LLM to split at logical/semantic boundaries
- **Prompt Examples**:
  - "Split this document into coherent sections based on topic shifts"
  - "Suggest headings and breakpoints for chunking"

### Strategy Selection Guide

| Strategy | Best For | Tool/Tip |
|----------|----------|----------|
| **Fixed Size** | Simple docs, fast indexing | `RecursiveCharacterTextSplitter` |
| **Overlap %** | Preserving context across chunks | Use `chunk_overlap=50` |
| **LLM-Assisted** | Complex, unstructured data | GPT-4, Claude, Gemini |
| **Layout-Aware** | PDFs, HTML, scanned docs | `unstructured`, `pdfminer.six` |
| **Semantic (Anthropic)** | Dense conceptual alignment | LLM-driven, recursive splitting |

### Best Practice

> **Start with 500-800 tokens + 10-20% overlap**
> Consider LLM-assisted or layout-aware when accuracy matters

---

## Chunking Code Examples

### Fixed & Overlapping Chunking with LangChain

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Define Chunking Parameters
chunk_size = 300
overlap = 150

# Fixed Chunking (no overlap)
fixed_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=0,
    separators=["\n\n", "\n", ".", "!", "?"],
    keep_separator=False
)

# Overlapping Chunking
overlap_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=overlap,
    separators=["\n\n", "\n", ".", "!", "?"],
    keep_separator=False
)

# Apply to document
fixed_chunks = fixed_splitter.split_documents(doc)
overlap_chunks = overlap_splitter.split_documents(doc)

print(f"Fixed Chunking: {len(fixed_chunks)} chunks")
print(f"Overlapping Chunking: {len(overlap_chunks)} chunks (overlap={overlap})")

# Example output:
# Fixed Chunking: 56 chunks
# Overlapping Chunking: 87 chunks (overlap=150)
```

### Semantic Chunking with GPT

```python
from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def semantic_chunk_with_llm(full_text: str, window_size: int = 3000, step: int = 2800):
    """
    Use GPT to create semantic chunks from text.

    Args:
        full_text: The document text to chunk
        window_size: Size of each window to process
        step: Step size (window_size - step = overlap)
    """
    semantic_chunks = []

    # Split into overlapping text windows
    windows = [full_text[i:i + window_size] for i in range(0, len(full_text), step)]

    for idx, chunk in enumerate(windows):
        prompt = (
            "Split the following clinical health document excerpt into 2-3 meaningful "
            "and self-contained semantic chunks. "
            "Label each chunk clearly (e.g., 1. ..., 2. ..., etc). "
            "Do not add commentary.\n\n" + chunk
        )

        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3  # Lower temperature for consistent output
            )
            result = response.choices[0].message.content.strip()
            print(f"\nSemantic Chunks from window {idx + 1}:\n{result}\n")
            semantic_chunks.append(result)
        except Exception as e:
            print(f"Failed on window {idx + 1}: {e}")

    return semantic_chunks

# Usage
chunks = semantic_chunk_with_llm(full_text)
```

**Example Output:**
```
Semantic Chunks from window 1 (chars 0-3000):
1. Crohn's disease is an inflammatory bowel disease characterized by
   inflammation that injures the intestines...
2. Complications of Crohn's disease include the formation of fistulas,
   abnormal connections between two areas of the body...
3. Symptoms of Crohn's disease vary, with some individuals experiencing only
   occasional cramps or diarrhea while others have more bothersome symptoms...

Semantic Chunks from window 2 (chars 2800-5800):
1. Symptoms of Crohn's disease can vary in severity...
2. Diagnosing Crohn's disease can be challenging and may require several
   months of observation and testing...
3. Differentiating Crohn's disease from other intestinal problems like
   ulcerative colitis is crucial...
```

---

## LLM-Assisted PDF Title/Section Extraction

For long documents (books, reports), chunk by **detected section titles** using LLM to identify true headings from noisy candidates.

**Workflow:**
1. Extract text from PDF
2. Detect heading candidates (regex-based)
3. Use LLM to filter true section titles
4. Chunk document by those titles
5. Enrich chunks with metadata

```python
import os, re, json, hashlib, fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from openai import OpenAI

# -----------------------------------------------------------------
# Data Classes
# -----------------------------------------------------------------
@dataclass
class PageText:
    page_number: int
    text: str

@dataclass
class TitleItem:
    title: str
    regex_hint: Optional[str] = None

# -----------------------------------------------------------------
# PDF Text Extraction
# -----------------------------------------------------------------
def extract_pdf_text(pdf_path: str) -> List[PageText]:
    """Extract text from each page of a PDF."""
    doc = fitz.open(pdf_path)
    return [PageText(i+1, p.get_text("text")) for i, p in enumerate(doc)]

# -----------------------------------------------------------------
# Heading Detection
# -----------------------------------------------------------------
HEADING_LINE_RE = re.compile(
    r"^(?:[A-Z][A-Za-z0-9 ,\-:()]{2,}|"
    r"(?:\d+(?:\.\d+)*\s+[A-Z].{2,})|"
    r"(?:[A-Z ]{5,}))$"
)

def propose_heading_candidates(pages: List[PageText], max_per_page: int = 8) -> List[Tuple[int, str]]:
    """
    Find potential heading lines using regex.
    Returns: [(page_number, heading_text), ...]
    """
    candidates = []
    for p in pages:
        hits = []
        for line in p.text.splitlines():
            line = line.strip()
            if len(line) >= 4 and HEADING_LINE_RE.match(line):
                hits.append(line)
            if len(hits) >= max_per_page:
                break
        candidates.extend((p.page_number, h) for h in hits)
    return candidates

# -----------------------------------------------------------------
# LLM Title Filtering
# -----------------------------------------------------------------
SYSTEM_PROMPT = """You are a precise document structure analyzer. Return JSON:
{"titles": [{"title": "...", "regex_hint": "..."}, ...]}"""

def filter_titles_with_llm(candidates: List[Tuple[int, str]], client: OpenAI) -> List[TitleItem]:
    """Use LLM to identify true section headings from candidates."""
    user_prompt = "Candidates:\n" + "\n".join(
        f"{pg}\t{text}" for pg, text in candidates[:500]
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    data = json.loads(response.choices[0].message.content)
    return [TitleItem(**t) for t in data.get("titles", [])]

# -----------------------------------------------------------------
# Chunk by Titles
# -----------------------------------------------------------------
def chunk_by_titles(full_text: str, titles: List[TitleItem]) -> List[Dict[str, str]]:
    """Split document into chunks based on detected titles."""
    if not titles:
        return [{"title": "FULL_DOCUMENT", "body": full_text}]

    # Find title positions in text
    matches = []
    for t in titles:
        pattern = re.compile(rf"^\s*{re.escape(t.title)}\s*$", re.MULTILINE)
        for m in pattern.finditer(full_text):
            matches.append((m.start(), m.end(), t.title))

    matches.sort(key=lambda x: x[0])

    if not matches:
        return [{"title": "FULL_DOCUMENT", "body": full_text}]

    # Extract text between titles
    chunks = []
    for i, (start, end, title) in enumerate(matches):
        next_start = matches[i+1][0] if i+1 < len(matches) else len(full_text)
        body = full_text[end:next_start].strip()
        if body:
            chunks.append({"title": title, "body": body})

    return chunks

# -----------------------------------------------------------------
# Full Pipeline Example
# -----------------------------------------------------------------
def process_pdf_with_llm_titles(pdf_path: str, doc_id: str, rev_id: str):
    """Complete pipeline: PDF -> LLM Title Detection -> Enriched Chunks."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # 1. Extract text
    pages = extract_pdf_text(pdf_path)
    full_text = "\n".join(p.text for p in pages)
    print(f"PDF Loaded. Pages: {len(pages)}, Chars: {len(full_text)}")

    # 2. Detect heading candidates
    candidates = propose_heading_candidates(pages)
    print(f"Found {len(candidates)} heading candidates")

    # 3. Filter with LLM
    titles = filter_titles_with_llm(candidates, client)
    print(f"LLM identified {len(titles)} true section titles:")
    for t in titles[:10]:
        print(f"  - {t.title}")

    # 4. Chunk by titles
    chunks = chunk_by_titles(full_text, titles)
    print(f"Created {len(chunks)} chunks")

    return chunks

# Usage
# chunks = process_pdf_with_llm_titles(
#     pdf_path="DeepLearning_Book.pdf",
#     doc_id="deep_learning_book",
#     rev_id="2026-01-22"
# )
```

**Example Output:**
```
PDF Loaded. Pages: 1200, Chars: 2450000
Found 847 heading candidates
LLM identified 42 true section titles:
  - Preface
  - Chapter 1: Introduction
  - 1.1 Who Should Read This Book
  - 1.2 Historical Trends in Deep Learning
  ...
Created 42 chunks
```

---

## Chunk Enrichment

### What is Enrichment?

**Enrichment = signals on top of text**

Makes chunks:
- Searchable
- Auditable
- Rankable
- Quickly summarized

### Core Metadata Fields

| Field | Purpose | Example Value |
|-------|---------|---------------|
| `doc_id` | Document identity | `industrial_revolution_history.pdf` |
| `rev_id` | Version tracking | `2024-01-10` |
| `chunk_id` | Stable identity for deduplication & updates | `hash_45xy89kl` |
| `location` | Where in document | `p.12, chars 5400-6200` |
| `structure` | Heading hierarchy | `Chapter 3 > Energy > Coal Dependency` |
| `provenance` | Source tracking | `historysource.org - pdfplumber - 2024` |
| `summary` | Quick overview | `Industrial Revolution coal use and its impact` |

### Metadata Categories

#### 1. Core Metadata (Identity & Versioning)
- `doc_id`, `rev_id` -> traceable across versions
- `chunk_id` -> stable identity for deduplication & updates

#### 2. Contextual Anchors (Location in Document)
- `location` -> page #, char_start/char_end, bbox
- `structure` -> heading hierarchy (H1 > H2 > H3), section parent

### Enrichment Code Example

```python
import hashlib
from datetime import datetime

def enrich_chunk(chunk_text: str, doc_path: str, page_num: int,
                 char_start: int, char_end: int, section_path: str) -> dict:
    """
    Add metadata enrichment to a text chunk.
    """
    return {
        "text": chunk_text,
        "metadata": {
            "doc_id": doc_path,
            "rev_id": datetime.now().strftime("%Y-%m-%d"),
            "chunk_id": hashlib.md5(chunk_text.encode()).hexdigest()[:12],
            "location": f"p.{page_num}, chars {char_start}-{char_end}",
            "structure": section_path,
            "provenance": f"{doc_path} - pdfplumber - {datetime.now().year}",
            "char_count": len(chunk_text),
            "word_count": len(chunk_text.split()),
        }
    }

# Usage
enriched = enrich_chunk(
    chunk_text="Crohn's disease is an inflammatory bowel disease...",
    doc_path="crohns_guide.pdf",
    page_num=3,
    char_start=1200,
    char_end=1850,
    section_path="Overview > What is Crohn's Disease"
)

print(enriched["metadata"])
# {
#     'doc_id': 'crohns_guide.pdf',
#     'rev_id': '2026-01-20',
#     'chunk_id': 'a7f3b2c1d4e5',
#     'location': 'p.3, chars 1200-1850',
#     'structure': 'Overview > What is Crohn's Disease',
#     'provenance': 'crohns_guide.pdf - pdfplumber - 2026',
#     'char_count': 650,
#     'word_count': 98
# }
```

### Advanced Enrichment Functions

```python
import re
from typing import List, Dict

STOP_WORDS = {"the", "and", "to", "of", "a", "in", "for", "on", "is", "it",
              "that", "as", "with", "by", "or", "an", "are", "be", "from"}

def top_keywords(text: str, k: int = 6) -> List[str]:
    """Extract top-k keywords from text."""
    tokens = re.findall(r"[A-Za-z][A-Za-z\-]+", text.lower())
    freq = {}
    for t in tokens:
        if t not in STOP_WORDS and len(t) >= 3:
            freq[t] = freq.get(t, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:k]]

def mini_summary(text: str, max_words: int = 35) -> str:
    """Create a mini summary (first N words)."""
    words = " ".join(text.split())[:500].split()
    return " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")

def stable_chunk_id(text: str, breadcrumbs: List[str], rev_id: str) -> str:
    """Generate a stable hash-based chunk ID."""
    import hashlib
    base = f"{text[:200]}|{' > '.join(breadcrumbs)}|{rev_id}"
    return hashlib.blake2b(base.encode("utf-8"), digest_size=12).hexdigest()
```

---

## RAG Pipeline Integration

### Complete Pipeline: PDF -> Chunks -> Embeddings -> Search

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from sentence_transformers import SentenceTransformer
import numpy as np

# 1. Load PDF
loader = PyMuPDFLoader("document.pdf")
documents = loader.load()

# 2. Chunk with overlap
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", "!", "?"]
)
chunks = splitter.split_documents(documents)

# 3. Generate embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
texts = [chunk.page_content for chunk in chunks]
embeddings = model.encode(texts)

# 4. Search function
def search(query: str, top_k: int = 3):
    query_embedding = model.encode([query])
    similarities = np.dot(embeddings, query_embedding.T).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]

    return [(texts[i], similarities[i]) for i in top_indices]

# 5. Use with LLM
results = search("What are the symptoms?")
context = "\n".join([text for text, score in results])

# Send to LLM with context
prompt = f"Based on the following context, answer the question.\n\nContext:\n{context}\n\nQuestion: What are the symptoms?"
```

---

## Quick Reference Card

### Strategy Selection Flowchart

```
+-------------------------------------------------------------+
|                 CHUNKING DECISION TREE                      |
+-------------------------------------------------------------+
| 1. Is speed critical?                                       |
|    YES -> Fixed chunking (no overlap)                       |
|    NO  -> Continue...                                       |
+-------------------------------------------------------------+
| 2. Do answers span multiple sections?                       |
|    YES -> Overlapping (20-30%)                              |
|    NO  -> Continue...                                       |
+-------------------------------------------------------------+
| 3. Is the document well-structured (headers, sections)?     |
|    YES -> Semantic/Layout-aware chunking                    |
|    NO  -> LLM-assisted chunking                             |
+-------------------------------------------------------------+
| 4. Is accuracy critical for production?                     |
|    YES -> LLM-assisted + enrichment                         |
|    NO  -> Start with 500-800 tokens + 10-20% overlap        |
+-------------------------------------------------------------+
```

### Recommended Starting Parameters

```python
# Default configuration for most use cases
chunk_size = 500      # tokens (or ~2000 chars)
chunk_overlap = 100   # 20% overlap
separators = ["\n\n", "\n", ".", "!", "?"]

# For RAG/QA systems
chunk_size = 800
chunk_overlap = 200   # 25% overlap

# For summarization
chunk_size = 1500
chunk_overlap = 300   # Keep more context
```

### Chunking Quick Reference

```
+-------------------------------------------------------------+
|                    CHUNKING CHEAT SHEET                      |
+-------------------------------------------------------------+
| Simple text       -> Fixed, no overlap                       |
| QA/RAG systems    -> 500-800 tokens, 20% overlap            |
| Long documents    -> Semantic chunking with LLM              |
| Structured docs   -> Layout-aware (headers/sections)         |
| Messy/scanned     -> unstructured library                    |
+-------------------------------------------------------------+
```

---

## Related Files

- `llm_api_setup.md` - LLM API configuration
- `pdf_extraction.md` - PDF parsing with pdfplumber, PyMuPDF, OCR
- `function_calling.md` - Function calling and tools
- `structured_output.md` - Pydantic validation and JSON output

---

## See Also

**Prerequisites**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Clean text before chunking for better results
- [PDF Extraction](pdf_extraction.md) - Getting raw text from PDFs that needs chunking

**Related Concepts**
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Converting chunks to vectors for semantic search
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - Context window and token limits that drive chunking decisions
- [Text Vectorization](../../nlp-classical/reference/text_vectorization.md) - Classical approaches to representing text chunks

**Advanced Topics**
- [RAG Architectures](../../rag-retrieval/reference/rag_architectures.md) - How chunks flow through retrieval pipelines
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Fitting chunks into prompts effectively
- [Hybrid Search](../../rag-retrieval/reference/hybrid_search.md) - Using chunks with both keyword and semantic search

---

## Changelog

- **2026-01**: Initial version from Hebrew University AI Engineering Lecture 2
- **2026-01**: Added advanced chunking strategies and chunk enrichment
- **2026-01-22**: Added LLM-Assisted PDF Title Extraction section
