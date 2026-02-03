# RAG Architectures & Variants

> **Source**: Hebrew University AI Engineering Course - Lecture 4
> **Topic**: RAG Variants, Pipeline Evolution, Production Patterns
> **Lecturer**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [Overview](#overview)
2. [RAG Background & Origins](#rag-background--origins)
3. [Why RAG?](#why-rag)
4. [RAG vs Fine-Tuning](#rag-vs-fine-tuning-when-to-use-which)
5. [RAG Use Cases by Industry](#rag-use-cases-by-industry)
6. [The RAG Flow: Two Stages](#the-rag-flow-two-stages)
7. [Core Mechanics](#core-mechanics-chunking-embedding--storage)
8. [Runtime Query Flow](#runtime-query-flow)
9. [RAG Pipeline Evolution](#overview-rag-pipeline-evolution)
10. [Basic RAG Pipeline](#basic-rag-pipeline)
11. [Query Rewriting](#query-rewriting)
12. [ReAct Agent + RAG](#react-agent--rag)
13. [Multi-hop Retrieval](#multi-hop-retrieval)
14. [Multi-vector Retrieval](#multi-vector-retrieval)
15. [Streaming RAG](#streaming-rag)
16. [Comprehensive Variants Comparison](#comprehensive-variants-comparison)
17. [Production RAG Project Structure](#production-rag-project-structure)
18. [Production Considerations](#production-considerations)
19. [Best Practices & Pitfalls](#best-practices--pitfalls)
20. [LangChain Version Compatibility](#langchain-version-compatibility)
21. [Further Resources](#further-resources)

---

## Overview

RAG (Retrieval-Augmented Generation) is a hybrid architecture that combines two components:

1. **Retriever**: Fetches relevant documents or chunks from a knowledge base
2. **Generator**: Uses a language model (e.g., GPT, Claude) to generate an answer grounded in the retrieved documents

```
+-------------------------------------------------------------------------+
|                         RAG ARCHITECTURE FLOW                            |
+-------------------------------------------------------------------------+
|                                                                          |
|   User Query                  Retriever              Generator (LLM)     |
|  +---------------+         +---------------+        +------------------+ |
|  | "What are    |         | Fetches 3     |        | Composes answer  | |
|  | symptoms of  |   ->    | top-matching  |   ->   | using query +    | |
|  | Crohn's?"    |         | medical docs  |        | context chunks   | |
|  +---------------+         +---------------+        +------------------+ |
|                                                                          |
+-------------------------------------------------------------------------+
```

### Academic Foundation

> **Paper**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
> **Authors**: Lewis et al. (Facebook AI Research), 2020
> **Link**: https://arxiv.org/pdf/2005.11401

The RAG architecture was designed to improve **factual accuracy** in knowledge-intensive tasks by grounding responses in retrieved documents.

---

## RAG Background & Origins

### What is RAG?

RAG (Retrieval-Augmented Generation) is a hybrid architecture that:
- **Retrieves** relevant documents from a knowledge base at runtime
- **Augments** the LLM's context with this information
- **Generates** grounded, factual responses

This approach solves key limitations of standalone LLMs.

---

## Why RAG?

### Problem: LLM Limitations

| Limitation | Description | Impact |
|------------|-------------|--------|
| **Knowledge Cutoff** | Once trained, LLM information is frozen (e.g., GPT-3.5 cutoff: Sep 2021) | Cannot answer about recent events |
| **Private Data** | Enterprise applications require internal/confidential data LLMs never saw | Cannot use proprietary knowledge |
| **Hallucination** | LLMs generate confident but incorrect information | Erodes trust in high-stakes domains (healthcare, law) |

### How RAG Solves It

RAG dynamically pulls relevant context from external or private sources **at runtime**:

| Benefit | How RAG Achieves It |
|---------|---------------------|
| **Grounded Responses** | Retrieves from curated documents -> reduces hallucination, boosts factual accuracy |
| **Secure Integration** | Access secure internal knowledge bases without retraining the model |
| **Personalization** | Inject task-specific or user-specific context -> more relevant, situationally aware output |

---

## RAG vs Fine-Tuning: When to Use Which?

### Decision Matrix

|                    | Dynamic Data | Private Knowledge | Offline Use | Static Tasks |
|--------------------|:------------:|:-----------------:|:-----------:|:------------:|
| **RAG**            | Yes          | Yes               | No          | No           |
| **Fine-Tuning**    | No           | No                | Yes         | Yes          |

### Detailed Comparison

| Aspect | RAG | Fine-Tuned LLMs |
|--------|-----|-----------------|
| **Goal** | Augment general LLM with up-to-date, domain-specific knowledge at runtime | Adapt base LLM to perform well on specific task/domain |
| **Ideal For** | Changing/proprietary data, high factual accuracy, real-time responses | Narrow repetitive tasks, latency-critical, static data |
| **Strengths** | No retraining needed, lightweight, adaptable | Lower latency, better for static knowledge, edge deployment |
| **Weakness** | Requires retrieval infrastructure, added latency | Expensive to retrain, knowledge frozen at training time |

### Decision Flowchart

```
+-------------------------------------------------------------+
|              SHOULD I USE RAG OR FINE-TUNING?               |
+-------------------------------------------------------------+
|                                                             |
|  Does your knowledge change frequently?                     |
|     YES -> RAG                                              |
|     NO  |                                                   |
|         v                                                   |
|  Is the data proprietary/private?                           |
|     YES -> RAG (don't bake secrets into model weights!)     |
|     NO  |                                                   |
|         v                                                   |
|  Need to run offline or on edge devices?                    |
|     YES -> Fine-Tuning                                      |
|     NO  |                                                   |
|         v                                                   |
|  Is the task narrow and repetitive?                         |
|     YES -> Fine-Tuning                                      |
|     NO  -> RAG (more flexible)                              |
|                                                             |
+-------------------------------------------------------------+
```

---

## RAG Use Cases by Industry

| Industry | Use Case | Why RAG? |
|----------|----------|----------|
| **Legal** | Access relevant case law and clauses | Documents change, need citations |
| **Medical** | Pull recent clinical guidelines or lab data | Guidelines updated frequently |
| **Customer Support** | Retrieve real-time product/troubleshooting docs | Product info changes constantly |
| **Enterprise** | Search across internal wikis or compliance docs | Private, proprietary knowledge |
| **Finance** | Query regulatory documents, market reports | Real-time data critical |

---

## The RAG Flow: Two Stages

```
+-------------------------------------------------------------+
|                    INDEXING STAGE (Offline)                  |
+-------------------------------------------------------------+
|                                                             |
|   Parse  ->  Chunk  ->  Embed  ->  Store                    |
|   (PDF)     (500t)    (384d)    (FAISS/Chroma)             |
|                                                             |
+-------------------------------------------------------------+
|                    RUNTIME STAGE (Online)                    |
+-------------------------------------------------------------+
|                                                             |
|   Query  ->  Retrieve  ->  Inject  ->  Generate             |
|   (user)    (top-k)      (prompt)   (LLM)                   |
|                                                             |
+-------------------------------------------------------------+
```

---

## Core Mechanics: Chunking, Embedding & Storage

### Chunking Methods

| Method | Description | Use When |
|--------|-------------|----------|
| **Fixed-size** | Equal-length chunks (e.g., 500 tokens) | Simple documents, consistent structure |
| **Overlapping** | Sliding window with overlap (e.g., 100 token overlap) | Preserve context at boundaries |
| **Semantic (GPT-based)** | Chunks aligned to logical/semantic boundaries via LLM | Complex documents, need meaning preservation |

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Fixed-size chunking
splitter_fixed = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=0  # No overlap
)

# Overlapping chunks (RECOMMENDED for most cases)
splitter_overlap = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100  # 20% overlap preserves context
)

# Semantic chunking via markdown headers
from langchain.text_splitter import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]
splitter_semantic = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
```

### Embedding Models Comparison

| Model | Dimensions | Speed | Best For |
|-------|------------|-------|----------|
| **MiniLM (all-MiniLM-L6-v2)** | 384 | Fast | Quick prototypes, limited resources |
| **E5-base (intfloat/e5-base-v2)** | 768 | Medium | Instruction-tuned retrieval and reranking |
| **BGE-base (BAAI/bge-base-en-v1.5)** | 768 | Medium | Balanced embedding + cross-encoding |

```python
from langchain_community.embeddings import HuggingFaceEmbeddings

# MiniLM - Lightweight and fast (384d)
embeddings_mini = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# E5-base - Instruction-tuned for retrieval
embeddings_e5 = HuggingFaceEmbeddings(model_name="intfloat/e5-base-v2")

# BGE-base - Balanced performance
embeddings_bge = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
```

### Indexing Best Practices

1. **Use cosine similarity** for normalized vectors
2. **Attach metadata** (title, section name, date) for smart filtering
3. **Clean and normalize** inputs before chunking
4. **Test different chunk sizes** (250-1000 tokens typical range)
5. **Use overlap** (10-20%) to preserve context at boundaries

---

## Runtime Query Flow

### Step-by-Step Process

```python
def rag_query(user_query: str, vectorstore, llm, k: int = 3) -> str:
    """
    Complete RAG runtime flow.

    Steps:
    1. Embed query using SAME model as corpus
    2. Search vector store for top-k relevant chunks
    3. Combine query + chunks into prompt
    4. Pass to LLM -> generate grounded answer
    """
    # Step 1-2: Retrieve
    docs = vectorstore.similarity_search(user_query, k=k)

    # Step 3: Inject into prompt
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = f"""Given the following context:
{context}

Answer the question: {user_query}

Instructions:
- Answer using ONLY the provided context
- If the context doesn't contain the answer, say "I don't have enough information"
- Cite which part of the context supports your answer
"""

    # Step 4: Generate
    return llm.invoke(prompt)
```

### Prompt Formatting Best Practices

| Practice | Why |
|----------|-----|
| Use clear instructions | "Answer using only the provided context" |
| Highlight chunk boundaries | Helps LLM distinguish between sources |
| Control total prompt length | Stay within context limits |
| Request citations | Improves grounding, enables verification |

---

## Overview: RAG Pipeline Evolution

### From Simple to Advanced

```
+-------------------------------------------------------------------------+
|                        RAG ARCHITECTURE EVOLUTION                        |
+-------------------------------------------------------------------------+
|                                                                          |
|  Level 1: Basic RAG                                                      |
|  +-----------+    +-----------+    +-----------+    +-----------+        |
|  |  Query    | -> | Retrieve  | -> |  Concat   | -> | Generate  |        |
|  +-----------+    +-----------+    +-----------+    +-----------+        |
|                                                                          |
|  Level 2: Query Rewrite                                                  |
|  +-----------+    +-----------+    +-----------+    +-----------+        |
|  |  Query    | -> | Rewrite   | -> | Retrieve  | -> | Generate  |        |
|  +-----------+    +-----------+    +-----------+    +-----------+        |
|                                                                          |
|  Level 3: Conversational RAG                                             |
|  +-----------+    +-----------+    +-----------+    +-----------+        |
|  |  Query    | -> |+ Memory   | -> | Retrieve  | -> | Generate  |        |
|  +-----------+    +-----+-----+    +-----------+    +-----+-----+        |
|                         |                               |                |
|                         +--------- Update --------------+                |
|                                                                          |
|  Level 4: Agent + RAG (ReAct)                                           |
|  +-----------+    +-----------+    +-----------+    +-----------+        |
|  |  Query    | -> | Reason    | <> |  Action   | -> | Answer    |        |
|  +-----------+    +-----------+    |(Retrieve) |    +-----------+        |
|                                    +-----------+                         |
|                                                                          |
|  Level 5: Multi-hop RAG                                                  |
|  +-----------+    +-----------+    +-----------+    +-----------+        |
|  |  Query    | -> |Retrieve 1 | -> |Retrieve 2 | -> |Synthesize |        |
|  +-----------+    +-----------+    +-----------+    +-----------+        |
|                                                                          |
+-------------------------------------------------------------------------+
```

### When to Use Which?

| Architecture | Use Case | Complexity | Latency |
|--------------|----------|------------|---------|
| **Basic RAG** | Simple Q&A, docs lookup | Low | Low |
| **Query Rewrite** | Ambiguous queries, vocab mismatch | Low | Medium |
| **Conversational** | Multi-turn chat, follow-ups | Medium | Medium |
| **ReAct Agent** | Complex reasoning, tool use | High | High |
| **Multi-hop** | Multi-step facts, comparisons | High | High |

---

## Basic RAG Pipeline

### Minimal Working Example

```python
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

# -----------------------------------------------------------------
# Step 1: Create Vector Store
# -----------------------------------------------------------------
documents = [
    "Crohn's disease is a chronic inflammatory bowel disease.",
    "Common complications include strictures, fistulas, and malnutrition.",
    "Patients often require long-term medication and occasional surgery.",
]
embedding_fn = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_texts(texts=documents, embedding=embedding_fn)

# -----------------------------------------------------------------
# Step 2: RAG Function
# -----------------------------------------------------------------
def rag_qa(query: str, k: int = 3) -> str:
    """Retrieve top-k documents and generate answer."""
    docs = vectorstore.similarity_search(query, k=k)
    context = "\n".join(doc.page_content for doc in docs)

    llm = ChatOpenAI(temperature=0.3)
    prompt = f"""Given the following context:
{context}

Answer the question: {query}"""

    response = llm.invoke(prompt)
    return response.content

# -----------------------------------------------------------------
# Step 3: Use
# -----------------------------------------------------------------
answer = rag_qa("What are complications of Crohn's disease?")
print(answer)
```

---

## Query Rewriting

### Why Rewrite Queries?

| Problem | Example | Solution |
|---------|---------|----------|
| **Vocabulary mismatch** | User says "stomach problems", docs say "gastrointestinal" | LLM expands terms |
| **Vague query** | "What happened?" | LLM adds context from conversation |
| **Typos/informal** | "wat is krohns" | LLM normalizes |

### Implementation

```python
from langchain_openai import ChatOpenAI
from langchain_classic.prompts import PromptTemplate

def rewrite_query(original_query: str, context: str = "") -> str:
    """
    Rewrite user query for improved retrieval.

    Args:
        original_query: Raw user question
        context: Optional conversation context

    Returns:
        Optimized query string for vector search
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    prompt = PromptTemplate.from_template(
        "Rewrite the following question for better retrieval.\n"
        "- Expand abbreviations\n"
        "- Add synonyms for key terms\n"
        "- Make it more specific if context helps\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{query}\n\n"
        "Rewritten query:"
    )

    result = llm.invoke(prompt.format(query=original_query, context=context))
    return result.content

# -----------------------------------------------------------------
# Usage in RAG Pipeline
# -----------------------------------------------------------------
user_query = "What legislation affected insulin pricing?"

# First retrieval for context
docs = vectorstore.similarity_search(user_query, k=2)
context = " ".join(doc.page_content for doc in docs)

# Rewrite with context
rewritten = rewrite_query(user_query, context)
print(f"Original: {user_query}")
print(f"Rewritten: {rewritten}")
# -> "What U.S. federal legislation or laws affected insulin medication pricing for Medicare patients?"

# Final retrieval with better query
final_docs = vectorstore.similarity_search(rewritten, k=3)
```

### When NOT to Rewrite

- Simple factual queries ("What is X?")
- Queries already specific enough
- When latency is critical (adds ~500ms)

---

## ReAct Agent + RAG

### What is ReAct?

**Re**asoning + **Act**ing = Agent that thinks step-by-step and uses tools.

ReAct is a framework that lets language models not only generate answers but also **decide when to take actions** (e.g., query a retriever) and **reason about what to do next**.

Combined with RAG, it empowers models to:
- Think step-by-step
- Call tools (retriever, calculator, APIs)
- Incorporate retrieved knowledge mid-thought

```
+------------------------------------------------------------------+
|                      ReAct LOOP                                   |
+------------------------------------------------------------------+
|                                                                   |
|  1. THOUGHT: "I need to find information about X"                |
|       |                                                          |
|       v                                                          |
|  2. ACTION: Call tool (search, retrieve, calculate)              |
|       |                                                          |
|       v                                                          |
|  3. OBSERVATION: Tool returns result                             |
|       |                                                          |
|       v                                                          |
|  4. THOUGHT: "Now I know X, but I also need Y"                   |
|       |                                                          |
|       v                                                          |
|  5. ACTION: Call another tool...                                 |
|       |                                                          |
|       v                                                          |
|  ... (repeat until answer is complete)                           |
|       |                                                          |
|       v                                                          |
|  N. FINAL ANSWER: Synthesized response                           |
|                                                                   |
+------------------------------------------------------------------+
```

### When to Use / Avoid

| When to Use | Avoid When |
|-------------|------------|
| Queries require tool-use decision-making | Task is simple (direct factual questions) |
| Complex or multi-hop queries | Can't afford multiple model calls per query |
| Unclear whether external retrieval is needed | Cost- or latency-sensitive cases |

### Real-World Use Cases

| Domain | Example Query |
|--------|---------------|
| **Financial Analyst** | "Which insulin companies dropped prices and by how much?" |
| **Scientific Assistant** | "Summarize Crohn's treatments introduced in 2023." |
| **Legal Bot** | "Was there a new law about insulin pricing last year?" |

### Cost & Latency

| Aspect | Impact |
|--------|--------|
| **Latency** | High - iterative reasoning + multiple tool invocations |
| **Cost** | Very High - may invoke LLM and retriever multiple times |

### Implementation

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

# -----------------------------------------------------------------
# Step 1: Define Retriever Tool
# -----------------------------------------------------------------
@tool
def insight_search(query: str) -> str:
    """
    Searches the document base for medical information.
    Answer ONLY using the retrieved documents.
    If no relevant documents found, return 'NO_RESULTS'.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(query)
    if not docs:
        return "NO_RESULTS"
    return "\n\n".join(d.page_content for d in docs)

# -----------------------------------------------------------------
# Step 2: Create Agent
# -----------------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

agent = create_agent(
    model=llm,
    tools=[insight_search],
    system_prompt=(
        "You are a medical assistant.\n"
        "- Use the tool `insight_search` whenever needed.\n"
        "- Answer ONLY based on retrieved documents.\n"
        "- If the documents do not contain the answer, say: "
        "'I don't know based on the available documents.'"
    ),
)

# -----------------------------------------------------------------
# Step 3: Query
# -----------------------------------------------------------------
query = "What are the insulin pricing changes in 2023?"

response = agent.invoke({
    "messages": [{"role": "user", "content": query}]
})

print(response["messages"][-1].content)
```

### When to Use ReAct vs Simple RAG

| Use ReAct When | Use Simple RAG When |
|----------------|---------------------|
| Multiple tools needed | Single knowledge base |
| Complex reasoning | Direct Q&A |
| Multi-step problems | Simple lookup |
| Need explainable steps | Latency is critical |

---

## Multi-hop Retrieval

### What is Multi-hop?

A RAG technique where answering a question requires **chaining multiple pieces of evidence from different documents**. It simulates step-by-step reasoning, where the output of one retrieval guides the next.

**Example:** "How did U.S. legislation affect insulin pricing?"
- Hop 1: Find legislation about insulin -> "Inflation Reduction Act"
- Hop 2: Find what the Act did -> "$35 cap for Medicare"
- Synthesize: Combine both facts into coherent answer

### When to Use / Avoid

| When to Use | Avoid When |
|-------------|------------|
| Question requires combining facts from multiple places | Single-hop queries suffice |
| Complex queries: reasoning, comparison, cause/effect | Latency needs to stay <1s (voice assistants) |
| Knowledge graphs or large corpora with distributed info | |

### Real-World Use Cases

| Domain | Example Query |
|--------|---------------|
| **Health** | "How did U.S. legislation impact insulin pricing and patient outcomes?" |
| **Education** | "Which Crohn's complications lead to surgery, and what are the outcomes?" |
| **News** | "What events preceded Eli Lilly's price reduction?" |

### Implementation

```python
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI

# -----------------------------------------------------------------
# Setup
# -----------------------------------------------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4o-mini", temperature=0.3),
    retriever=vectorstore.as_retriever(search_kwargs={"k": 2}),
    chain_type="stuff"
)

# -----------------------------------------------------------------
# Multi-hop Query
# -----------------------------------------------------------------
def multi_hop_qa(question: str) -> str:
    """
    Decompose complex question into sub-questions,
    retrieve for each, then synthesize.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    # Step 1: First retrieval
    first_answer = qa_chain.run("What legislation affected insulin pricing?")
    print("Hop 1:", first_answer)

    # Step 2: Follow-up retrieval based on first answer
    second_answer = qa_chain.run("What did the Inflation Reduction Act do?")
    print("Hop 2:", second_answer)

    # Step 3: Synthesize
    final_prompt = f"""Using this information:
- {first_answer}
- {second_answer}

Summarize: {question}"""

    final = llm.invoke(final_prompt)
    return final.content

# -----------------------------------------------------------------
# Usage
# -----------------------------------------------------------------
answer = multi_hop_qa("How did U.S. legislation affect insulin pricing?")
print("\nFinal Answer:", answer)
```

### Automatic Sub-question Decomposition

```python
def decompose_question(question: str) -> list[str]:
    """Use LLM to break complex question into sub-questions."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = f"""Break this complex question into 2-3 simpler sub-questions
that can be answered independently:

Question: {question}

Return as numbered list:
1.
2.
3."""

    result = llm.invoke(prompt)
    # Parse numbered list...
    return [line.strip() for line in result.content.split("\n") if line.strip()]
```

---

## Multi-vector Retrieval

### Concept

A technique where each document or passage is represented by **multiple dense vectors**, capturing different semantic aspects or subcomponents (e.g., title, body, metadata). This improves retrieval recall and relevance, especially for complex or multi-faceted queries.

Embed **different parts of documents separately** for finer-grained search:
- Title -> short, keyword-rich
- Body -> detailed content
- Summary -> condensed meaning

### When to Use / Avoid

| When to Use | Avoid When |
|-------------|------------|
| Documents have multiple relevant fields (FAQ title + answer) | Corpus is simple or short-form (short notes) |
| Retrieval needs to match varied query phrasings | Storage space is limited (index size grows) |
| Complex document types (reports, EHRs, scientific papers) | |

### Implementation

```python
# -----------------------------------------------------------------
# Create vectors with metadata tags
# -----------------------------------------------------------------
texts = [
    "Insulin Price Cap",  # title
    "In March 2023, the U.S. government capped insulin prices at $35 for Medicare seniors.",  # body
    "Crohn's Complications",  # title
    "Common complications of Crohn's include strictures, fistulas, and malnutrition.",  # body
    "Eli Lilly Insulin",  # title
    "Eli Lilly reduced prices of insulin in 2023, including Humalog.",  # body
]

metadatas = [
    {"source": "title"}, {"source": "body"},
    {"source": "title"}, {"source": "body"},
    {"source": "title"}, {"source": "body"},
]

vectorstore = FAISS.from_texts(
    texts=texts,
    embedding=embedding_fn,
    metadatas=metadatas
)

# -----------------------------------------------------------------
# Query with k=4 to get both titles and bodies
# -----------------------------------------------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4o-mini", temperature=0.3),
    retriever=vectorstore.as_retriever(search_kwargs={"k": 4})
)

answer = qa_chain.run("Which company lowered insulin prices and why?")
```

### Advanced: Hypothetical Document Embeddings (HyDE)

```python
def hyde_retrieve(query: str, k: int = 3):
    """
    Generate hypothetical answer, embed it, use for retrieval.
    Often finds better matches than query alone.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)

    # Generate hypothetical document that would answer the query
    hypothetical = llm.invoke(
        f"Write a short paragraph that would perfectly answer: {query}"
    ).content

    # Embed the hypothetical answer
    hyp_embedding = embedding_fn.embed_query(hypothetical)

    # Search with hypothetical embedding
    docs = vectorstore.similarity_search_by_vector(hyp_embedding, k=k)
    return docs
```

---

## Streaming RAG

### What is Streaming RAG?

Streaming RAG combines retrieval-augmented generation with **token-by-token streaming output** from the LLM. Rather than waiting for the full response, the model begins generating output as soon as it retrieves relevant context - improving responsiveness and enabling real-time UX.

**How It Works:**
1. Retrieval is done before generation as in standard RAG
2. A streaming-capable LLM (e.g., OpenAI's `stream=True`) begins generating output incrementally
3. Can be integrated into UIs like chatbots, notebooks, or real-time dashboards

### When to Use / Avoid

| When to Use | Avoid When |
|-------------|------------|
| Real-time interactive apps (chat, copilots) | Output quality must be fully validated before display |
| Long-form answers where early visibility helps | No streaming UI/UX exists (static reports) |
| Progressive rendering systems (Web apps) | |

### Why Streaming?

| Without Streaming | With Streaming |
|-------------------|----------------|
| User waits 5-10s for full response | First tokens appear in <1s |
| Feels slow, unresponsive | Feels fast, engaging |
| All-or-nothing display | Progressive rendering |

### Implementation

```python
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
from langchain_classic.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# -----------------------------------------------------------------
# Configure Streaming LLM
# -----------------------------------------------------------------
streaming_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()]  # Print tokens as they arrive
)

# -----------------------------------------------------------------
# Streaming RAG Chain
# -----------------------------------------------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=streaming_llm,
    retriever=vectorstore.as_retriever()
)

print("Assistant:", end=" ")
qa_chain.run("What is Streaming RAG and why is it useful?")
# Tokens print one by one as generated
```

### Custom Streaming Handler

```python
from langchain_core.callbacks import BaseCallbackHandler

class CustomStreamHandler(BaseCallbackHandler):
    """Custom handler for streaming to web UI."""

    def __init__(self, websocket):
        self.websocket = websocket

    def on_llm_new_token(self, token: str, **kwargs):
        # Send each token to frontend
        self.websocket.send({"type": "token", "content": token})

    def on_llm_end(self, response, **kwargs):
        self.websocket.send({"type": "done"})
```

---

## Comprehensive Variants Comparison

> **Which RAG variant best fits your use case?**

| Variant | Latency | Cost | When to Use | Avoid When |
|---------|---------|------|-------------|------------|
| **Query Rewrite** | Medium | Medium | Vague, short, or conversational queries; chatbots, voice assistants | Queries already precise; tight latency constraints |
| **Conversational** | High | High | Prior turns matter (chatbots, virtual assistants, tutoring, medical Q&A) | One-off queries; context history isn't important |
| **ReAct + RAG** | High | Very High | Reasoning required before deciding to retrieve (multi-step decision workflows) | Factual or short queries; cost- or latency-sensitive |
| **Multi-hop** | High | High | Chaining multiple facts required (cause-effect, legislation impact analysis) | Single retrieval hop is enough; voice-based systems |
| **Multi-vector** | Medium | Medium-High | Documents contain multiple fields (title/body); improves recall | Docs are short/simple; index storage is constrained |
| **Streaming RAG** | Low | Medium | Need fast user feedback (real-time chat, dashboards, live notebooks) | Output must be fully verified before display |

### Quick Decision Guide

```
+-------------------------------------------------------------------------+
|                    RAG VARIANT SELECTION FLOWCHART                       |
+-------------------------------------------------------------------------+
|                                                                          |
|  Is your query vague or conversational?                                  |
|     YES -> Query Rewrite                                                 |
|     NO  |                                                                |
|         v                                                                |
|  Do you need multi-turn context?                                         |
|     YES -> Conversational RAG                                            |
|     NO  |                                                                |
|         v                                                                |
|  Does the query require reasoning before retrieval?                      |
|     YES -> ReAct + RAG                                                   |
|     NO  |                                                                |
|         v                                                                |
|  Do you need to combine facts from multiple documents?                   |
|     YES -> Multi-hop Retrieval                                           |
|     NO  |                                                                |
|         v                                                                |
|  Do your documents have multiple important fields?                       |
|     YES -> Multi-vector Retrieval                                        |
|     NO  |                                                                |
|         v                                                                |
|  Do you need instant user feedback?                                      |
|     YES -> Streaming RAG                                                 |
|     NO  -> Basic RAG                                                     |
|                                                                          |
+-------------------------------------------------------------------------+
```

---

## Production RAG Project Structure

### Recommended File Structure

```
my_rag_project/
+-- build_rag.py          # Index construction
+-- chat_rag.py           # Interactive chat
+-- eval_rag.py           # Evaluation suite
+-- config.py             # Settings, constants
+-- data/                 # Raw documents
|   +-- *.txt, *.pdf
+-- rag_index/            # Vector store (persistent)
|   +-- chroma_db/ or faiss_index/
+-- local_data/           # Memory stores, caches
+-- tests/                # Unit tests
+-- requirements.txt
```

### build_rag.py Pattern

```python
"""
Builds knowledge base from sources, creates vector index.

Usage:
  export OPENAI_API_KEY=...
  python build_rag.py
"""
import pathlib, shutil
from typing import List
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

DATA_DIR = pathlib.Path("./data")
INDEX_DIR = "./rag_index"
COLLECTION = "my_knowledge_base"

def load_documents() -> List[Document]:
    """Load all documents from DATA_DIR."""
    docs = []
    for f in DATA_DIR.glob("*.txt"):
        text = f.read_text(encoding="utf-8")
        docs.append(Document(
            page_content=text,
            metadata={"source": f.name, "path": str(f)}
        ))
    return docs

def build_index(docs: List[Document]):
    """Chunk, embed, and persist to vector store."""
    persist_path = pathlib.Path(INDEX_DIR).resolve()

    # Clean rebuild
    if persist_path.exists():
        shutil.rmtree(persist_path)

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)

    # Embed and store
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=str(persist_path),
        collection_name=COLLECTION,
    )
    vectordb.persist()
    print(f"Built index: {len(chunks)} chunks -> {persist_path}")

def smoke_test():
    """Quick verification that retrieval works."""
    vectordb = Chroma(
        embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory=str(pathlib.Path(INDEX_DIR).resolve()),
        collection_name=COLLECTION,
    )
    docs = vectordb.similarity_search("test query", k=3)
    print(f"Smoke test: retrieved {len(docs)} docs")
    for d in docs:
        print(f"  - {d.metadata.get('source')}: {d.page_content[:50]}...")

if __name__ == "__main__":
    docs = load_documents()
    build_index(docs)
    smoke_test()
```

### chat_rag.py Pattern

```python
"""
Interactive chat with RAG knowledge base.

Usage:
  python chat_rag.py
"""
import pathlib, sys
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

INDEX_DIR = "./rag_index"
COLLECTION = "my_knowledge_base"

SYSTEM_PROMPT = """You are a helpful assistant.
- Answer ONLY based on the provided CONTEXT.
- If context is insufficient, say so.
- Keep answers concise (<=6 bullets).
- Add citations [1], [2] mapping to sources."""

def ensure_index():
    path = pathlib.Path(INDEX_DIR).resolve()
    if not path.exists():
        print("No index. Run: python build_rag.py")
        sys.exit(1)

def make_components():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectordb = Chroma(
        embedding_function=embeddings,
        persist_directory=str(pathlib.Path(INDEX_DIR).resolve()),
        collection_name=COLLECTION,
    )
    return vectordb.as_retriever(search_kwargs={"k": 4}), ChatOpenAI(model="gpt-4o-mini")

def answer(retriever, llm, question: str) -> str:
    docs = retriever.invoke(question)
    context = "\n\n".join(
        f"[{i+1}] {d.metadata.get('source')}\n{d.page_content}"
        for i, d in enumerate(docs)
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "CONTEXT:\n{context}\n\nQUESTION: {question}")
    ])
    return llm.invoke(prompt.invoke({"context": context, "question": question})).content

def main():
    ensure_index()
    retriever, llm = make_components()
    print("RAG Chat (type 'exit' to quit)")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        print(f"\nAssistant:\n{answer(retriever, llm, q)}")

if __name__ == "__main__":
    main()
```

---

## Production Considerations

### Caching Retrievals

Reduces latency and cost, especially for frequently asked queries.

```python
from functools import lru_cache
import hashlib

def normalize_query(query: str) -> str:
    """Normalize query for better cache hit rate."""
    return query.lower().strip()

@lru_cache(maxsize=1000)
def cached_retrieve(query_hash: str, k: int = 5):
    """Cache retrieval results by query hash."""
    # Actual retrieval logic here
    return retriever.invoke(query_hash)

def retrieve_with_cache(query: str, k: int = 5):
    normalized = normalize_query(query)
    query_hash = hashlib.md5(normalized.encode()).hexdigest()
    return cached_retrieve(query_hash, k)
```

| Caching Strategy | Best For |
|------------------|----------|
| **LRU Cache** | In-memory, single process |
| **Redis** | Distributed, multi-process |
| **Cache both** | retrieval outputs AND final answers if stable |

### Dynamic Chunk Sizing

One-size-fits-all chunking can either lose context or exceed token limits.

| Strategy | When to Use |
|----------|-------------|
| **Heading-based** | Structured documents (Markdown, HTML) |
| **Semantic chunking** | Long documents needing meaning preservation |
| **Recursive splitting** | Oversize content that needs guaranteed max size |

```python
# Dynamic chunk size based on document type
def get_chunk_size(doc_type: str) -> tuple[int, int]:
    """Return (chunk_size, overlap) based on document type."""
    configs = {
        "technical": (1000, 200),  # Larger chunks for technical docs
        "faq": (300, 50),          # Smaller for Q&A pairs
        "legal": (500, 100),       # Medium for legal documents
        "default": (500, 100),
    }
    return configs.get(doc_type, configs["default"])
```

### Metadata-Based Filtering

Improve retrieval precision in large, heterogeneous corpora.

```python
# ChromaDB example with metadata filtering
results = vectorstore.similarity_search(
    query="insulin pricing policy",
    k=5,
    filter={
        "document_type": "clinical",
        "department": "legal",
        "date_range": {"$gte": "2023-01-01"}
    }
)
```

| Filter Type | Example |
|-------------|---------|
| **Document type** | `document_type="clinical"` |
| **Department** | `department="legal"` |
| **Date range** | `date_range={"$gte": "2023-01-01"}` |
| **Author/version** | `author="Dr. Smith"`, `version=2` |

### Production Best Practice Summary

| Practice | Why |
|----------|-----|
| Combine semantic retrieval + metadata filters | Hybrid search for precision |
| Monitor query latency and cache hit rate | Continuous optimization |
| Test with real queries from logs | Realistic evaluation |

---

## Best Practices & Pitfalls

### Best Practices

| Category | Practice |
|----------|----------|
| **Retrieval** | Always verify retrieval before blaming LLM |
| **Chunking** | Use 500-1000 char chunks with 10-20% overlap |
| **Prompts** | Explicitly instruct "answer ONLY from context" |
| **Evaluation** | Test with diverse queries, including edge cases |
| **Memory** | Set max_token_limit to prevent overflow |
| **Citations** | Require numbered citations mapping to sources |

### Common Pitfalls

| Pitfall | Problem | Solution |
|---------|---------|----------|
| **No smoke test** | Index built but broken | Always verify retrieval after build |
| **Hallucination** | LLM makes up facts | Lower temperature, stricter prompt |
| **Context overflow** | Too many chunks | Limit k, summarize chunks |
| **Stale index** | New docs not included | Rebuild index regularly |
| **Memory leak** | Conversation grows forever | Use SummaryBufferMemory |
| **Eval on training data** | Metrics look good but fail on new queries | Use held-out test set |

### Production Checklist

```
[ ] Index builds without errors
[ ] Smoke test passes
[ ] Retrieval returns relevant docs for sample queries
[ ] LLM answers are grounded (faithfulness > 0.8)
[ ] Citations are accurate
[ ] Memory doesn't overflow
[ ] Streaming works
[ ] Error handling for API failures
[ ] Logging for debugging
[ ] Monitoring for latency
```

---

## LangChain Version Compatibility

**Important**: LangChain has undergone significant restructuring. The course materials use `langchain_classic` for stability:

### Import Mapping

| Old (langchain_classic) | New (langchain) |
|-------------------------|-----------------|
| `from langchain_classic.chains import RetrievalQA` | `from langchain.chains import RetrievalQA` |
| `from langchain_classic.chains import ConversationalRetrievalChain` | `from langchain.chains import ConversationalRetrievalChain` |
| `from langchain_classic.memory import ConversationBufferMemory` | `from langchain.memory import ConversationBufferMemory` |
| `from langchain_classic.memory import VectorStoreRetrieverMemory` | `from langchain.memory import VectorStoreRetrieverMemory` |
| `from langchain_classic.prompts import PromptTemplate` | `from langchain_core.prompts import PromptTemplate` |

### Modern vs Legacy Patterns

```python
# -----------------------------------------------------------------
# LEGACY: RetrievalQA (still works, simpler)
# -----------------------------------------------------------------
from langchain.chains import RetrievalQA

qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4o-mini"),
    retriever=vectorstore.as_retriever(),
    chain_type="stuff"
)
answer = qa_chain.run("What is X?")

# -----------------------------------------------------------------
# MODERN: LCEL (LangChain Expression Language)
# -----------------------------------------------------------------
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

prompt = ChatPromptTemplate.from_template(
    "Answer based on context:\n{context}\n\nQuestion: {question}"
)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)
answer = chain.invoke("What is X?")
```

### Recommendation

For production, prefer:
- `langchain_openai` for OpenAI integrations
- `langchain_community` for vector stores
- `langchain_core` for base abstractions
- Avoid `langchain` meta-package when possible

---

## Further Resources

### Documentation & Guides

| Resource | Link |
|----------|------|
| LangChain Docs | https://docs.langchain.com/ |
| LlamaIndex Docs | https://docs.llamaindex.ai/ |
| Haystack Docs | https://docs.haystack.deepset.ai/ |
| LangSmith | https://www.langchain.com/langsmith |

### Key Papers

| Paper | Link |
|-------|------|
| Lewis et al., 2020 - RAG Paper | https://arxiv.org/abs/2005.11401 |
| ReAct: Synergizing Reasoning and Acting | https://arxiv.org/abs/2210.03629 |

### GitHub Repositories

| Repo | Link |
|------|------|
| LangChain | https://github.com/langchain-ai/langchain |
| LlamaIndex | https://github.com/jerryjliu/llama_index |
| Haystack | https://github.com/deepset-ai/haystack |
| RAGAS | https://github.com/explodinggradients/ragas |
| DSPy | https://github.com/stanford-crfm/dspy |

---

## See Also

**Prerequisites**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Document preparation for indexing
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Crafting effective RAG prompts
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - LLM providers and APIs

**Related Concepts**
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Retrieval models and cross-encoders
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Generator model internals
- [Sequence Models](../../sequence-models/SKILL.md) - Understanding sequence-to-sequence generation

**Advanced Topics**
- [Hugging Face Guide](../../transformers-llm/reference/huggingface_guide.md) - Loading models for RAG pipelines
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Fine-tuning retrieval models
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - Efficient inference for large models

**Within This Skill**
- [Embeddings Guide](embeddings_guide.md) - Creating document and query embeddings
- [Vector Stores](vector_stores.md) - Document storage and retrieval
- [Hybrid Search](hybrid_search.md) - Combining retrieval methods
- [RAG Memory](rag_memory.md) - Conversational context management
- [RAG Evaluation](rag_evaluation.md) - Measuring RAG system quality

---

## Related Files

- `embeddings_guide.md` - Embedding APIs and model comparison
- `vector_stores.md` - FAISS, ChromaDB, Pinecone vector databases
- `hybrid_search.md` - BM25 + Semantic search strategies
- `rag_memory.md` - Conversational RAG and memory systems
- `rag_evaluation.md` - RAGAS framework and evaluation metrics

---

## Changelog

- **2026-01-22**: Extracted from rag_architectures.md for rag-retrieval skill
- **2026-01-22**: Original content from Hebrew University AI Engineering Lecture 4
