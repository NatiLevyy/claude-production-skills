# RAG Memory Reference

> Complete guide to implementing memory in RAG systems.

## Table of Contents
1. [Memory Fundamentals](#memory-fundamentals)
2. [Conversation Memory](#conversation-memory)
3. [Session Management](#session-management)
4. [Long-term Memory](#long-term-memory)
5. [Implementation Patterns](#implementation-patterns)
6. [Production Considerations](#production-considerations)

---

## Memory Fundamentals

### Why Memory Matters in RAG

```
Without Memory:
User: "What is machine learning?"
Bot: [Retrieves and answers about ML]

User: "Can you explain more about that?"
Bot: ❌ "About what?" (Lost context)

With Memory:
User: "Can you explain more about that?"
Bot: ✅ [Knows "that" = machine learning, provides deeper explanation]

Memory enables:
- Multi-turn conversations
- Context-aware responses
- Personalization
- Coherent dialogue
```

### Types of Memory

```
1. Short-term (Working) Memory
   - Current conversation context
   - Recent messages
   - Temporary state

2. Long-term Memory
   - User preferences
   - Past interactions
   - Learned facts

3. Episodic Memory
   - Specific past events
   - Previous sessions
   - Timestamped interactions

4. Semantic Memory
   - General knowledge
   - Facts from documents
   - Retrieved information
```

---

## Conversation Memory

### Basic Buffer Memory

```python
class ConversationBuffer:
    """
    Simple memory that stores all messages
    """
    def __init__(self):
        self.messages = []

    def add_user_message(self, message: str):
        self.messages.append({
            "role": "user",
            "content": message
        })

    def add_assistant_message(self, message: str):
        self.messages.append({
            "role": "assistant",
            "content": message
        })

    def get_messages(self):
        return self.messages.copy()

    def get_context_string(self):
        return "\n".join([
            f"{m['role'].upper()}: {m['content']}"
            for m in self.messages
        ])

    def clear(self):
        self.messages = []
```

### Window Memory (Last N Messages)

```python
class WindowMemory:
    """
    Keeps only the last N messages to limit context size
    """
    def __init__(self, window_size: int = 10):
        self.messages = []
        self.window_size = window_size

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        # Trim to window size
        if len(self.messages) > self.window_size:
            self.messages = self.messages[-self.window_size:]

    def get_messages(self):
        return self.messages.copy()
```

### Token-Limited Memory

```python
import tiktoken

class TokenLimitedMemory:
    """
    Keeps messages within token limit
    """
    def __init__(self, max_tokens: int = 4000, model: str = "gpt-4"):
        self.messages = []
        self.max_tokens = max_tokens
        self.encoder = tiktoken.encoding_for_model(model)

    def count_tokens(self, messages):
        text = "\n".join([m["content"] for m in messages])
        return len(self.encoder.encode(text))

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        self._trim_to_limit()

    def _trim_to_limit(self):
        while self.count_tokens(self.messages) > self.max_tokens and len(self.messages) > 1:
            # Remove oldest message (keep system prompt if any)
            self.messages.pop(0)

    def get_messages(self):
        return self.messages.copy()
```

### Summary Memory

```python
from openai import OpenAI

class SummaryMemory:
    """
    Summarizes old conversations to save tokens
    """
    def __init__(self, summary_threshold: int = 10):
        self.messages = []
        self.summary = ""
        self.summary_threshold = summary_threshold
        self.client = OpenAI()

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

        if len(self.messages) >= self.summary_threshold:
            self._summarize_old_messages()

    def _summarize_old_messages(self):
        # Keep last 4 messages, summarize the rest
        old_messages = self.messages[:-4]
        recent_messages = self.messages[-4:]

        if old_messages:
            prompt = f"""Summarize this conversation concisely, preserving key information:

Previous summary: {self.summary}

New messages:
{self._format_messages(old_messages)}

Provide an updated summary:"""

            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200
            )

            self.summary = response.choices[0].message.content
            self.messages = recent_messages

    def _format_messages(self, messages):
        return "\n".join([f"{m['role']}: {m['content']}" for m in messages])

    def get_context(self):
        context = ""
        if self.summary:
            context += f"Previous conversation summary: {self.summary}\n\n"
        context += "Recent messages:\n" + self._format_messages(self.messages)
        return context
```

---

## Session Management

### Session-Based Memory

```python
from typing import Dict, Optional
import uuid
from datetime import datetime, timedelta

class SessionManager:
    """
    Manage multiple conversation sessions
    """
    def __init__(self, session_timeout_minutes: int = 30):
        self.sessions: Dict[str, dict] = {}
        self.timeout = timedelta(minutes=session_timeout_minutes)

    def create_session(self, user_id: str = None) -> str:
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = {
            "user_id": user_id,
            "messages": [],
            "created_at": datetime.now(),
            "last_active": datetime.now(),
            "metadata": {}
        }
        return session_id

    def get_session(self, session_id: str) -> Optional[dict]:
        session = self.sessions.get(session_id)
        if session:
            # Check if expired
            if datetime.now() - session["last_active"] > self.timeout:
                self.delete_session(session_id)
                return None
            session["last_active"] = datetime.now()
        return session

    def add_message(self, session_id: str, role: str, content: str):
        session = self.get_session(session_id)
        if session:
            session["messages"].append({
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat()
            })

    def delete_session(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]

    def cleanup_expired(self):
        """Remove expired sessions"""
        now = datetime.now()
        expired = [
            sid for sid, session in self.sessions.items()
            if now - session["last_active"] > self.timeout
        ]
        for sid in expired:
            self.delete_session(sid)
```

### Redis-Backed Sessions

```python
import redis
import json
from typing import Optional

class RedisSessionMemory:
    """
    Production-ready session memory using Redis
    """
    def __init__(self, redis_url: str = "redis://localhost:6379",
                 ttl_seconds: int = 3600):
        self.redis = redis.from_url(redis_url)
        self.ttl = ttl_seconds

    def _key(self, session_id: str) -> str:
        return f"session:{session_id}"

    def create_session(self) -> str:
        import uuid
        session_id = str(uuid.uuid4())
        self.redis.setex(
            self._key(session_id),
            self.ttl,
            json.dumps({"messages": []})
        )
        return session_id

    def get_messages(self, session_id: str) -> Optional[list]:
        data = self.redis.get(self._key(session_id))
        if data:
            return json.loads(data)["messages"]
        return None

    def add_message(self, session_id: str, role: str, content: str):
        key = self._key(session_id)
        data = self.redis.get(key)
        if data:
            session = json.loads(data)
            session["messages"].append({"role": role, "content": content})
            self.redis.setex(key, self.ttl, json.dumps(session))

    def delete_session(self, session_id: str):
        self.redis.delete(self._key(session_id))
```

---

## Long-term Memory

### Vector-Based Memory

```python
import chromadb
from sentence_transformers import SentenceTransformer

class VectorMemory:
    """
    Long-term memory using vector similarity search
    """
    def __init__(self, collection_name: str = "memories"):
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(collection_name)
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')

    def store_memory(self, content: str, metadata: dict = None):
        """Store a memory for later retrieval"""
        import uuid

        embedding = self.encoder.encode(content).tolist()

        self.collection.add(
            ids=[str(uuid.uuid4())],
            embeddings=[embedding],
            documents=[content],
            metadatas=[metadata or {}]
        )

    def recall(self, query: str, n_results: int = 5):
        """Retrieve relevant memories"""
        query_embedding = self.encoder.encode(query).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

        return results["documents"][0] if results["documents"] else []

    def store_conversation(self, messages: list, user_id: str = None):
        """Store entire conversation as memory"""
        conversation = "\n".join([
            f"{m['role']}: {m['content']}" for m in messages
        ])

        self.store_memory(
            content=conversation,
            metadata={"type": "conversation", "user_id": user_id}
        )
```

### User Profile Memory

```python
class UserProfileMemory:
    """
    Store and retrieve user-specific information
    """
    def __init__(self):
        self.profiles = {}

    def update_profile(self, user_id: str, key: str, value):
        if user_id not in self.profiles:
            self.profiles[user_id] = {}
        self.profiles[user_id][key] = value

    def get_profile(self, user_id: str) -> dict:
        return self.profiles.get(user_id, {})

    def get_context_string(self, user_id: str) -> str:
        profile = self.get_profile(user_id)
        if not profile:
            return ""

        lines = ["User profile:"]
        for key, value in profile.items():
            lines.append(f"- {key}: {value}")
        return "\n".join(lines)

    def extract_facts(self, message: str, user_id: str, llm_client):
        """Use LLM to extract facts from conversation"""
        prompt = f"""Extract any factual information about the user from this message.
Return as JSON with key-value pairs. If no facts, return {{}}.

Message: {message}

JSON:"""

        response = llm_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )

        try:
            import json
            facts = json.loads(response.choices[0].message.content)
            for key, value in facts.items():
                self.update_profile(user_id, key, value)
        except:
            pass
```

---

## Implementation Patterns

### Hybrid Memory System

```python
class HybridMemory:
    """
    Combines multiple memory types for production use
    """
    def __init__(self, max_short_term: int = 10):
        self.short_term = WindowMemory(max_short_term)
        self.long_term = VectorMemory()
        self.user_profiles = UserProfileMemory()

    def add_message(self, role: str, content: str, user_id: str = None):
        # Add to short-term
        self.short_term.add_message(role, content)

        # Store in long-term if significant
        if len(content) > 50:  # Simple heuristic
            self.long_term.store_memory(
                content=content,
                metadata={"role": role, "user_id": user_id}
            )

    def get_context(self, query: str, user_id: str = None) -> str:
        context_parts = []

        # User profile
        if user_id:
            profile = self.user_profiles.get_context_string(user_id)
            if profile:
                context_parts.append(profile)

        # Relevant long-term memories
        memories = self.long_term.recall(query, n_results=3)
        if memories:
            context_parts.append("Relevant past information:")
            context_parts.extend([f"- {m}" for m in memories])

        # Recent conversation
        short_term = self.short_term.get_messages()
        if short_term:
            context_parts.append("Recent conversation:")
            for m in short_term:
                context_parts.append(f"{m['role']}: {m['content']}")

        return "\n\n".join(context_parts)
```

### RAG with Memory

```python
class MemoryAugmentedRAG:
    """
    RAG system with conversation memory
    """
    def __init__(self, retriever, llm_client):
        self.retriever = retriever
        self.llm = llm_client
        self.memory = HybridMemory()

    def query(self, user_query: str, user_id: str = None):
        # Get conversation context
        conversation_context = self.memory.get_context(user_query, user_id)

        # Retrieve relevant documents
        docs = self.retriever.retrieve(user_query)
        doc_context = "\n\n".join([d.content for d in docs])

        # Build prompt
        prompt = f"""Use the following context to answer the user's question.

CONVERSATION HISTORY:
{conversation_context}

RETRIEVED DOCUMENTS:
{doc_context}

USER QUESTION: {user_query}

Answer:"""

        # Generate response
        response = self.llm.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.choices[0].message.content

        # Update memory
        self.memory.add_message("user", user_query, user_id)
        self.memory.add_message("assistant", answer, user_id)

        return answer
```

---

## Production Considerations

### Memory Persistence

```python
import json
from pathlib import Path

class PersistentMemory:
    """
    Memory with file-based persistence
    """
    def __init__(self, storage_path: str = "./memory"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(exist_ok=True)

    def save_session(self, session_id: str, data: dict):
        path = self.storage_path / f"{session_id}.json"
        with open(path, 'w') as f:
            json.dump(data, f)

    def load_session(self, session_id: str) -> dict:
        path = self.storage_path / f"{session_id}.json"
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return None

    def delete_session(self, session_id: str):
        path = self.storage_path / f"{session_id}.json"
        if path.exists():
            path.unlink()
```

### Memory Best Practices

```
1. Token Management
   - Always limit context size
   - Use summaries for long conversations
   - Prioritize recent messages

2. Relevance
   - Use vector search for memory recall
   - Filter by user and session
   - Score and rank memories

3. Privacy
   - Encrypt sensitive memories
   - Allow users to delete history
   - Set retention policies

4. Performance
   - Cache frequently accessed memories
   - Use async operations
   - Batch memory updates
```

---

## See Also

**Prerequisites**
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Data structures for memory storage
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Understanding token limits

**Related Concepts**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Preparing conversation text
- [Word Embeddings](../../nlp-classical/reference/word_embeddings.md) - Semantic memory retrieval
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Embedding conversation turns

**Advanced Topics**
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Structuring memory in prompts
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - Context window limits by provider
- [Sequence Classification](../../sequence-models/reference/sequence_classification.md) - Intent detection in conversations

**Within This Skill**
- [RAG Architectures](rag_architectures.md) - RAG system design
- [RAG Evaluation](rag_evaluation.md) - Evaluating RAG with memory
- [Vector Stores](vector_stores.md) - Storage for long-term memory
- [Embeddings Guide](embeddings_guide.md) - Embedding memory for retrieval
