# Text Similarity Reference

> Complete guide to measuring similarity between text documents.

## Table of Contents
1. [Similarity Fundamentals](#similarity-fundamentals)
2. [String-Based Metrics](#string-based-metrics)
3. [Vector-Based Similarity](#vector-based-similarity)
4. [Semantic Similarity](#semantic-similarity)
5. [Record Linkage](#record-linkage)
6. [Practical Applications](#practical-applications)

---

## Similarity Fundamentals

### Types of Text Similarity

```
1. Lexical Similarity
   - Based on exact character/word matching
   - "cat" vs "cats" = high similarity
   - "cat" vs "feline" = low similarity

2. Syntactic Similarity
   - Based on grammatical structure
   - Same meaning, different words

3. Semantic Similarity
   - Based on meaning
   - "car" vs "automobile" = high similarity
   - Uses embeddings or knowledge graphs
```

### Similarity vs Distance

```
Similarity: Higher = more similar (0 to 1)
Distance: Lower = more similar (0 to ∞)

Conversion:
similarity = 1 / (1 + distance)
similarity = 1 - normalized_distance
```

---

## String-Based Metrics

### Levenshtein (Edit) Distance

```python
def levenshtein_distance(s1, s2):
    """
    Minimum number of edits (insert, delete, substitute)
    to transform s1 into s2
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)

    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]

# Usage
print(levenshtein_distance("kitten", "sitting"))  # 3

# Normalized similarity (0-1)
def levenshtein_similarity(s1, s2):
    distance = levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))
    return 1 - (distance / max_len) if max_len > 0 else 1.0
```

### Jaro-Winkler Similarity

```python
from jellyfish import jaro_winkler_similarity

# Good for names and short strings
# Gives higher score to strings with matching prefixes
similarity = jaro_winkler_similarity("MARTHA", "MARHTA")
print(similarity)  # ~0.96

# Compare with Levenshtein
from jellyfish import levenshtein_distance
dist = levenshtein_distance("MARTHA", "MARHTA")
print(dist)  # 2
```

### Jaccard Similarity

```python
def jaccard_similarity(text1, text2):
    """
    Jaccard = |A ∩ B| / |A ∪ B|

    Based on set intersection/union of words or characters
    """
    # Word-based
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())

    intersection = len(set1 & set2)
    union = len(set1 | set2)

    return intersection / union if union > 0 else 0.0

# Usage
text1 = "the quick brown fox"
text2 = "the fast brown dog"
print(jaccard_similarity(text1, text2))  # 0.33 (2/6)

# Character n-gram based (better for typos)
def ngram_jaccard(text1, text2, n=2):
    def get_ngrams(text, n):
        return set(text[i:i+n] for i in range(len(text)-n+1))

    set1 = get_ngrams(text1.lower(), n)
    set2 = get_ngrams(text2.lower(), n)

    intersection = len(set1 & set2)
    union = len(set1 | set2)

    return intersection / union if union > 0 else 0.0
```

### FuzzyWuzzy / RapidFuzz

```python
from rapidfuzz import fuzz, process

# Simple ratio
fuzz.ratio("New York Mets", "New York Meats")  # 96

# Partial ratio (substring matching)
fuzz.partial_ratio("Yankees", "New York Yankees")  # 100

# Token sort (order independent)
fuzz.token_sort_ratio("fuzzy wuzzy was a bear", "wuzzy fuzzy was a bear")  # 100

# Token set (handles duplicates)
fuzz.token_set_ratio("fuzzy was a bear", "fuzzy fuzzy was a bear")  # 100

# Find best matches from list
choices = ["Atlanta Falcons", "New York Jets", "New York Giants", "Dallas Cowboys"]
process.extract("new york jets", choices, limit=2)
# [('New York Jets', 100), ('New York Giants', 79)]

# Get single best match
process.extractOne("cowboys", choices)
# ('Dallas Cowboys', 90)
```

---

## Vector-Based Similarity

### Cosine Similarity

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def cosine_sim(vec1, vec2):
    """
    cos(θ) = (A · B) / (||A|| × ||B||)

    - 1 = identical direction
    - 0 = perpendicular
    - -1 = opposite direction
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

# With sklearn (works with matrices)
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
documents = [
    "Machine learning is great",
    "Deep learning is a subset of machine learning",
    "Natural language processing uses machine learning"
]
tfidf_matrix = vectorizer.fit_transform(documents)

# Pairwise similarity
similarities = cosine_similarity(tfidf_matrix)
print(similarities)
```

### Euclidean Distance

```python
from sklearn.metrics.pairwise import euclidean_distances
import numpy as np

def euclidean_distance(vec1, vec2):
    return np.sqrt(np.sum((vec1 - vec2) ** 2))

# Convert to similarity
def euclidean_similarity(vec1, vec2):
    distance = euclidean_distance(vec1, vec2)
    return 1 / (1 + distance)

# With sklearn
distances = euclidean_distances(tfidf_matrix)
```

### Manhattan Distance

```python
from sklearn.metrics.pairwise import manhattan_distances

def manhattan_distance(vec1, vec2):
    return np.sum(np.abs(vec1 - vec2))

# With sklearn
distances = manhattan_distances(tfidf_matrix)
```

---

## Semantic Similarity

### Using Sentence Transformers

```python
from sentence_transformers import SentenceTransformer, util

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode sentences
sentences = [
    "The cat sat on the mat",
    "A feline rested on the rug",
    "I love pizza"
]
embeddings = model.encode(sentences)

# Compute similarity
similarity_matrix = util.cos_sim(embeddings, embeddings)
print(similarity_matrix)

# Find similar sentences
query = "A dog lies on the carpet"
query_embedding = model.encode(query)
similarities = util.cos_sim(query_embedding, embeddings)
print(similarities)
```

### Using spaCy

```python
import spacy

nlp = spacy.load("en_core_web_md")  # or en_core_web_lg

doc1 = nlp("I like cats")
doc2 = nlp("I love dogs")
doc3 = nlp("The weather is nice")

# Word vectors based similarity
print(doc1.similarity(doc2))  # ~0.92
print(doc1.similarity(doc3))  # ~0.30
```

### Using OpenAI Embeddings

```python
from openai import OpenAI
import numpy as np

client = OpenAI()

def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=text
    )
    return response.data[0].embedding

# Get embeddings
emb1 = get_embedding("Machine learning is fascinating")
emb2 = get_embedding("I love studying AI")
emb3 = get_embedding("The weather is nice today")

# Calculate similarity
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print(cosine_sim(emb1, emb2))  # High similarity
print(cosine_sim(emb1, emb3))  # Low similarity
```

---

## Record Linkage

### Blocking for Efficiency

```python
# Problem: Comparing all pairs is O(n²)
# Solution: Block by candidate key first

import pandas as pd

def create_blocks(df, blocking_column):
    """Group records by blocking key for efficient comparison"""
    return df.groupby(blocking_column)

# Example: Block by first 3 characters of name
df['block_key'] = df['name'].str[:3].str.lower()
blocks = df.groupby('block_key')

# Only compare within blocks
for block_name, block_df in blocks:
    compare_pairs_within_block(block_df)
```

### Record Linkage Library

```python
import recordlinkage

# Create indexer with blocking
indexer = recordlinkage.Index()
indexer.block('first_name')  # Block on first name

# Create candidate pairs
candidate_pairs = indexer.index(df1, df2)

# Compare pairs
compare = recordlinkage.Compare()
compare.string('name', 'name', method='jarowinkler', threshold=0.85)
compare.exact('date_of_birth', 'date_of_birth')
compare.string('address', 'address', method='levenshtein')

features = compare.compute(candidate_pairs, df1, df2)

# Classify matches
matches = features[features.sum(axis=1) >= 2]
```

### Deduplication Example

```python
from rapidfuzz import fuzz, process
import pandas as pd

def deduplicate_names(names, threshold=85):
    """
    Find and group duplicate names
    """
    seen = {}
    duplicates = []

    for name in names:
        # Check if similar to any seen name
        if seen:
            match = process.extractOne(
                name,
                seen.keys(),
                scorer=fuzz.token_sort_ratio,
                score_cutoff=threshold
            )
            if match:
                # Found similar name
                canonical = seen[match[0]]
                duplicates.append((name, canonical))
                seen[name] = canonical
            else:
                # New unique name
                seen[name] = name
        else:
            seen[name] = name

    return duplicates

# Usage
names = [
    "John Smith",
    "Jon Smith",
    "John A. Smith",
    "Jane Doe",
    "Jane M. Doe"
]
dupes = deduplicate_names(names)
print(dupes)  # [('Jon Smith', 'John Smith'), ...]
```

---

## Practical Applications

### Document Similarity Search

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class DocumentSimilarity:
    def __init__(self, documents):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        self.documents = documents

    def find_similar(self, query, top_k=5):
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]

        # Get top-k indices
        top_indices = similarities.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                'document': self.documents[idx],
                'score': similarities[idx]
            })
        return results

# Usage
docs = [
    "Machine learning algorithms learn from data",
    "Deep learning uses neural networks",
    "Python is a programming language",
    "Data science involves statistics and programming"
]

search = DocumentSimilarity(docs)
results = search.find_similar("neural network learning")
for r in results:
    print(f"{r['score']:.3f}: {r['document'][:50]}...")
```

### Similarity Threshold Selection

```
Task                    | Metric           | Typical Threshold
------------------------|------------------|------------------
Exact duplicates        | Levenshtein      | > 0.95
Near duplicates         | Token sort ratio | > 0.85
Semantic similarity     | Cosine (embeds)  | > 0.80
Fuzzy name matching     | Jaro-Winkler     | > 0.85
Document clustering     | Cosine (TF-IDF)  | > 0.70
```

---

## See Also

**Prerequisites**
- [Text Preprocessing](text_preprocessing.md) - Cleaning text before comparison
- [Text Vectorization](text_vectorization.md) - Creating TF-IDF vectors for similarity

**Related Concepts**
- [Word Embeddings](word_embeddings.md) - Dense semantic vectors for similarity
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Modern sentence embeddings for semantic similarity
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Metrics for evaluating similarity-based systems

**Advanced Topics**
- [Hybrid Search](../../rag-retrieval/reference/hybrid_search.md) - Combining lexical and semantic similarity
- [Vector Stores](../../rag-retrieval/reference/vector_stores.md) - Efficient similarity search at scale
- [RAG Architectures](../../rag-retrieval/reference/rag_architectures.md) - Using similarity for retrieval-augmented generation

**Applications**
- [Clustering Algorithms](../../ml-advanced/reference/clustering_algorithms.md) - Grouping similar documents
