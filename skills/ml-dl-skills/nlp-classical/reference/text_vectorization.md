# Text Vectorization - NLP Reference

## Table of Contents

1. [Why Vector Representations?](#1-why-vector-representations)
2. [Binary Term-Document Matrix](#2-binary-term-document-matrix)
3. [Bag of Words (BoW)](#3-bag-of-words-bow)
4. [TF-IDF (Term Frequency - Inverse Document Frequency)](#4-tf-idf-term-frequency---inverse-document-frequency)
5. [Method Comparison](#5-method-comparison)

---

## 1. Why Vector Representations?

Unstructured text must be converted to vectors for ML algorithms.

**Use Cases:**
- Document clustering and classification
- Information retrieval (search)
- Named Entity Recognition (NER)
- Knowledge graph construction
- Text generation, summarization, translation

**Key Requirement:** Define a multi-dimensional space of meanings.

---

## 2. Binary Term-Document Matrix

Each document is represented by a binary vector indicating presence/absence of words.

```python
from sklearn.feature_extraction.text import CountVectorizer

documents = [
    "Antony and Cleopatra is a play",
    "Julius Caesar was a Roman leader",
    "The Tempest is a comedy"
]

# Binary vectorization
vectorizer = CountVectorizer(binary=True)
matrix = vectorizer.fit_transform(documents)

print("Vocabulary:", vectorizer.get_feature_names_out())
print("Matrix shape:", matrix.shape)
print(matrix.toarray())
```

### Boolean Search

```python
# Which documents contain "Antony AND Caesar"?
antony_vec = matrix[:, vectorizer.vocabulary_['antony']].toarray().flatten()
caesar_vec = matrix[:, vectorizer.vocabulary_['caesar']].toarray().flatten()

# AND operation
result = antony_vec & caesar_vec
print("Documents with both:", result)

# OR operation
result_or = antony_vec | caesar_vec

# NOT operation
result_not = antony_vec & ~caesar_vec
```

### Pros & Cons

| Pros | Cons |
|------|------|
| Simple to implement | No ranking (match or not) |
| Very fast | Doesn't count word frequency |
| Uses standard database tools | Misses synonyms |
| | Requires Boolean query syntax |

---

## 3. Bag of Words (BoW)

Counts word occurrences (not just presence).

```python
from sklearn.feature_extraction.text import CountVectorizer

# Count vectorization (not binary)
vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(documents)

print(bow_matrix.toarray())
```

### Steps to Create BoW

1. **Preprocessing**: Remove punctuation, lowercase
2. **Tokenization**: Split text into words
3. **Build vocabulary**: Assign ID to each unique word
4. **Count occurrences**: Create vector of counts

### Example: Bob Dylan's "Blowin' in the Wind"

```python
text = """
How many roads must a man walk down
Before you call him a man?
The answer, my friend, is blowing in the wind
"""

vectorizer = CountVectorizer()
bow = vectorizer.fit_transform([text])

# Get word counts
word_counts = dict(zip(
    vectorizer.get_feature_names_out(),
    bow.toarray()[0]
))
# {'how': 1, 'many': 1, 'roads': 1, 'the': 2, 'wind': 1, ...}
```

---

## 4. TF-IDF (Term Frequency - Inverse Document Frequency)

Weighs words by importance: rare words get higher weight.

$$\text{TF-IDF}_{t,d} = \text{TF}_{t,d} \times \log\left(\frac{N}{\text{DF}_t}\right)$$

Where:
- **TF** = Term Frequency in document d
- **DF** = Document Frequency (how many docs contain term t)
- **N** = Total number of documents
- **IDF** = log(N / DF) - Inverse Document Frequency

### Intuition

- High TF-IDF = word is **frequent in this document** but **rare overall**
- Common words (the, is, a) get low weight
- Distinctive words get high weight

### Implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer

# Direct TF-IDF
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(documents)

# Or in two steps:
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

count_vec = CountVectorizer()
count_matrix = count_vec.fit_transform(documents)

tfidf_transformer = TfidfTransformer()
tfidf_matrix = tfidf_transformer.fit_transform(count_matrix)
```

### TF-IDF Properties

| Grows with... | Description |
|--------------|-------------|
| Term frequency | More occurrences in document = higher weight |
| Rarity | Fewer documents contain term = higher weight |

---

## 5. Method Comparison

| Method | Captures Order? | Semantic? | Speed | Use Case |
|--------|----------------|-----------|-------|----------|
| Binary | No | No | Very Fast | Simple search |
| BoW | No | No | Fast | Simple classification |
| TF-IDF | No | No | Fast | Search, classification |

### Choosing the Right Method

| Task | Recommended Method |
|------|-------------------|
| Simple keyword search | Boolean / TF-IDF |
| Document similarity | TF-IDF + Cosine |
| Classification | TF-IDF + Logistic / BoW + NN |

---

## TF-IDF WordCloud with sklearn Pipeline

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import Pipeline
import numpy as np

# Create pipeline
pipeline = Pipeline([
    ('vect', CountVectorizer(stop_words='english', ngram_range=(1, 2))),
    ('tfidf', TfidfTransformer()),
    ('norm', Normalizer(norm='l2')),
])

# Train on corpus
pipeline.fit(content.values())

# Access vocabulary
vocab = pipeline.named_steps['vect'].get_feature_names_out()

# Transform single document
doc_name = 'lecture.pptx'
tf_idf = pipeline.transform([content[doc_name]])

# Create word-score dictionary (ONLY non-zero values!)
normalized_tf_idf = {
    vocab[i]: tf_idf[0, i]
    for i in range(tf_idf.shape[1])
    if tf_idf[0, i] > 0  # CRITICAL: Filter zeros!
}

# Sort by TF-IDF score
sorted_terms = sorted(normalized_tf_idf.items(), key=lambda x: -x[1])
print(sorted_terms[:20])
```

---

## TF-IDF WordCloud with Gensim

```python
import gensim

# Build dictionary and TF-IDF model
dictionary = gensim.corpora.Dictionary()
dictionary.add_documents([
    gensim.utils.simple_preprocess(text)
    for text in content.values()
])
tfidf_model = gensim.models.TfidfModel(dictionary=dictionary)

# Process single document
tokens = gensim.utils.simple_preprocess(content['lecture.pptx'])
bag_of_words = dictionary.doc2bow(tokens)
tf_idf_ids = tfidf_model[bag_of_words]

# Convert to word -> score dictionary
tf_idf = {
    dictionary[token_id]: token_tfidf
    for token_id, token_tfidf in tf_idf_ids
}

# Sort by score
sorted(tf_idf.items(), key=lambda x: -x[1])
```

---

## SVD Pipeline (TF-IDF + Dimensionality Reduction)

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import TruncatedSVD

svd_pipeline = Pipeline([
    ('vect', CountVectorizer(stop_words=list(stopwords))),
    ('tfidf', TfidfTransformer()),
    ('norm', Normalizer(norm='l2')),
    ('svd', TruncatedSVD(n_components=150))
])

# Fit on training data
train_vectors = svd_pipeline.fit_transform(train_data['clean_text'])

# Transform test data (no fit!)
test_vectors = svd_pipeline.transform(test_data['clean_text'])
```

---

## Text Classification Pipeline

```
Raw Text -> Preprocessing -> Vectorization -> Model -> Prediction
```

### Complete Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Data
texts = ["great movie", "terrible film", "loved it", "hated it"]
labels = [1, 0, 1, 0]  # 1=positive, 0=negative

# Split
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

# Pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words='english'
    )),
    ('clf', LogisticRegression(max_iter=1000))
])

# Train
pipeline.fit(X_train, y_train)

# Predict
predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)
```

---

## Information Retrieval

### Lexical vs Semantic Retrieval

| Approach | Method | Pros | Cons |
|----------|--------|------|------|
| **Lexical** | Boolean, TF-IDF, BM25 | Fast, interpretable | Vocabulary mismatch |
| **Semantic** | Embeddings | Handles synonyms | Computationally expensive |
| **Hybrid** | Combine both | Best of both worlds | More complex |

### Simple Search with TF-IDF

```python
from sklearn.metrics.pairwise import cosine_similarity

def search(query, documents, vectorizer, tfidf_matrix, top_k=5):
    """Search documents using TF-IDF + cosine similarity."""
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            'document': documents[idx],
            'score': similarities[idx]
        })
    return results

# Usage
results = search("machine learning", documents, vectorizer, tfidf_matrix)
```

---

## See Also

**Prerequisites**
- [Text Preprocessing](text_preprocessing.md) - Cleaning and tokenizing text before vectorization
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - General principles of creating numerical features

**Related Concepts**
- [Word Embeddings](word_embeddings.md) - Dense semantic vectors (Word2Vec, GloVe, FastText)
- [Dimensionality Reduction](../../ml-advanced/reference/dimensionality_reduction.md) - Reducing TF-IDF vector dimensions with SVD/PCA

**Advanced Topics**
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Contextual embeddings that supersede TF-IDF for many tasks
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Modern embedding approaches for retrieval
- [Hybrid Search](../../rag-retrieval/reference/hybrid_search.md) - Combining TF-IDF/BM25 with semantic search
