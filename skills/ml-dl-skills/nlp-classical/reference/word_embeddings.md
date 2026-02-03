# Word Embeddings - NLP Reference

## Table of Contents

1. [Overview](#1-overview)
2. [Word2Vec](#2-word2vec)
   - [Skip-gram vs CBOW](#skip-gram-vs-cbow)
   - [Training Details](#word2vec-training-details)
   - [Word Analogies](#word-analogies-linear-structures)
3. [GloVe (Global Vectors)](#3-glove-global-vectors)
   - [Loading with Pickle Caching](#loading-glove-with-pickle-caching-recommended)
   - [Find Similar Words](#find-similar-words)
   - [Phrase to Vector](#phrase-to-vector-sum-of-word-vectors)
4. [FastText](#4-fasttext)
   - [Character N-grams](#character-n-grams)
   - [OOV Handling](#oov-out-of-vocabulary-handling)
   - [Language Identification](#fasttext-for-language-identification-complete-guide)
5. [Doc2Vec](#5-doc2vec-paragraph-vectors)
   - [Architectures](#architectures)
   - [TaggedDocument Format](#taggeddocument-format)
   - [Concatenating DM + DBOW](#critical-concatenating-dm--dbow-for-better-performance)
6. [Gensim API Reference](#6-gensim-word2vecfasttext-api-reference)
7. [KeyedVectors](#7-keyedvectors-inference-only)
8. [FastText Internals](#8-fasttext-internals)
9. [Comparing Models](#9-comparing-models-across-datasets)
10. [Pre-trained Embeddings](#10-pre-trained-embeddings)
11. [Evaluating Embeddings](#11-evaluating-word-embeddings)
12. [Complete Examples](#12-complete-examples)

---

## 1. Overview

Dense vector representations that capture semantic meaning.

| Model | Corpus | Size | Dimensions |
|-------|--------|------|------------|
| **GloVe** | Wikipedia 6B | 400K vocab | 50, 100, 200, 300 |
| **GloVe** | Common Crawl 840B | 2.2M vocab | 300 |
| **GloVe** | Twitter 27B | 1.2M vocab | 25, 50, 100, 200 |
| **Word2Vec** | Google News 100B | 3M vocab | 300 |
| **FastText** | Wikipedia | 294 languages | 300 |

---

## 2. Word2Vec

Two architectures:

### Skip-gram vs CBOW

**Skip-gram:**
- Predict context words from center word
- Better for rare words
- Works well with small datasets
- Input: center word -> Output: context words

**CBOW (Continuous Bag of Words):**
- Predict center word from context
- Faster training
- Better for frequent words
- Input: context words -> Output: center word

```
Skip-gram:    "deep" -> predicts ["the", "rabbit", "hole", "goes"]
CBOW:         ["the", "rabbit", "hole", "goes"] -> predicts "deep"
```

| Aspect | Skip-gram | CBOW |
|--------|-----------|------|
| Predicts | Context from center | Center from context |
| Training speed | Slower | Faster |
| Rare words | Better | Worse |
| Frequent words | Worse | Better |
| Dataset size | Works with small | Needs larger |

### Word2Vec Training Details

**Negative Sampling:**
- Problem: Vocabulary size N can be 100,000+ words
- Training "cheap flight" means: "cheap" associated with "flight" (1), not with 99,999 others (0)
- Solution: Add only 3-10 negative examples per positive sample
- Negative samples selected proportional to word frequency^(3/4)

```python
from gensim.models import Word2Vec

model = Word2Vec(
    sentences,
    vector_size=300,
    window=5,
    min_count=5,
    workers=4,
    sg=1,              # 1=Skip-gram, 0=CBOW
    negative=5,        # Number of negative samples
    sample=1e-3        # Subsampling threshold
)
```

**Subsampling:**
- Very frequent words ("the", "a", "is") provide less information
- Randomly remove frequent words during training
- Controlled by `sample` parameter

**Word2Phrase (Multi-grams):**
```python
from gensim.models.phrases import Phrases, Phraser

# Detect common phrases
phrases = Phrases(sentences, min_count=5, threshold=10)
phraser = Phraser(phrases)

# "New York" becomes "New_York"
tokenized = phraser[["I", "love", "New", "York"]]
# ['I', 'love', 'New_York']
```

### Skip-gram Limitations

1. **Rare words** may not get good representations
2. **OOV (Out of Vocabulary)** words have no vector
3. **Morphological forms** learned independently:
   - French/Spanish verbs: 40+ inflected forms
   - Finnish nouns: 15 cases
   - "running", "runs", "ran" are separate entries

```python
from gensim.models import Word2Vec

# Tokenized sentences
sentences = [
    ['king', 'queen', 'royal', 'palace'],
    ['man', 'woman', 'child', 'family'],
    ['cat', 'dog', 'pet', 'animal']
]

# Train Word2Vec
model = Word2Vec(
    sentences,
    vector_size=100,    # Embedding dimension
    window=5,           # Context window
    min_count=1,        # Min word frequency
    workers=4,          # Threads
    sg=1                # 0=CBOW, 1=Skip-gram
)

# Get word vector
vector = model.wv['king']
print(f"Vector shape: {vector.shape}")  # (100,)

# Find similar words
similar = model.wv.most_similar('king', topn=5)
# [('queen', 0.89), ('royal', 0.82), ...]
```

### Word Analogies (Linear Structures)

Famous example: king - man + woman = queen

```python
# Vector arithmetic
result = model.wv.most_similar(
    positive=['king', 'woman'],
    negative=['man'],
    topn=1
)
# [('queen', 0.91)]

# More examples:
# Paris - France + Italy = Rome
# bigger - big + small = smaller
```

---

## 3. GloVe (Global Vectors)

- Based on word co-occurrence matrix
- Combines global statistics with local context
- Pre-trained vectors available

**Download locations:**

| Source | Size | Link |
|--------|------|------|
| Wikipedia 6B | 50/100/200/300d, 822MB | glove.6B.zip |
| Common Crawl 42B | 300d, 1.75GB | glove.42B.300d.zip |
| Common Crawl 840B | 300d, 2.03GB | glove.840B.300d.zip |
| Twitter 27B | 25/50/100/200d, 1.42GB | glove.twitter.27B.zip |

Base URL: `https://nlp.stanford.edu/data/`

### Loading GloVe with Pickle Caching (Recommended)

```python
import numpy as np
import pickle
import zipfile
import os

def load_glove_vectors(model_file_name, dimensionality=300):
    """
    Load GloVe vectors with pickle caching for faster reloads.
    Returns: vocab (dict), inverse_dict (array), vectors (array)
    """
    # Download if missing
    if not os.path.isfile(model_file_name):
        import urllib.request
        url = 'http://nlp.stanford.edu/data/' + os.path.basename(model_file_name)
        urllib.request.urlretrieve(url, model_file_name)

    # Construct internal filename
    short_name = os.path.basename(model_file_name)
    txt_name = f"{short_name[:short_name.rfind('.')]}.{dimensionality}d.txt"
    pickle_name = os.path.join(
        os.path.dirname(model_file_name),
        txt_name.replace('.txt', '.pkl')
    )

    if not os.path.isfile(pickle_name):
        # Load from ZIP and cache
        with zipfile.ZipFile(model_file_name, 'r') as zf:
            with zf.open(txt_name, 'r') as f:
                vocab = {}
                vectors = []
                for term_id, line in enumerate(f):
                    line_str = line.decode('latin1')
                    space_idx = line_str.find(' ')
                    key = line_str[:space_idx]
                    vector = np.fromstring(
                        line_str[space_idx:],
                        dtype=np.float32,
                        sep=' '
                    )
                    vocab[key] = term_id
                    vectors.append(vector)

        vectors = np.stack(vectors)

        # Save pickle for faster loading next time
        with open(pickle_name, 'wb') as f:
            pickle.dump(vocab, f, pickle.HIGHEST_PROTOCOL)
            pickle.dump(vectors, f, pickle.HIGHEST_PROTOCOL)
    else:
        # Load from pickle (MUCH faster!)
        with open(pickle_name, 'rb') as f:
            vocab = pickle.load(f)
            vectors = pickle.load(f)

    # Create inverse dictionary (index -> word)
    inverse_dict = [None] * len(vocab)
    for key, value in vocab.items():
        inverse_dict[value] = key

    return vocab, np.array(inverse_dict), vectors

# Usage
vocab, inverse_dict, vectors = load_glove_vectors('glove.6B.zip', dimensionality=200)
print(f"Loaded {len(vocab)} words, {vectors.shape[1]}d vectors")
```

### Find Similar Words

```python
from sklearn.metrics.pairwise import cosine_similarity

def find_most_similar(vocab, inverse_dict, vectors, word, top_k=10):
    """Find most similar words using cosine similarity."""
    if word not in vocab:
        return None

    word_vector = vectors[vocab[word]]
    similarities = cosine_similarity(
        word_vector.reshape(1, -1),
        vectors
    )[0]

    top_indices = np.argsort(similarities)[-top_k:][::-1]

    return pd.DataFrame({
        'word': [inverse_dict[i] for i in top_indices],
        'similarity': similarities[top_indices],
        'rank': range(1, top_k + 1)
    })

find_most_similar(vocab, inverse_dict, vectors, 'python', top_k=10)
```

### Phrase to Vector (Sum of Word Vectors)

```python
def phrase_to_vector(vocab, vectors, tokens):
    """Convert phrase to vector by summing word vectors."""
    term_vectors = []
    for token in tokens:
        if token in vocab:
            term_vectors.append(vectors[vocab[token]])

    if not term_vectors:
        return None

    return np.stack(term_vectors).sum(axis=0).reshape(1, -1)

# Usage with stopword removal
import nltk
from nltk.corpus import stopwords
import string

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

def simple_tokenize(text):
    """Lowercase, remove punctuation, split."""
    translation_table = str.maketrans('', '', string.punctuation)
    return text.translate(translation_table).lower().split()

def remove_stop_words(tokens, stop_words):
    return [t for t in tokens if t not in stop_words]

# Example
text = "Machine learning is transforming the technology industry"
tokens = remove_stop_words(simple_tokenize(text), stop_words)
vector = phrase_to_vector(vocab, vectors, tokens)
```

### Compare Documents with GloVe

```python
import wikipedia
from sklearn.metrics.pairwise import cosine_similarity

# Get Wikipedia articles
article_names = ['Sun', 'Moon', 'Mars', 'Jupiter']
articles = {}

for name in article_names:
    page = wikipedia.page(name)
    tokens = remove_stop_words(simple_tokenize(page.summary), stop_words)
    articles[name] = {
        'summary': page.summary,
        'tokens': tokens,
        'vector': phrase_to_vector(vocab, vectors, tokens)
    }

# Compute pairwise similarities
for a1 in articles:
    for a2 in articles:
        if a1 < a2:
            sim = cosine_similarity(articles[a1]['vector'], articles[a2]['vector'])[0][0]
            print(f"{a1} vs {a2}: {sim:.3f}")
```

---

## 4. FastText

Solves Skip-gram limitations using **character n-grams** (subword information).

**Key Idea:** Word vector = sum of its character n-gram vectors

```
"table" -> <ta, tab, abl, ble, le> (n=3)
        + <tab, tabl, able, ble> (n=4)
        + ...
```

**Advantages:**
- Handles **OOV words** (constructs from n-grams)
- Shares information between morphological forms
- "disastrous" and "disaster" share n-grams

```python
from gensim.models import FastText

model = FastText(
    sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4,
    min_n=3,           # Min n-gram length
    max_n=6            # Max n-gram length
)

# Can get vectors for OOV words!
vector = model.wv['unknownword']  # Uses subword info
```

### FastText for Language Identification (Complete Guide)

Pre-trained model for 176 languages.

```python
import fasttext as ft
import os
import urllib.request

# Download model (126MB) - Windows: pip install fasttext-wheel
model_name = 'lid.176.bin'
if not os.path.isfile(model_name):
    url = 'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin'
    urllib.request.urlretrieve(url, model_name)

# Load model
ft_model = ft.load_model(model_name)

# Predict language (k=2 for top 2 predictions)
text = "This is an English sentence."
prediction = ft_model.predict(text, k=2)
# Returns: (('__label__en', '__label__de'), array([0.98, 0.01]))

# Extract language code and confidence
lang_code = prediction[0][0][len('__label__'):]  # 'en'
confidence = prediction[1][0]  # 0.98

# Hebrew example (Hebrew: shalom ma shlomcha?)
ft_model.predict("shalom ma shlomcha?")
# (('__label__he',), array([0.95]))
```

### Language Detection on Dataset

```python
import pandas as pd
import requests

def predict_language(row, ft_model):
    """Predict language using FastText."""
    # CRITICAL: Replace newlines with spaces!
    text = row['summary'].replace('\n', ' ')
    prediction = ft_model.predict(text, k=1)

    return pd.Series({
        'true_language': row['language'],
        'predicted_language': prediction[0][0][len('__label__'):],
        'confidence': prediction[1][0]
    })

predictions = articles.apply(predict_language, ft_model=ft_model, axis=1)

# Compute accuracy
accuracy = (predictions['true_language'] == predictions['predicted_language']).mean()
print(f"Language detection accuracy: {accuracy:.2%}")
```

### Collect Wikipedia Articles for Testing

```python
def collect_wikipedia_articles(language_code, n_articles=200):
    """Get random Wikipedia article summaries for language."""
    # Get random article IDs
    params = {
        'action': 'query',
        'list': 'random',
        'rnnamespace': 0,  # Main namespace
        'rnlimit': n_articles,
        'format': 'json'
    }
    article_ids = requests.get(
        f"https://{language_code}.wikipedia.org/w/api.php",
        params=params
    ).json()

    articles = []
    for article in article_ids['query']['random']:
        # Get article summary (first 1000 chars)
        params = {
            'action': 'query',
            'prop': 'extracts',
            'exchars': 1000,
            'explaintext': 1,
            'titles': article['title'],
            'format': 'json'
        }
        response = requests.get(
            f"https://{language_code}.wikipedia.org/w/api.php",
            params=params
        ).json()

        summary = next(iter(response['query']['pages'].values()))['extract']
        articles.append({
            'title': article['title'],
            'summary': summary,
            'language': language_code
        })

    return pd.DataFrame(articles)
```

---

## 5. Doc2Vec (Paragraph Vectors)

Extends Word2Vec to documents.

### Architectures

**PV-DM (Distributed Memory):**
- Like CBOW but includes document ID
- Preserves word order

**PV-DBOW (Distributed Bag of Words):**
- Like Skip-gram for documents
- Ignores word order, faster

```python
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

# Prepare tagged documents
tagged_docs = [
    TaggedDocument(words=['word1', 'word2'], tags=['doc_0']),
    TaggedDocument(words=['word3', 'word4'], tags=['doc_1']),
]

# Train Doc2Vec
model = Doc2Vec(
    tagged_docs,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4,
    dm=1  # 1=PV-DM, 0=PV-DBOW
)

# Get document vector
doc_vector = model.dv['doc_0']

# Infer vector for new document
new_vector = model.infer_vector(['new', 'words', 'here'])

# Find similar documents
similar = model.dv.most_similar('doc_0', topn=5)
```

### TaggedDocument Format

```python
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

# Each document needs: words (list) + tags (list of IDs)
# CRITICAL: Tags must be STRINGS or INTEGERS, not mixed!
documents = [
    TaggedDocument(words=['word1', 'word2', 'word3'], tags=['doc_0']),
    TaggedDocument(words=['word4', 'word5'], tags=['doc_1']),
]

# For classification: use CATEGORY as tag!
train_corpus = [
    TaggedDocument(row['tokens'], [row['category']])
    for _, row in train_set.iterrows()
]
```

### Custom Corpus Iterator

```python
class ClickstreamDocumentCorpus:
    """Iterator that yields TaggedDocuments."""

    def __init__(self, data):
        self.sessions = []
        # Prepare all documents during init
        for session_id, session in data.groupby("session_id"):
            self.sessions.append(
                TaggedDocument(
                    words=session['page'].tolist(),
                    tags=[str(session_id)]  # Tags must be strings!
                )
            )

    def __iter__(self):
        for doc in self.sessions:
            yield doc

# Create corpus
corpus = ClickstreamDocumentCorpus(data)
```

### Training Doc2Vec - CRITICAL: Train BOTH DM and DBOW!

**Key insight from professor:** Train BOTH architectures and CONCATENATE for best results.

```python
# dm=1 (PV-DM): Distributed Memory - preserves word order, often better quality
# dm=0 (PV-DBOW): Distributed Bag of Words - faster, ignores order

# Train BOTH models
for dm in [0, 1]:
    model = Doc2Vec(
        documents=corpus,
        vector_size=150,      # Embedding dimension
        window=9,             # Context window
        min_count=2,          # Min word frequency
        epochs=30,            # More epochs = better
        dm=dm,                # 0=DBOW, 1=DM
        sample=1e-4,          # Downsample frequent words (useful range: 0 to 1e-5)
        negative=10,          # Negative sampling
        seed=42,
        workers=os.cpu_count()
    )
    model.save(f'doc2vec_dm{dm}.model')

# Load both
doc2vec_dbow = Doc2Vec.load('doc2vec_dm0.model')  # DBOW
doc2vec_dm = Doc2Vec.load('doc2vec_dm1.model')    # DM
```

### Accessing Document Vectors

```python
# By tag (string)
vec = model.dv['doc_id_123']

# By index (integer)
vec = model.dv[0]

# Get tag from index
tag = model.dv.index_to_key[0]  # -> 'doc_id_123'

# Get index from tag
idx = model.dv.key_to_index['doc_id_123']  # -> 0

# Verify they're the same
assert np.array_equal(model.dv[0], model.dv['doc_id_123'])
```

### Infer Vector for NEW Documents

```python
# CRITICAL: infer_vector() for documents NOT in training set
new_doc_tokens = ['machine', 'learning', 'neural', 'network']
new_vector = model.infer_vector(new_doc_tokens)

# Find similar documents
similar = model.dv.most_similar([new_vector], topn=5)
```

### CRITICAL: Concatenating DM + DBOW for Better Performance

**Professor's key insight:** Concatenate vectors from BOTH models for improved performance!

```python
# Train both models with CATEGORY as tags
doc2vec_dbow = Doc2Vec(documents=train_corpus, dm=0, vector_size=100, ...)
doc2vec_dm = Doc2Vec(documents=train_corpus, dm=1, vector_size=100, ...)

# Create concatenated category vectors
categories = train_set['category'].unique()
concatenated_vectors = []
for cat in categories:
    v_dbow = doc2vec_dbow.dv[cat]  # 100-dim
    v_dm = doc2vec_dm.dv[cat]      # 100-dim
    v_concat = np.concatenate((v_dbow, v_dm))  # 200-dim
    concatenated_vectors.append(v_concat)

concatenated_vectors = np.stack(concatenated_vectors)  # Shape: (n_categories, 200)

# Predict using concatenated vectors
def predict_with_concat(tokens, categories, concat_vectors, model_dbow, model_dm):
    """Predict using concatenated DBOW + DM vectors."""
    from sklearn.metrics.pairwise import cosine_similarity

    # Infer from BOTH models
    v_dbow = model_dbow.infer_vector(tokens)
    v_dm = model_dm.infer_vector(tokens)
    v_concat = np.concatenate((v_dbow, v_dm))

    # Find nearest category
    distances = 1 - cosine_similarity(
        v_concat.reshape(1, -1),
        concat_vectors
    )[0]

    top_idx = np.argmin(distances)
    return categories[top_idx], distances[top_idx]

# This typically gives BETTER accuracy than either model alone!
```

---

## 6. Gensim Word2Vec/FastText API Reference

### Training Models

```python
import gensim
from gensim.models import Word2Vec, FastText
import os

# Load tokenized sentences
def load_sentences(zip_file):
    import zipfile
    content = []
    with zipfile.ZipFile(zip_file, 'r') as zf:
        for file_info in zf.infolist():
            if not file_info.is_dir():
                with zf.open(file_info.filename) as f:
                    for line in f:
                        # Use gensim's tokenizer
                        content.append(gensim.utils.simple_preprocess(line))
    return content

sentences = load_sentences('corpus.txt.zip')

# Train Word2Vec
w2v_model = Word2Vec(
    sentences=sentences,
    vector_size=300,      # Embedding dimension
    window=7,             # Context window size
    min_count=2,          # Ignore words with freq < min_count
    epochs=5,             # Training epochs
    sg=0,                 # 0=CBOW, 1=Skip-gram
    workers=os.cpu_count()
)

# Train FastText
ft_model = FastText(
    sentences=sentences,
    vector_size=300,
    window=7,
    min_count=2,
    word_ngrams=1,        # Use character n-grams
    workers=os.cpu_count()
)
```

### Model Info

```python
print(f"Corpus size: {model.corpus_count}")
print(f"Total words: {model.corpus_total_words}")
print(f"Vector size: {model.vector_size}")
print(f"Vocabulary size: {len(model.wv)}")
print(f"Vectors shape: {model.wv.vectors.shape}")  # (vocab_size, vector_size)
```

### Basic Operations

```python
# Get word vector
vec = model.wv['apple']                    # Shape: (300,)

# Get word index
idx = model.wv.get_index('apple')          # Integer index
word = model.wv.index_to_key[idx]          # Index -> word

# Check if word exists
'apple' in model.wv                        # True/False
model.wv.has_index_for('apple')            # True/False
```

### Distance & Similarity

```python
# Distance between two words (1 - cosine_similarity)
dist = model.wv.distance('dog', 'cat')     # 0.0 = identical, 2.0 = opposite

# Distance to multiple words
dists = model.wv.distances('car', ['bus', 'ship', 'motorcycle'])

# Distance to ALL words in vocabulary
all_dists = model.wv.distances('car')      # Shape: (vocab_size,)
closest = [model.wv.index_to_key[i] for i in np.argsort(all_dists)[:10]]

# Cosine similarity with all vectors
sims = model.wv.cosine_similarities(model.wv['television'], model.wv.vectors)
```

### Find Similar Words

```python
# Most similar words
model.wv.most_similar('enemy', topn=10)
# [('enemies', 0.85), ('foe', 0.78), ...]

# Word analogies: king - man + woman = ?
model.wv.most_similar(
    positive=['king', 'woman'],
    negative=['man'],
    topn=10
)
# [('queen', 0.91), ...]

# Words closer to A than B is to A
model.wv.closer_than('car', 'motorcycle')
# ['vehicle', 'automobile', 'truck', ...]
```

### Odd One Out

```python
# Find word that doesn't match
model.wv.doesnt_match(['window', 'door', 'stairs', 'paratrooper'])
# 'paratrooper'

model.wv.doesnt_match(['cat', 'dog', 'chicken', 'lion'])
# 'chicken'  (not a mammal)
```

### Predict Context Word

```python
# Predict most likely word given context
model.predict_output_word(['machine', 'learning', 'software'])
# [('technology', 0.12), ('algorithm', 0.08), ...]
```

### Save & Load Models

```python
# Save full model (can continue training)
model.save('word2vec.model')
model = Word2Vec.load('word2vec.model')

# Save only vectors (KeyedVectors format)
model.wv.save('word2vec.wv')
wv = gensim.models.KeyedVectors.load('word2vec.wv')
```

---

## 7. KeyedVectors (Inference Only)

Lightweight class for loading and using pre-trained vectors without the full model.

### When to Use KeyedVectors

| Full Model | KeyedVectors |
|------------|--------------|
| Can continue training | Cannot train |
| Larger memory footprint | Much smaller |
| Save/load slower | Save/load faster |
| `model.wv` access | Direct access |

### Loading Pre-trained Vectors

```python
from gensim.models import KeyedVectors
import gensim.downloader as api

# === Word2Vec (Google News) ===
# Download from: https://code.google.com/archive/p/word2vec/
wv = KeyedVectors.load_word2vec_format(
    'GoogleNews-vectors-negative300.bin',
    binary=True  # Binary format
)

# Or use gensim downloader
wv = api.load('word2vec-google-news-300')

# === GloVe (Stanford) ===
# Download from: https://nlp.stanford.edu/projects/glove/
# GloVe files have no header!
glove = KeyedVectors.load_word2vec_format(
    'glove.6B.300d.txt',
    binary=False,
    no_header=True  # Important for GloVe!
)

# === FastText (Facebook) ===
# Download from: https://fasttext.cc/docs/en/crawl-vectors.html
from gensim.models.fasttext import load_facebook_vectors
ft = load_facebook_vectors('cc.en.300.bin')
```

### List Available Pre-trained Models

```python
import gensim.downloader as api
import requests

# Get list of available models
available = requests.get(api.DATA_LIST_URL).json()

print("Corpora:", list(available['corpora'].keys()))
print("Models:", list(available['models'].keys()))

# Download a specific model
wv = api.load('glove-wiki-gigaword-100')
```

### KeyedVectors API

```python
# Same API as model.wv
wv['apple']                              # Get vector
wv.most_similar('apple')                 # Find similar
wv.distance('apple', 'banana')           # Compute distance
wv.doesnt_match(['a', 'b', 'c'])         # Odd one out
wv.evaluate_word_pairs('wordsim353.tsv') # Evaluate
```

---

## 8. FastText Internals

### Character N-grams

FastText represents words as sum of character n-gram vectors.

```python
from gensim.models.fasttext import compute_ngrams, ft_hash_bytes

# Generate n-grams for a word
ngrams = compute_ngrams('wednesday', minn=3, maxn=6)
# ['<we', 'wed', 'edn', 'dne', 'nes', 'esd', 'sda', 'day', 'ay>',
#  '<wed', 'wedn', 'edne', 'dnes', 'nesd', 'esda', 'sday', 'day>',
#  ...]

# Special markers: < = word start, > = word end
# <table> is different from 'table' in 'comfortable'
```

### N-gram Hashing

```python
# Get hash index for n-gram
num_buckets = model.wv.vectors_ngrams.shape[0]
hash_idx = ft_hash_bytes('<wed'.encode()) % num_buckets

# Access n-gram vector
ngram_vector = model.wv.vectors_ngrams[hash_idx]
```

### OOV (Out-of-Vocabulary) Handling

```python
# Word2Vec fails on OOV
'abbriviations' in w2v_model.wv  # False
w2v_model.wv['abbriviations']    # KeyError!

# FastText handles OOV using n-grams
'abbriviations' in ft_model.wv.key_to_index  # False (not in dictionary)
'abbriviations' in ft_model.wv               # True! (can compute)

# Get vector for misspelled word
vec = ft_model.wv['abbriviations']

# Similar to correct spelling!
ft_model.wv.similarity('abbriviations', 'abbreviations')  # 0.92

# Can even "correct" spelling
ft_model.wv.most_similar('gooogle')
# [('google', 0.89), ('googled', 0.75), ...]
```

### FastText for Arbitrary Strings

```python
# FastText can embed ANY string (uses n-grams)
ft_model.wv['how do you feel about it'].shape  # (300,)

# Generates n-grams from the entire string
compute_ngrams('how do you feel about it', 3, 6)
```

---

## 9. Comparing Models Across Datasets

### Train on Multiple Datasets

```python
datasets = {
    'britannica': 'britannica_sample.txt.zip',
    'companies': 'company_news_sample.txt.zip',
    'games': 'game_reviews_sample.txt.zip',
    'yelp': 'yelp_reviews_sample.txt.zip'
}

models = {}
for name, file in datasets.items():
    sentences = load_sentences(file)
    models[name] = Word2Vec(
        sentences=sentences,
        vector_size=300,
        window=7,
        min_count=2,
        workers=os.cpu_count()
    )
```

### Compare Similar Words

```python
def compare_most_similar(models, word, topn=10):
    """Compare most similar words across models."""
    results = {}
    for name, model in models.items():
        results[name] = model.wv.most_similar(word, topn=topn)
    return results

# Same word, different meanings in different domains!
compare_most_similar(models, 'bug')
# britannica: ['insect', 'beetle', 'pest', ...]
# games: ['glitch', 'crash', 'fix', ...]
# yelp: ['roach', 'cockroach', 'pest', ...]

compare_most_similar(models, 'service')
# britannica: ['military', 'duty', 'army', ...]
# companies: ['support', 'customer', 'cloud', ...]
# yelp: ['waiter', 'staff', 'friendly', ...]
```

---

## 10. Pre-trained Embeddings

**Download:**
- GloVe: https://nlp.stanford.edu/projects/glove/
- Word2Vec: https://code.google.com/archive/p/word2vec/
- FastText: https://fasttext.cc/docs/en/crawl-vectors.html
- Chakin (manager): https://github.com/chakki-works/chakin

---

## 11. Evaluating Word Embeddings

**1. Similarity Tests:**
- Compare cosine similarity to human judgments
- Dataset: wordsim353.tsv (353 word pairs with human scores)
- Dataset: SimLex-999.tsv (999 word pairs)

```python
# Evaluate against human similarity judgments
similarity_score = model.wv.evaluate_word_pairs('wordsim353.tsv')
# Returns: (Pearson correlation, Spearman correlation, OOV ratio)

pearson = similarity_score[0][0]    # Pearson r
spearman = similarity_score[1].correlation  # Spearman rho
```

**2. Analogy Tests:**
- Test vector arithmetic across categories
- Dataset: questions-words.txt (Google's analogy dataset)
- Categories: capital-country, currency, family, verb tenses

```python
# Evaluate word analogies
score, sections = model.wv.evaluate_word_analogies('questions-words.txt')

# Summarize accuracy per section
for section in sections:
    correct = len(section['correct'])
    incorrect = len(section['incorrect'])
    accuracy = correct / (correct + incorrect)
    print(f"{section['section']}: {accuracy:.2%}")
```

### Dynamic Word Embeddings

Track how word meanings change over time:
- Train embeddings on different time periods
- Align embedding spaces
- Measure semantic shift

Example: "gay" meaning changed from "happy" (1900s) to "homosexual" (2000s)

---

## 12. Complete Examples

### End-to-End: Embeddings for Classification & Regression

#### Use Case: Animal Classification from Names Only

Using pre-trained FastText embeddings to classify animals by their biological class.

```python
import os, pandas as pd, numpy as np
import gensim.downloader
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

# === Step 1: Load Pre-trained Model ===
model_name = "fasttext-wiki-news-subwords-300"
text_model = gensim.downloader.load(model_name)

# Save locally for faster future loads
text_model.save('fasttext.model')
# text_model = gensim.models.KeyedVectors.load('fasttext.model')

# === Step 2: Create Vectors from Multi-word Names ===
def get_vectors(name, text_model):
    """Average vectors of all words in name."""
    name_elements = name.lower().split()
    # Check all words exist in model
    if all([elem in text_model for elem in name_elements]):
        vectors = [text_model[elem] for elem in name_elements]
        return np.stack(vectors).mean(axis=0)
    return None

# Apply to dataset
animal_data['ft_vectors'] = animal_data['animal_name'].apply(
    get_vectors, text_model=text_model
)
# Remove rows with no vectors
animal_data_subset = animal_data[~animal_data['ft_vectors'].isna()].copy()
```

### Using Word Embeddings for Classification

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

def document_vector(doc, word_vectors):
    """Average word vectors in document."""
    vectors = [word_vectors[w] for w in doc if w in word_vectors]
    if vectors:
        return np.mean(vectors, axis=0)
    return np.zeros(word_vectors.vector_size)

# Convert documents to vectors
X = np.array([document_vector(doc, model.wv) for doc in tokenized_docs])

# Train classifier
clf = LogisticRegression()
clf.fit(X_train, y_train)
```

### Word2Vec on Non-Text Data (Clickstream)

Word2Vec can be applied to ANY sequential data where "context" matters.

```python
import pandas as pd
import gensim

# Load clickstream data
# Each row: session_id, page_visited, timestamp
data = pd.read_csv('clickstream.csv')

# Custom corpus iterator
class ClickstreamCorpus:
    """Yield page sequences per session."""
    def __init__(self, data):
        self.data = data

    def __iter__(self):
        for session_id, session in self.data.groupby("session_id"):
            # Yield list of pages visited in this session
            yield session['page'].tolist()

# Train Word2Vec on clickstream
corpus = ClickstreamCorpus(data)
model = gensim.models.Word2Vec(
    sentences=corpus,
    vector_size=15,      # Small vectors for small dataset
    window=1,            # Adjacent pages
    min_count=1,
    epochs=30,
    sg=1,                # Skip-gram
    negative=10,
    seed=42,
    workers=os.cpu_count()
)

# Now each PAGE has a vector!
page_vector = model.wv['product_123']

# Find similar pages
model.wv.most_similar('product_123', topn=5)
# Products often viewed together cluster!
```

### Doc2Vec Best Practices Summary

| Aspect | Recommendation |
|--------|----------------|
| **Architecture** | Train BOTH dm=0 (DBOW) AND dm=1 (DM), then concatenate |
| **Tags** | Use strings: `tags=[str(doc_id)]` |
| **Tags for classification** | Use category labels as tags |
| **vector_size** | 100-300 (smaller for small datasets) |
| **epochs** | 20-40 for good quality |
| **sample** | 1e-4 to 1e-5 (downsample frequent words) |
| **negative** | 5-20 (negative sampling) |
| **New documents** | Use `model.infer_vector(tokens)` |
| **Similarity** | Use `1 - cosine_similarity` as distance |
| **Efficiency** | Vectorize cosine computation, don't use apply() row-by-row |
| **Evaluation** | ROC-AUC with inverted labels for distance-based similarity |
| **Baseline** | Always compare to shuffled labels baseline |

---

## See Also

**Prerequisites**
- [Text Vectorization](text_vectorization.md) - Classical TF-IDF/BoW approaches before dense embeddings
- [Text Preprocessing](text_preprocessing.md) - Cleaning text before training embeddings

**Related Concepts**
- [Dimensionality Reduction](../../ml-advanced/reference/dimensionality_reduction.md) - t-SNE, UMAP for visualizing embedding spaces
- [Clustering Algorithms](../../ml-advanced/reference/clustering_algorithms.md) - Clustering documents using word vectors

**Advanced Topics**
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Contextual embeddings that address Word2Vec limitations
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Modern sentence embeddings for RAG
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Attention mechanism that replaced RNN-based approaches

**Applications**
- [Text Similarity](text_similarity.md) - Using embeddings to measure document similarity
- [Topic Modeling](topic_modeling.md) - LDA as alternative to embedding-based approaches
