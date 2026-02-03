# Topic Modeling - NLP Reference

## Table of Contents

1. [LDA (Latent Dirichlet Allocation)](#1-lda-latent-dirichlet-allocation)
   - [Concept](#concept)
   - [Why LDA is Dimensionality Reduction](#why-lda-is-dimensionality-reduction)
   - [Why LDA is NOT Clustering](#why-lda-is-not-clustering)
   - [Input/Output](#inputoutput)
   - [sklearn Implementation](#sklearn-implementation)
2. [LDA for Recommendations: MovieLens Example](#2-lda-for-recommendations-movielens-complete-example)
3. [Gensim LDA Complete Guide](#3-gensim-lda-complete-guide-professional-workflow)
4. [MovieLens with Gensim LDA (Dual Model)](#4-movielens-with-gensim-lda-dual-model-approach)
5. [PLDA (Partially Labeled LDA)](#5-plda-partially-labeled-lda-tomotopy)
6. [Dimensionality Reduction: t-SNE vs UMAP vs PaCMAP](#6-dimensionality-reduction-t-sne-vs-umap-vs-pacmap)
7. [LDA Library Comparison](#7-lda-library-comparison)
8. [Uses of LDA](#8-uses-of-lda)

---

## 1. LDA (Latent Dirichlet Allocation)

**Topic Modeling:** Discover K topics in a corpus.

### Concept

- Each document is a mixture of topics
- Each topic is a distribution over words
- LDA learns both distributions
- **Unsupervised learning** - topics inferred automatically

### Why LDA is Dimensionality Reduction?

- Input: D x W matrix (documents x words) - W can be 100,000+
- Output: D x K matrix (documents x topics) - K typically 20-40
- **W >> K** -> massive dimensionality reduction

### Why LDA is NOT Clustering?

- Clustering: each document belongs to ONE cluster
- LDA: each document belongs to ALL topics (to different degrees)
- Soft assignment with probabilities

### Input/Output

**Input:**
- Document-term matrix (D x W) - very sparse (mostly 0s)
- Number of topics K (user specified)

**Output:**
- `model.components_` (K x W): Topic-word matrix - P(word|topic)
- `model.transform(X)` (D x K): Document-topic matrix - P(topic|document)

### sklearn Implementation

```python
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# Step 1: Prepare data
vectorizer = CountVectorizer(
    max_df=0.95,      # Ignore words in >95% of docs
    min_df=2,         # Ignore words in <2 docs
    stop_words='english',
    max_features=10000
)
doc_term_matrix = vectorizer.fit_transform(documents)

# Step 2: Train LDA
n_topics = 20
lda = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=42,
    max_iter=10,
    learning_method='online',  # 'batch' or 'online'
    n_jobs=-1
)
lda.fit(doc_term_matrix)

# Step 3: Examine topics
feature_names = vectorizer.get_feature_names_out()

def print_top_words(model, feature_names, n_top_words=10):
    for topic_idx, topic in enumerate(model.components_):
        top_words_idx = topic.argsort()[:-n_top_words-1:-1]
        top_words = [feature_names[i] for i in top_words_idx]
        print(f"Topic {topic_idx}: {', '.join(top_words)}")

print_top_words(lda, feature_names)
```

### Real Example: HowStuffWorks Topics

```
Topic 0: new car ford cars model models rear year front production
Topic 1: city park area feet world miles river along people
Topic 2: car engine fuel system driving driver vehicles road speed
Topic 6: game team race season league series games world nascar
Topic 7: plants species animals dog fish garden animal flowers
Topic 8: skin treatment medical body symptoms health pain care
Topic 11: space air flight nasa aircraft plane crew military
Topic 15: computer web data phone system internet software video
Topic 16: body blood heart women health diet cells weight cancer
Topic 17: water energy power heat gas fuel oil carbon
```

### Transform Documents to Topic Vectors

```python
# Get document-topic distribution
doc_topics = lda.transform(doc_term_matrix)
print(f"Document 0 topics: {doc_topics[0]}")
# [0.05, 0.72, 0.03, ...]  # probabilities sum to 1

# Find dominant topic for each document
dominant_topics = doc_topics.argmax(axis=1)
```

---

## 2. LDA for Recommendations: MovieLens Complete Example

**Use case:** Movies as "documents", users who liked them as "words"

### Step 1: Prepare Data

```python
import numpy as np
import pandas as pd
import scipy.sparse
import pickle

# Load movies
movies = pd.read_csv('movies.zip', encoding='utf-8')
movies['movieIndex'] = movies.index  # Running index 0, 1, 2, ...

# CRITICAL: Extract year from title like "Toy Story (1995)"
def get_movie_year(title):
    title = title.strip()
    if title[-1] == ')' and title[title.rfind('(')+1:-1].isnumeric():
        return int(title[title.rfind('(')+1:-1])
    return None

movies['year'] = movies['title'].apply(get_movie_year)

# Load ratings
ratings = pd.read_csv('ratings.zip', encoding='utf-8')
ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s', origin='unix')

# Add movieIndex to ratings
ratings = ratings.merge(movies[['movieId', 'movieIndex']], on='movieId')

# Create userIndex (running index 0, 1, 2, ...)
users = pd.DataFrame(ratings['userId'].unique(), columns=['userId'])
users['userIndex'] = users.index
ratings = ratings.merge(users, on='userId')
```

### Step 2: Create Sparse Movie-User Matrix

```python
# CRITICAL: Use sparse matrix for large data!
number_of_movies = len(movies)
number_of_users = len(users)

corpus = scipy.sparse.lil_matrix(
    (number_of_movies, number_of_users),
    dtype=np.int32
)

print(f'Movies: {number_of_movies}, Users: {number_of_users}')
print(f'Ratings: {len(ratings)}')
print(f'Matrix density: {len(ratings)/(number_of_movies*number_of_users):.4f}')

# CRITICAL: Only positive ratings (4 or 5)!
votes_filter = ratings['rating'] >= 4
corpus[ratings['movieIndex'][votes_filter],
       ratings['userIndex'][votes_filter]] = 1

print(f'Final density: {(corpus > 0).sum() / (corpus.shape[0] * corpus.shape[1]):.4f}')

# Save for later use
with open('MovieLens.pickle', 'wb') as f:
    pickle.dump(movies, f, pickle.HIGHEST_PROTOCOL)
    pickle.dump(ratings, f, pickle.HIGHEST_PROTOCOL)
    pickle.dump(corpus, f, pickle.HIGHEST_PROTOCOL)
```

### Step 3: Train LDA

```python
import lda  # pip install lda

# Load prepared data
with open('MovieLens.pickle', 'rb') as f:
    movies = pickle.load(f)
    ratings = pickle.load(f)
    corpus = pickle.load(f)

# Train LDA (about 12 min on large data)
lda_model = lda.LDA(n_topics=20, n_iter=500)
lda_model.fit(corpus)

# Save model
pickle.dump(lda_model, open('lda_model.pickle', 'wb'), -1)
```

### Step 4: Find Similar Movies

```python
from sklearn.metrics.pairwise import cosine_similarity

def find_similar_movies(movies, lda_model, movie_title, top_n=10):
    """Find movies similar to given movie based on user taste."""

    # Find movie index by title
    movie_idx = movies['movieIndex'][movies['title'] == movie_title].values
    if len(movie_idx) == 0:
        return None
    movie_idx = movie_idx[0]

    # Get movie's topic vector
    movie_vector = lda_model.doc_topic_[movie_idx, :]

    # Compute similarity to ALL movies
    similarities = cosine_similarity(
        movie_vector.reshape(1, -1),
        lda_model.doc_topic_
    ).flatten()

    # Sort by similarity (descending)
    sorted_idx = similarities.argsort()[::-1]

    return pd.DataFrame({
        'title': movies['title'].iloc[sorted_idx[:top_n]].values,
        'similarity': similarities[sorted_idx[:top_n]]
    })

# Example
find_similar_movies(movies, lda_model, 'Star Wars: Episode IV - A New Hope (1977)', 10)
find_similar_movies(movies, lda_model, 'Titanic (1997)', 10)
```

### Step 5: Visualize Movie Space with t-SNE

```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# Reduce 20 topics -> 2D
tsne = TSNE(random_state=42)
movie_coords = tsne.fit_transform(lda_model.doc_topic_)

# Basic plot
plt.figure(figsize=(12, 9))
plt.scatter(movie_coords[:, 0], movie_coords[:, 1], s=1)
plt.title('Movies in User Taste Space')
```

### Step 6: Color by Genre

```python
# Handle multi-genre movies
movies['genres_list'] = movies['genres'].str.split('|')

genres_to_show = [
    ('Comedy|Drama|Romance', 1990, 2000),
    ('Action|Adventure|Comedy', 1990, 2000),
    ('Horror|Sci-Fi', 1980, 2000),
    ('Action|Sci-Fi|Thriller', 2010, 2020),
]

plt.figure(figsize=(12, 9))
plt.scatter(movie_coords[:, 0], movie_coords[:, 1], c='grey', s=2, label='All')

for genre_str, start_year, end_year in genres_to_show:
    genre_list = genre_str.split('|')

    # CRITICAL: Check if movie has ALL required genres
    genre_filter = movies['genres_list'].apply(
        lambda x: len(set(x) & set(genre_list)) == len(genre_list)
    )
    year_filter = (movies['year'] >= start_year) & (movies['year'] <= end_year)

    movie_idx = np.array(movies.index[genre_filter & year_filter])

    plt.scatter(
        movie_coords[movie_idx, 0],
        movie_coords[movie_idx, 1],
        label=f'{genre_str} ({start_year}-{end_year})',
        s=10
    )

plt.legend(loc='upper left')
plt.title('Movies colored by Genre and Era')
```

### Step 7: Add Popularity Analysis

```python
# Compute popularity (number of ratings per movie)
movie_popularity = ratings.groupby('movieIndex')[['movieIndex']].count()
movie_popularity = movie_popularity.rename(columns={'movieIndex': 'popularity'})

# Merge back to movies (left join - some movies have 0 reviews)
movies = movies.merge(movie_popularity, on='movieIndex', how='left')

# Visualize popularity
plt.figure(figsize=(12, 9))
plt.scatter(
    movie_coords[:, 0],
    movie_coords[:, 1],
    s=3,
    c=np.log10(movies['popularity'].values),  # Log scale!
    cmap='plasma'
)
plt.colorbar(label='log10(popularity)')
plt.title('Movies by Popularity in User Taste Space')
```

### Step 8: Analyze Customer Segments

```python
from MulticoreTSNE import MulticoreTSNE as TSNE
from collections import Counter

# t-SNE on CUSTOMERS (transpose of topic matrix!)
# lda_model.components_ is (n_topics, n_users)
customer_coords = TSNE(n_jobs=-1).fit_transform(lda_model.components_.T)

# Join ratings with movie details
ratings_with_movies = ratings.merge(movies, on='movieIndex', how='left')

# Find favorite genre for each customer
def find_favorite_genre(group):
    """Most common genre across all movies watched."""
    genres = []
    for genre_list in group['genres_list'].values:
        genres.extend(genre_list)
    return Counter(genres).most_common(1)[0][0]

customer_favorite_genre = ratings_with_movies.groupby('userIndex').apply(find_favorite_genre)

# Plot customers by favorite genre
plt.figure(figsize=(12, 12))
colors = ['r', 'g', 'b', 'm', 'c', 'k']
color_idx = 0

for genre in customer_favorite_genre.unique():
    mask = customer_favorite_genre == genre
    # Only show genres with >1% of customers
    if mask.mean() > 0.01:
        plt.scatter(
            customer_coords[mask, 0],
            customer_coords[mask, 1],
            s=1,
            c=colors[color_idx],
            label=genre
        )
        color_idx += 1

plt.legend()
plt.title('Customers by Favorite Genre')
```

### Step 9: Analyze Customer Age Preferences

```python
# Average year of movies watched per customer
def find_mean_year(group):
    return group['year'].mean()

customer_avg_year = ratings_with_movies.groupby('userIndex').apply(find_mean_year)

plt.figure(figsize=(16, 12))
plt.scatter(
    customer_coords[:, 0],
    customer_coords[:, 1],
    s=1,
    c=customer_avg_year,
    cmap='tab10'
)
plt.colorbar(label='Avg Movie Year')
plt.title('Customers by Movie Era Preference')
```

### Key Insights

| What | Why |
|------|-----|
| **ratings >= 4 only** | Focus on positive preferences |
| **Sparse matrix** | Memory efficient for large user-item matrices |
| **doc_topic_** | Movie vectors (for similarity) |
| **components_.T** | User vectors (for customer segmentation) |
| **Log popularity** | Handle skewed distribution |
| **Genre intersection** | Match ALL required genres |

---

## 3. Gensim LDA Complete Guide (Professional Workflow)

### Step 1: Load and Clean Data

```python
import pandas as pd
import gensim
import nltk
import numpy as np

# Load data
data = pd.read_csv('documents.csv.zip')

# CRITICAL: Remove duplicates!
data.drop_duplicates('text', inplace=True)
data.reset_index(inplace=True, drop=True)

# Load stopwords
nltk.download('stopwords', quiet=True)
stopwords = set(nltk.corpus.stopwords.words('english'))
```

### Step 2: Tokenize Text

```python
def tokenize(text, stopwords):
    """Tokenize and remove stopwords using gensim."""
    return [token for token in gensim.utils.simple_preprocess(text)
            if token not in stopwords]

tokens = data['text'].apply(tokenize, stopwords=stopwords)
```

### Step 3: Create Dictionary with Filtering

**CRITICAL:** Filter extreme words to improve quality!

```python
# Create dictionary (word -> ID mapping)
dictionary = gensim.corpora.Dictionary(tokens)
print(f"Found {len(dictionary)} unique tokens")

# CRITICAL: Filter extremes!
dictionary.filter_extremes(
    no_below=3,        # Words must appear in at least 3 documents
    no_above=0.1,      # Words must appear in less than 10% of documents
    keep_n=400000      # Keep at most 400k words
)
dictionary.compactify()  # Remove gaps in IDs after filtering

print(f"Retained {len(dictionary)} unique tokens")
print(f"Number of documents: {dictionary.num_docs}")

# Save dictionary
dictionary.save('lda_model.dictionary')
# Load: dictionary = gensim.corpora.Dictionary.load('lda_model.dictionary')
```

### Step 4: Create Bag-of-Words Corpus

```python
# Convert tokens to bag-of-words: [(word_id, count), ...]
corpus = tokens.apply(dictionary.doc2bow)

# Example output:
# corpus[10] -> [(0, 1), (5, 2), (12, 1), ...]
# Meaning: word_id=0 appears 1 time, word_id=5 appears 2 times, etc.
```

### Step 5: Train LDA Model

```python
import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s',
                    level=logging.INFO)

lda_model = gensim.models.LdaModel(
    corpus=corpus,
    num_topics=30,
    id2word=dictionary,  # CRITICAL: Pass dictionary for word lookup!
    random_state=42,
    passes=30            # Number of passes through corpus
)

# Save model
lda_model.save('gensim_lda.model')
# Load: lda_model = gensim.models.LdaModel.load('gensim_lda.model')
```

### Step 6: Explore Topics

```python
# Print top words for each topic
for topic in range(lda_model.num_topics):
    terms = [dictionary[term_id]
             for term_id, term_weight in lda_model.get_topic_terms(topic, 10)]
    print(f"Topic {topic}: {', '.join(terms)}")

# Get topics for a specific word
lda_model.get_term_topics('machine', minimum_probability=1e-4)
# Returns: [(topic_id, probability), ...]
```

### Step 7: Convert Documents to Topic Vectors

**CRITICAL:** Use `corpus2dense` for efficient conversion!

```python
# Sparse -> Dense conversion
# lda_model[corpus] returns sparse format
# corpus2dense converts to numpy array

document_topics = gensim.matutils.corpus2dense(
    lda_model[corpus],
    num_terms=lda_model.num_topics
)
document_topics = document_topics.T  # Transpose to (n_docs, n_topics)
print(f"Document topics shape: {document_topics.shape}")

# Add to dataframe
data['lda_vectors'] = list(document_topics)
```

### Step 8: Inference on New Documents

```python
def infer_lda_vector(text, dictionary, lda_model):
    """Get LDA topic vector for new text."""
    tokens = gensim.utils.simple_preprocess(text)
    bow = dictionary.doc2bow(tokens)

    # Convert to dense vector
    sparse_vector = lda_model[bow]
    dense_vector = gensim.matutils.corpus2dense(
        [sparse_vector],
        num_terms=lda_model.num_topics
    ).flatten()

    return dense_vector

# Example
new_text = "machine learning neural network deep learning"
vector = infer_lda_vector(new_text, dictionary, lda_model)
print(f"Topic distribution: {vector}")
```

### Step 9: Find Similar Words via LDA

```python
# Get topic vectors for ALL words in dictionary
word_vectors_sparse = [lda_model.get_term_topics(word, 0)
                       for word in dictionary.values()]
word_vectors = gensim.matutils.corpus2dense(
    word_vectors_sparse,
    num_terms=lda_model.num_topics
)
print(f"Word vectors shape: {word_vectors.shape}")  # (n_topics, n_words)

def find_similar_words(dictionary, word_vectors, term, top_n=15):
    """Find words with similar topic distributions."""
    from sklearn.metrics.pairwise import cosine_similarity

    term_id = dictionary.token2id[term]
    term_vector = word_vectors[:, term_id].reshape(1, -1)

    similarities = cosine_similarity(term_vector, word_vectors.T).flatten()
    top_indices = np.argsort(similarities)[::-1][:top_n]

    results = []
    for idx in top_indices:
        results.append({
            'word': dictionary.id2token[idx],
            'similarity': similarities[idx]
        })
    return pd.DataFrame(results)

find_similar_words(dictionary, word_vectors, 'computer', top_n=10)
```

### Step 10: Information Retrieval with LDA

```python
def search_by_text(query, data, dictionary, lda_model, top_n=10):
    """Search documents using LDA similarity."""
    from sklearn.metrics.pairwise import cosine_similarity

    # Convert query to LDA vector
    tokens = gensim.utils.simple_preprocess(query)
    bow = dictionary.doc2bow(tokens)
    query_vector = gensim.matutils.corpus2dense(
        [lda_model[bow]],
        num_terms=lda_model.num_topics
    ).reshape(1, -1)

    # Compute similarities to all documents
    all_vectors = np.stack(data['lda_vectors'])
    similarities = cosine_similarity(query_vector, all_vectors)[0]

    # Get top results
    top_indices = np.argsort(similarities)[::-1][:top_n]

    return pd.DataFrame({
        'title': [data.iloc[i]['title'] for i in top_indices],
        'similarity': similarities[top_indices]
    })

# Search example
query = "machine learning neural network artificial intelligence"
results = search_by_text(query, data, dictionary, lda_model)
```

### Step 11: Visualize with pyLDAvis

```python
import pyLDAvis
import pyLDAvis.gensim_models

# Prepare visualization
lda_vis_data = pyLDAvis.gensim_models.prepare(
    lda_model,
    corpus,
    dictionary
)

# Display in notebook
pyLDAvis.display(lda_vis_data)

# Save to HTML
pyLDAvis.save_html(lda_vis_data, 'lda_visualization.html')
```

### Step 12: Visualize Document Clusters

```python
# PCA for quick overview
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
pca_result = pca.fit_transform(document_topics)

# Color by dominant topic
dominant_topic = document_topics.argmax(axis=1)

plt.figure(figsize=(12, 12))
plt.scatter(pca_result[:, 0], pca_result[:, 1],
            c=dominant_topic, cmap='tab20', s=1)
plt.colorbar(label='Dominant Topic')
plt.title('Documents by Dominant Topic (PCA)')

# t-SNE for better separation
from openTSNE import TSNE

tsne = TSNE(perplexity=130, metric='cosine', n_jobs=-1, random_state=42)
tsne_result = tsne.fit(document_topics)

plt.figure(figsize=(12, 12))
plt.scatter(tsne_result[:, 0], tsne_result[:, 1],
            c=dominant_topic, cmap='tab20', s=1)
plt.title('Documents by Dominant Topic (t-SNE)')
```

### Gensim LDA Key Functions Summary

| Function | Purpose |
|----------|---------|
| `dictionary.doc2bow(tokens)` | Tokens -> Bag of Words |
| `lda_model[bow]` | BoW -> Topic distribution (sparse) |
| `gensim.matutils.corpus2dense()` | Sparse -> Dense array |
| `lda_model.get_topic_terms(topic_id, n)` | Top words for topic |
| `lda_model.get_term_topics(word)` | Topics for word |
| `dictionary.filter_extremes()` | Remove rare/common words |
| `dictionary.compactify()` | Clean up after filtering |

---

## 4. MovieLens with Gensim LDA (Dual Model Approach)

**Key insight from professor:** Train TWO separate LDA models:
1. **Movies as documents, voters as words** -> Movie similarity
2. **Customers as documents, movies as words** -> Customer segmentation

### Step 1: Prepare Data

```python
import pandas as pd
import numpy as np
import gensim

# Load movie ratings with voters as space-separated string
movie_ratings = pd.read_pickle('MovieLens.corpus.pickle')

# Count votes per movie
movie_ratings['number_of_votes'] = movie_ratings['voters'].apply(
    lambda x: len(x.split())
)

# CRITICAL: Drop movies with too few votes
movie_ratings = movie_ratings[movie_ratings['number_of_votes'] >= 2]

# Extract year
def extract_year(title):
    try:
        return int(title[title.rfind('(')+1:title.rfind(')')])
    except:
        return np.nan

movie_ratings['year'] = movie_ratings['title'].apply(extract_year)
```

### Step 2: Train LDA for Movies

```python
# Create dictionary: voters (user IDs) as "words"
dictionary_movies = gensim.corpora.Dictionary(
    movie_ratings['voters'].apply(str.split)
)

# CRITICAL: Filter users who voted on too many movies
dictionary_movies.filter_extremes(no_above=0.1, keep_n=None)
print(f"Found {len(dictionary_movies)} unique users")

# Create corpus
corpus = movie_ratings['voters'].apply(str.split).apply(dictionary_movies.doc2bow)

# Train LDA
lda_model_movies = gensim.models.LdaModel(
    corpus=corpus,
    num_topics=30,
    id2word=dictionary_movies,
    passes=30,
    random_state=42
)

# Convert to dense vectors
lda_vectors = gensim.matutils.corpus2dense(
    corpus.apply(lambda x: lda_model_movies[x]),  # CRITICAL: apply model to each doc!
    num_terms=lda_model_movies.num_topics
).T  # Transpose!

movie_ratings['lda_vectors'] = list(lda_vectors)
```

### Step 3: Find Similar Movies

```python
from sklearn.metrics.pairwise import cosine_similarity

def find_similar_movies(movie_ratings, sample_movie, top_n=10):
    """Find similar movies based on user taste patterns."""

    # Find movie by title
    movie_idx = movie_ratings[movie_ratings['title'] == sample_movie].index
    if len(movie_idx) == 0:
        return None

    movie_idx = movie_idx[0]
    movie_vector = movie_ratings.loc[movie_idx, 'lda_vectors']

    # Compute similarity to all movies
    all_vectors = np.stack(movie_ratings['lda_vectors'])
    similarities = cosine_similarity(
        movie_vector.reshape(1, -1),
        all_vectors
    ).flatten()

    # Sort descending
    sorted_idx = similarities.argsort()[::-1]

    return pd.DataFrame({
        'title': movie_ratings['title'].iloc[sorted_idx[:top_n]].values,
        'similarity': similarities[sorted_idx[:top_n]]
    })

# Examples
find_similar_movies(movie_ratings, 'Toy Story (1995)')
find_similar_movies(movie_ratings, 'Star Wars: Episode IV - A New Hope (1977)')
```

### Step 4: Train LDA for Customers

**Key insight:** Invert the data - customers as documents, movies as words!

```python
# Invert: movie -> voters  TO  voter -> movies
voters = {}
for _, movie_row in movie_ratings.iterrows():
    for voter in movie_row['voters'].split():
        voter_id = int(voter)
        movie_id = str(movie_row['movie_index'])

        if voter_id not in voters:
            voters[voter_id] = [movie_id]
        else:
            voters[voter_id].append(movie_id)

voters_df = pd.DataFrame({
    'voter': voters.keys(),
    'movie_index': voters.values()
})

# Create dictionary: movies as "words"
dictionary_customers = gensim.corpora.Dictionary(voters_df['movie_index'])
dictionary_customers.filter_extremes(no_above=0.1, keep_n=None)
print(f"Found {len(dictionary_customers)} unique movies")

# Create corpus
corpus_customers = voters_df['movie_index'].apply(dictionary_customers.doc2bow)

# Train LDA for customers
lda_model_customers = gensim.models.LdaModel(
    corpus=corpus_customers,
    num_topics=30,
    id2word=dictionary_customers,
    passes=30,
    random_state=42
)

# Convert to dense vectors
customer_vectors = gensim.matutils.corpus2dense(
    corpus_customers.apply(lambda x: lda_model_customers[x]),
    num_terms=lda_model_customers.num_topics
).T

voters_df['lda_vectors'] = list(customer_vectors)
```

### Step 5: Compute Customer Characteristics

```python
from statistics import mode

def get_customer_characteristics(customer, movie_ratings):
    """Find favorite genre and decade for customer."""
    # Get movies this customer watched
    customer_movies = movie_ratings[
        movie_ratings['movie_index'].isin([int(m) for m in customer['movie_index']])
    ]

    # Favorite genre (mode of all genres)
    genres = ('|'.join(customer_movies['genres'].tolist())).split('|')
    favorite_genre = mode(genres)

    # Favorite decade
    years = customer_movies['year'].values
    years = years[~np.isnan(years)]

    # Round to decade (1997 -> 2000)
    years_decade = (np.round(years / 10) * 10).astype(int)
    favorite_decade = mode(years_decade)

    # Round to 5-year period (1997 -> 1995)
    years_5 = (np.round(years / 5) * 5).astype(int)
    favorite_5year = mode(years_5)

    return pd.Series({
        'genre': favorite_genre,
        'year_10': favorite_decade,
        'years_5': favorite_5year
    })

customer_details = voters_df.apply(
    get_customer_characteristics,
    movie_ratings=movie_ratings,
    axis=1
)
customers = voters_df.merge(customer_details, left_index=True, right_index=True)
```

### Dual LDA Pattern Summary

```
+-------------------------------------------------------------+
|                    MOVIE LDA                                |
|  Documents: Movies                                          |
|  Words: User IDs who rated positively                       |
|  Use: Find similar movies by user taste                     |
+-------------------------------------------------------------+
|                   CUSTOMER LDA                              |
|  Documents: Customers                                       |
|  Words: Movie IDs they rated                                |
|  Use: Customer segmentation, find similar customers         |
+-------------------------------------------------------------+
```

### Key Differences: lda vs Gensim

| Aspect | lda library | Gensim |
|--------|-------------|--------|
| **Input** | Dense/sparse matrix | Corpus (list of bow) |
| **Movie vectors** | `model.doc_topic_` | `corpus2dense(corpus.apply(model[x]))` |
| **User vectors** | `model.components_.T` | Train separate LDA! |
| **Speed** | Fast | Slower but more flexible |
| **Save/Load** | pickle | `model.save()` / `model.load()` |

---

## 5. PLDA (Partially Labeled LDA) - tomotopy

Partially Labeled LDA allows you to guide topic modeling with known labels.

### When to Use PLDA

| Scenario | Use |
|----------|-----|
| Some documents have labels, some don't | PLDA |
| Want interpretable topics | PLDA |
| Topics too granular/mixed in regular LDA | PLDA |
| All documents unlabeled | Use regular LDA |

### Installation

```bash
pip install tomotopy
```

### Data Preparation

```python
import pandas as pd
import numpy as np
import tomotopy as tp

# Load data
data = pd.read_csv('documents.csv')

# CRITICAL: Filter rare categories (keep only >1% density)
categories = []
for col in data.columns:
    if col.startswith('topic.'):
        density = data[col].mean()
        if density > 0.01:  # At least 1% of documents
            categories.append(col)

print(f"Retained {len(categories)} categories: {categories}")

# Create labels column (list of labels per document)
data['labels'] = data.apply(
    lambda row: [cat for cat in categories if row[cat] != 0],
    axis=1
)
```

### Text Preprocessing with Tomotopy

```python
# Load stopwords
stop_words = set(pd.read_csv(
    'https://raw.githubusercontent.com/stopwords-iso/stopwords-en/master/raw/stop-words-english1.txt',
    header=None
)[0].tolist())

def create_document(text, stop_words):
    """Tokenize and clean text using tomotopy's tokenizer."""
    # Use tomotopy's built-in tokenizer
    tokenizer = tp.utils.SimpleTokenizer(lowercase=True)
    text_tokens = tokenizer(text)

    # Get first column (tokens) from tokenizer result
    text_tokens = list(zip(*text_tokens))[0]

    # Remove stopwords
    text_tokens = [t for t in text_tokens if t not in stop_words]

    # Remove numbers and short words
    text_tokens = [t for t in text_tokens
                   if not t.isnumeric() and len(t) > 1]

    return text_tokens

# Test
tokens = create_document("This is a sample document about machine learning.", stop_words)
print(tokens)  # ['sample', 'document', 'machine', 'learning']
```

### Train PLDA Model

```python
import tomotopy as tp

# Create PLDA model
# CRITICAL parameters:
# - latent_topics: Additional unlabeled topics (captures remaining patterns)
# - topics_per_label: Multiple topics per label (more granular)
# - min_cf: Minimum collection frequency (filter rare words)
# - rm_top: Remove top N most frequent words

partial_lda_model = tp.PLDAModel(
    min_cf=5,              # Words must appear 5+ times
    rm_top=0,              # Don't remove top words (0 = keep all)
    latent_topics=5,       # 5 additional unlabeled topics
    topics_per_label=3,    # 3 topics per each label
    seed=42
)

# Add documents - ONE BY ONE with labels
train_data = data[data['purpose'] == 'train']
for row_id, row in train_data.iterrows():
    doc_tokens = create_document(row['doc.text'], stop_words)
    # Labels is a LIST (can have multiple labels per document!)
    partial_lda_model.add_doc(doc_tokens, labels=row['labels'])

# Train
partial_lda_model.train(100)  # 100 iterations
```

### Explore Topics

```python
# Print top words for each topic
for k in range(partial_lda_model.k):
    print(f'Topic #{k}: {partial_lda_model.get_topic_words(k, top_n=10)}')

# Print model summary
partial_lda_model.summary(topic_word_top_n=10)
```

### Map Topic Indices to Label Names

**CRITICAL:** Topic indices include both labeled and latent topics!

```python
# Total topics = (n_labels x topics_per_label) + latent_topics
# First topics are labeled, last are latent

topic_names = []
n_labeled_topics = len(partial_lda_model.topic_label_dict) * partial_lda_model.topics_per_label

for topic_idx in range(partial_lda_model.k):
    if topic_idx < n_labeled_topics:
        # This is a labeled topic
        label_idx = topic_idx // partial_lda_model.topics_per_label
        label_name = partial_lda_model.topic_label_dict[label_idx]
        topic_names.append(label_name)
    else:
        # This is a latent topic
        latent_idx = topic_idx - n_labeled_topics
        topic_names.append(f"latent_{latent_idx}")

topic_names = np.array(topic_names)
print(topic_names)
# ['topic.earn', 'topic.earn', 'topic.earn',  # 3 topics for 'earn'
#  'topic.acq', 'topic.acq', 'topic.acq',      # 3 topics for 'acq'
#  'latent_0', 'latent_1', ...]                 # latent topics
```

### Inference on New Documents

```python
def compute_lda_vector(text, lda_model, stop_words):
    """Infer topic distribution for new document."""
    doc_tokens = create_document(text, stop_words)

    if len(doc_tokens) == 0:
        return np.nan

    # CRITICAL: Use make_doc() then infer()
    doc = lda_model.make_doc(doc_tokens)
    vector, _ = lda_model.infer(doc)

    return vector

# Apply to test set
data['doc_vector'] = data['doc.text'].apply(
    compute_lda_vector,
    lda_model=partial_lda_model,
    stop_words=stop_words
)
data.dropna(inplace=True)
```

### Predict Labels

```python
# Generate predictions for test set
test_set = []
test_data = data[data['purpose'] == 'test']

for row_id, row in test_data.iterrows():
    doc_tokens = create_document(row['doc.text'], stop_words)
    doc = partial_lda_model.make_doc(doc_tokens)
    vector, _ = partial_lda_model.infer(doc)

    # Get top 2 predicted labels
    top_2_indices = vector.argsort()[-2:]
    predicted_labels = topic_names[top_2_indices]

    test_set.append({
        'labels': row['labels'],
        'predicted_labels': predicted_labels
    })

test_df = pd.DataFrame(test_set)
```

### Evaluate Accuracy (Overlap-based)

**CRITICAL:** For multi-label, check OVERLAP not exact match!

```python
def check_overlap(row):
    """Check if ANY predicted label matches ANY actual label."""
    if len(row['labels']) == 0:
        return np.nan
    return len(set(row['labels']).intersection(row['predicted_labels'])) > 0

test_results = test_df.apply(check_overlap, axis=1).dropna()
accuracy = test_results.mean()
print(f"Model Accuracy: {accuracy:.2%}")
```

### IMPORTANT NOTE FROM PROFESSOR

> Results are **sensitive to model parameters**, particularly:
> - `latent_topics`: Number of unlabeled topics
> - `topics_per_label`: Granularity per label
>
> **Always experiment with different values!**

---

## 6. Dimensionality Reduction: t-SNE vs UMAP vs PaCMAP

### Comparison Table

| Method | Speed | Global Structure | Local Structure | Best For |
|--------|-------|------------------|-----------------|----------|
| **t-SNE** | Slow | Poor | Excellent | Visualization |
| **UMAP** | Fast | Good | Good | General purpose |
| **PaCMAP** | Fast | Excellent | Good | Balanced view |

### t-SNE (openTSNE)

```python
from openTSNE import TSNE
import os

tsne = TSNE(
    perplexity=500,           # Number of neighbors (5-50 typical, higher for large data)
    metric="cosine",          # Use cosine for text/embeddings
    n_jobs=os.cpu_count(),
    random_state=42
)
tsne_embedding = tsne.fit(np.stack(data['doc_vector'].values))
```

### UMAP

```python
import umap

umap_model = umap.UMAP(
    n_neighbors=20,      # Local neighborhood size
    min_dist=1,          # Minimum distance between points
    spread=2,            # Scale of embedded points
    metric='cosine',
    random_state=42
)
umap_embedding = umap_model.fit_transform(np.stack(data['doc_vector'].values))
```

### PaCMAP (Pairwise Controlled Manifold Approximation)

**New method that balances global and local structure!**

```bash
pip install pacmap
```

```python
import pacmap

pacmap_model = pacmap.PaCMAP(
    n_neighbors=50,
    distance='angular',     # 'angular' for cosine-like
    random_state=42
)
pacmap_embedding = pacmap_model.fit_transform(
    np.stack(data['doc_vector'].values),
    init='pca'              # Initialize with PCA
)
```

### Visualization Code

```python
import matplotlib.pyplot as plt

# Get colormap
cm = plt.cm.get_cmap('tab20')

# Get first label per document
category_series = data['labels'].apply(
    lambda x: x[0] if len(x) > 0 else np.nan
).astype(dtype="category")

# Plot
fig, ax = plt.subplots(figsize=(12, 12))

# Background: all points in black
plt.scatter(embedding[:, 0], embedding[:, 1], c='k', s=1, label='unlabeled')

# Overlay: each category in different color
for cat_idx, category in enumerate(categories):
    mask = category_series == category
    plt.scatter(
        embedding[mask, 0],
        embedding[mask, 1],
        color=cm(cat_idx),
        s=3,
        label=category
    )

plt.legend()
plt.title('Document Embeddings by Category')
```

---

## 7. LDA Library Comparison

### Library Comparison for Recommendations

| Library | Matrix Type | Output |
|---------|-------------|--------|
| **lda** | Dense/Sparse | `.doc_topic_`, `.topic_word_`, `.components_` |
| **sklearn** | Dense | `.transform()`, `.components_` |
| **gensim** | Sparse corpus | `corpus2dense(model[corpus])` |

### LDA Implementations Comparison

| Library | Speed | Features | Notes |
|---------|-------|----------|-------|
| **sklearn** | Medium | Basic | Easy to use |
| **Gensim** | Fast | Rich | Multi-core, streaming, dictionary filtering |
| **Tomotopy** | Very fast | Many variants | PLDA, dynamic LDA |

---

## 8. Uses of LDA

| Use Case | Documents | Words |
|----------|-----------|-------|
| **Topic modeling** | Articles | Terms |
| **Customer segmentation** | Users | Products purchased |
| **Content recommendation** | Movies | Users who liked |
| **Review analysis** | Reviews | Terms |

**Benefits:**
- Interpretable features (topics have meaning)
- Dimensionality reduction
- Similarity metrics (cosine on topic vectors)
- Semi-supervised labeling (LDA + Clustering)

---

## See Also

**Prerequisites**
- [Text Vectorization](text_vectorization.md) - Creating document-term matrices for LDA input
- [Text Preprocessing](text_preprocessing.md) - Tokenization and stopword removal before topic modeling

**Related Concepts**
- [Clustering Algorithms](../../ml-advanced/reference/clustering_algorithms.md) - Hard clustering vs soft topic assignments
- [Dimensionality Reduction](../../ml-advanced/reference/dimensionality_reduction.md) - t-SNE, UMAP for visualizing topic space

**Advanced Topics**
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Dense embeddings as alternative to topic models
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Neural approaches that can replace LDA

**Applications**
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Evaluating topic coherence and classification based on topics
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Using topic vectors as features for downstream tasks
