# Text Preprocessing Reference

> Complete guide to cleaning and preparing text data for NLP.

## Table of Contents
1. [Preprocessing Pipeline](#preprocessing-pipeline)
2. [Basic Cleaning](#basic-cleaning)
3. [Tokenization](#tokenization)
4. [Normalization](#normalization)
5. [Advanced Techniques](#advanced-techniques)
6. [Language-Specific Preprocessing](#language-specific-preprocessing)

---

## Preprocessing Pipeline

### Standard Pipeline

```
Raw Text
    ↓
1. Lowercase conversion
    ↓
2. Remove noise (HTML, URLs, special chars)
    ↓
3. Tokenization
    ↓
4. Remove stopwords
    ↓
5. Lemmatization/Stemming
    ↓
6. Remove rare/frequent words
    ↓
Clean Tokens
```

### Complete Pipeline Implementation

```python
import re
import string
from typing import List
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

class TextPreprocessor:
    def __init__(self, lowercase=True, remove_punctuation=True,
                 remove_stopwords=True, lemmatize=True):
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize

        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def clean(self, text: str) -> str:
        """Apply all cleaning steps"""
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)

        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Lowercase
        if self.lowercase:
            text = text.lower()

        # Remove punctuation
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        tokens = word_tokenize(text)

        # Remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]

        # Lemmatize
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]

        # Remove short tokens
        tokens = [t for t in tokens if len(t) > 2]

        return tokens

    def process(self, text: str) -> List[str]:
        """Full preprocessing pipeline"""
        cleaned = self.clean(text)
        return self.tokenize(cleaned)


# Usage
preprocessor = TextPreprocessor()
text = "<p>Check out https://example.com! The cats are running quickly.</p>"
tokens = preprocessor.process(text)
print(tokens)  # ['check', 'cat', 'running', 'quickly']
```

---

## Basic Cleaning

### Remove HTML

```python
import re
from bs4 import BeautifulSoup

def remove_html(text):
    # Method 1: Regex (fast, but not perfect)
    text = re.sub(r'<[^>]+>', '', text)

    # Method 2: BeautifulSoup (more robust)
    soup = BeautifulSoup(text, 'html.parser')
    return soup.get_text()

html_text = "<p>Hello <b>world</b>!</p>"
print(remove_html(html_text))  # "Hello world!"
```

### Remove URLs and Emails

```python
def remove_urls(text):
    url_pattern = r'https?://\S+|www\.\S+'
    return re.sub(url_pattern, '', text)

def remove_emails(text):
    email_pattern = r'\S+@\S+\.\S+'
    return re.sub(email_pattern, '', text)

# Combined pattern
def remove_urls_emails(text):
    pattern = r'https?://\S+|www\.\S+|\S+@\S+\.\S+'
    return re.sub(pattern, '', text)
```

### Remove Special Characters

```python
import string

def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def keep_only_alphanumeric(text):
    return re.sub(r'[^a-zA-Z0-9\s]', '', text)

def remove_numbers(text):
    return re.sub(r'\d+', '', text)

def remove_extra_whitespace(text):
    return ' '.join(text.split())
```

### Handle Contractions

```python
contractions = {
    "won't": "will not",
    "can't": "cannot",
    "n't": " not",
    "'re": " are",
    "'s": " is",
    "'d": " would",
    "'ll": " will",
    "'ve": " have",
    "'m": " am"
}

def expand_contractions(text):
    for contraction, expansion in contractions.items():
        text = text.replace(contraction, expansion)
    return text

# Or use contractions library
# pip install contractions
import contractions
text = contractions.fix("I won't do it, can't you see?")
```

---

## Tokenization

### Word Tokenization

```python
from nltk.tokenize import word_tokenize, TreebankWordTokenizer
from nltk.tokenize import RegexpTokenizer

# NLTK word tokenize
tokens = word_tokenize("Hello, how are you?")
# ['Hello', ',', 'how', 'are', 'you', '?']

# Treebank tokenizer (handles punctuation better)
tokenizer = TreebankWordTokenizer()
tokens = tokenizer.tokenize("Hello, how are you?")

# Regex tokenizer (only words)
tokenizer = RegexpTokenizer(r'\w+')
tokens = tokenizer.tokenize("Hello, how are you?")
# ['Hello', 'how', 'are', 'you']

# Simple split (fastest, less accurate)
tokens = "Hello, how are you?".split()
```

### Sentence Tokenization

```python
from nltk.tokenize import sent_tokenize

text = "Hello! How are you? I'm fine. Thanks."
sentences = sent_tokenize(text)
# ['Hello!', 'How are you?', "I'm fine.", 'Thanks.']
```

### Subword Tokenization (for ML models)

```python
from transformers import AutoTokenizer

# BPE tokenizer (GPT-2)
tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokens = tokenizer.tokenize("Hello, how are you?")
# ['Hello', ',', 'Ġhow', 'Ġare', 'Ġyou', '?']

# WordPiece (BERT)
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
tokens = tokenizer.tokenize("hello, how are you?")
# ['hello', ',', 'how', 'are', 'you', '?']
```

---

## Normalization

### Lowercasing

```python
def lowercase(text):
    return text.lower()

# Careful with: acronyms (NASA), proper nouns (Apple)
```

### Stemming

```python
from nltk.stem import PorterStemmer, SnowballStemmer

# Porter Stemmer (most common)
porter = PorterStemmer()
words = ["running", "runs", "ran", "runner"]
stems = [porter.stem(w) for w in words]
# ['run', 'run', 'ran', 'runner']

# Snowball (better for non-English)
snowball = SnowballStemmer("english")
stems = [snowball.stem(w) for w in words]

# Note: Stemming is aggressive and may produce non-words
# "studies" -> "studi"
```

### Lemmatization

```python
from nltk.stem import WordNetLemmatizer
import nltk
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

# Without POS tag (defaults to noun)
print(lemmatizer.lemmatize("running"))  # running
print(lemmatizer.lemmatize("better"))   # better

# With POS tag (more accurate)
print(lemmatizer.lemmatize("running", pos='v'))  # run
print(lemmatizer.lemmatize("better", pos='a'))   # good

# Automatic POS tagging
from nltk import pos_tag

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return 'a'  # adjective
    elif tag.startswith('V'):
        return 'v'  # verb
    elif tag.startswith('N'):
        return 'n'  # noun
    elif tag.startswith('R'):
        return 'r'  # adverb
    else:
        return 'n'  # default to noun

def lemmatize_with_pos(tokens):
    pos_tags = pos_tag(tokens)
    return [lemmatizer.lemmatize(word, get_wordnet_pos(tag))
            for word, tag in pos_tags]
```

### Stopword Removal

```python
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))

def remove_stopwords(tokens):
    return [t for t in tokens if t.lower() not in stop_words]

# Custom stopwords
custom_stops = stop_words.union({'also', 'would', 'said'})

# Domain-specific: Keep important stopwords
# For sentiment: keep "not", "no", "but"
sentiment_stops = stop_words - {'not', 'no', 'but', 'however'}
```

---

## Advanced Techniques

### Spelling Correction

```python
from textblob import TextBlob

def correct_spelling(text):
    blob = TextBlob(text)
    return str(blob.correct())

# More control with pyspellchecker
from spellchecker import SpellChecker

spell = SpellChecker()

def correct_words(tokens):
    corrected = []
    for token in tokens:
        correction = spell.correction(token)
        corrected.append(correction if correction else token)
    return corrected
```

### Unicode Normalization

```python
import unicodedata

def normalize_unicode(text):
    # Normalize to NFC form
    text = unicodedata.normalize('NFC', text)
    return text

def remove_accents(text):
    # Remove diacritics
    text = unicodedata.normalize('NFD', text)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return text

# Example
text = "café résumé naïve"
print(remove_accents(text))  # "cafe resume naive"
```

### FuzzyWuzzy for Fuzzy Matching

```python
from rapidfuzz import fuzz, process

# Compare strings
fuzz.ratio("hello world", "hello word")  # 95

# Find best match
choices = ["apple", "banana", "cherry"]
process.extractOne("aple", choices)  # ('apple', 80)

# Fuzzy deduplication
def fuzzy_dedupe(items, threshold=80):
    unique = []
    for item in items:
        if not unique:
            unique.append(item)
        else:
            match = process.extractOne(item, unique)
            if match[1] < threshold:
                unique.append(item)
    return unique
```

### Named Entity Recognition

```python
import spacy

nlp = spacy.load("en_core_web_sm")

def extract_entities(text):
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    return entities

def mask_entities(text, mask_types=['PERSON', 'ORG']):
    doc = nlp(text)
    masked = text
    for ent in reversed(doc.ents):  # Reverse to preserve positions
        if ent.label_ in mask_types:
            masked = masked[:ent.start_char] + f'[{ent.label_}]' + masked[ent.end_char:]
    return masked

text = "John Smith works at Apple in California."
print(mask_entities(text))  # "[PERSON] works at [ORG] in California."
```

---

## Language-Specific Preprocessing

### Hebrew Text

```python
# Hebrew-specific processing
import re

def clean_hebrew(text):
    # Remove nikud (vowel marks)
    text = re.sub(r'[\u0591-\u05BD\u05BF-\u05C7]', '', text)

    # Keep only Hebrew letters and basic punctuation
    text = re.sub(r'[^\u0590-\u05FF\s.,!?]', '', text)

    return text

# For stemming/lemmatization, use YAP or HebNLP
```

### Chinese Text

```python
import jieba

def tokenize_chinese(text):
    # jieba for word segmentation
    return list(jieba.cut(text))

text = "我爱机器学习"
tokens = tokenize_chinese(text)  # ['我', '爱', '机器', '学习']
```

### Multilingual

```python
from langdetect import detect

def detect_language(text):
    try:
        return detect(text)
    except:
        return 'unknown'

def preprocess_by_language(text):
    lang = detect_language(text)

    if lang == 'en':
        return preprocess_english(text)
    elif lang == 'he':
        return clean_hebrew(text)
    elif lang == 'zh-cn':
        return tokenize_chinese(text)
    else:
        return basic_clean(text)
```

---

## See Also

**Prerequisites**
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Data loading and preparation before text cleaning

**Related Concepts**
- [Chunking Strategies](../../data-pipeline/reference/chunking_strategies.md) - How to split preprocessed text for RAG pipelines
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - General feature creation principles applicable to text

**Advanced Topics**
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Modern tokenization with WordPiece/BPE
- [Hugging Face Guide](../../transformers-llm/reference/huggingface_guide.md) - Transformer tokenizers that replace classical preprocessing

**Within This Skill**
- [Text Vectorization](text_vectorization.md) - Converting clean text to vectors
- [Text Similarity](text_similarity.md) - Comparing preprocessed text
- [Word Embeddings](word_embeddings.md) - Semantic representations
