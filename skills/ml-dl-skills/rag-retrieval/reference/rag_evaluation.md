# RAG Evaluation Reference

> Complete guide to evaluating Retrieval-Augmented Generation systems.

## Table of Contents
1. [Evaluation Fundamentals](#evaluation-fundamentals)
2. [Retrieval Metrics](#retrieval-metrics)
3. [Generation Metrics](#generation-metrics)
4. [RAGAS Framework](#ragas-framework)
5. [LLM-as-Judge](#llm-as-judge)
6. [End-to-End Evaluation](#end-to-end-evaluation)

---

## Evaluation Fundamentals

### RAG Evaluation Components

```
RAG Pipeline:
Query → Retrieval → Context → Generation → Answer

Evaluation Points:
1. Retrieval Quality
   - Are we finding relevant documents?
   - Measured with IR metrics

2. Generation Quality
   - Is the answer faithful to context?
   - Is it relevant to the question?

3. End-to-End Quality
   - Does the final answer satisfy the user?
   - Combined system performance
```

### Ground Truth Requirements

```
For comprehensive evaluation, you need:

1. Test Questions
   - Representative of real user queries
   - Varying difficulty levels
   - Different question types

2. Ground Truth Answers
   - Gold standard responses
   - May be human-written or expert-validated

3. Relevant Documents (optional)
   - Known relevant documents for each query
   - Enables retrieval evaluation
```

---

## Retrieval Metrics

### Precision and Recall

```python
def precision_at_k(retrieved_ids, relevant_ids, k):
    """
    Precision@K: What fraction of retrieved docs are relevant?
    """
    retrieved_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    return len(retrieved_k & relevant) / k

def recall_at_k(retrieved_ids, relevant_ids, k):
    """
    Recall@K: What fraction of relevant docs are retrieved?
    """
    retrieved_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(retrieved_k & relevant) / len(relevant)

# Example
retrieved = ["doc1", "doc3", "doc5", "doc7", "doc2"]
relevant = ["doc1", "doc2", "doc4"]

print(f"Precision@3: {precision_at_k(retrieved, relevant, 3):.2f}")  # 0.33
print(f"Recall@3: {recall_at_k(retrieved, relevant, 3):.2f}")        # 0.33
```

### Mean Reciprocal Rank (MRR)

```python
def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    RR: 1/position of first relevant document
    """
    relevant = set(relevant_ids)
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0

def mean_reciprocal_rank(queries_results):
    """
    MRR: Average RR across all queries
    """
    rrs = [reciprocal_rank(r, rel) for r, rel in queries_results]
    return sum(rrs) / len(rrs)
```

### Normalized Discounted Cumulative Gain (NDCG)

```python
import numpy as np

def dcg_at_k(relevance_scores, k):
    """
    DCG@K with log2 discounting
    """
    relevance = np.array(relevance_scores[:k])
    positions = np.arange(1, len(relevance) + 1)
    return np.sum(relevance / np.log2(positions + 1))

def ndcg_at_k(retrieved_scores, ideal_scores, k):
    """
    NDCG@K: Normalized by ideal ranking
    """
    dcg = dcg_at_k(retrieved_scores, k)
    idcg = dcg_at_k(sorted(ideal_scores, reverse=True), k)
    return dcg / idcg if idcg > 0 else 0.0

# Example with graded relevance (0-3)
retrieved_relevance = [3, 2, 0, 1, 2]  # Actual order
ideal_relevance = [3, 2, 2, 1, 0]      # Perfect order

print(f"NDCG@5: {ndcg_at_k(retrieved_relevance, ideal_relevance, 5):.2f}")
```

### Hit Rate

```python
def hit_rate(retrieved_ids_list, relevant_ids_list, k):
    """
    Hit Rate@K: Fraction of queries with at least one relevant doc in top-K
    """
    hits = 0
    for retrieved, relevant in zip(retrieved_ids_list, relevant_ids_list):
        if any(doc in relevant for doc in retrieved[:k]):
            hits += 1
    return hits / len(retrieved_ids_list)
```

---

## Generation Metrics

### BLEU Score

```python
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu

def calculate_bleu(reference, candidate):
    """
    BLEU: N-gram overlap between reference and candidate
    """
    reference_tokens = [reference.split()]
    candidate_tokens = candidate.split()
    return sentence_bleu(reference_tokens, candidate_tokens)

# Example
reference = "The cat sat on the mat"
candidate = "The cat is sitting on the mat"
print(f"BLEU: {calculate_bleu(reference, candidate):.2f}")
```

### ROUGE Score

```python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

def calculate_rouge(reference, candidate):
    """
    ROUGE: Recall-oriented n-gram overlap
    - ROUGE-1: Unigram overlap
    - ROUGE-2: Bigram overlap
    - ROUGE-L: Longest common subsequence
    """
    scores = scorer.score(reference, candidate)
    return {
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure
    }

reference = "The quick brown fox jumps over the lazy dog"
candidate = "A fast brown fox leaps over a sleepy dog"
print(calculate_rouge(reference, candidate))
```

### BERTScore

```python
from bert_score import score

def calculate_bertscore(references, candidates):
    """
    BERTScore: Semantic similarity using BERT embeddings
    """
    P, R, F1 = score(candidates, references, lang='en')
    return {
        'precision': P.mean().item(),
        'recall': R.mean().item(),
        'f1': F1.mean().item()
    }

references = ["The cat sat on the mat"]
candidates = ["A feline rested on the rug"]
print(calculate_bertscore(references, candidates))
```

---

## RAGAS Framework

### RAGAS Metrics

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from datasets import Dataset

def evaluate_with_ragas(questions, answers, contexts, ground_truths):
    """
    RAGAS evaluation framework

    Metrics:
    - Faithfulness: Is answer grounded in context?
    - Answer Relevancy: Is answer relevant to question?
    - Context Precision: Are retrieved contexts relevant?
    - Context Recall: Are all needed facts retrieved?
    """
    # Create dataset
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,  # List of lists
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)

    # Evaluate
    results = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]
    )

    return results

# Example usage
questions = ["What is machine learning?"]
answers = ["Machine learning is a subset of AI that enables computers to learn from data."]
contexts = [["Machine learning is a branch of artificial intelligence...",
             "ML algorithms learn patterns from data..."]]
ground_truths = ["Machine learning is a type of AI where computers learn from data."]

results = evaluate_with_ragas(questions, answers, contexts, ground_truths)
print(results)
```

### Individual RAGAS Metrics

```python
# Faithfulness (0-1)
# Measures if answer is supported by context
# Higher = answer doesn't hallucinate

# Answer Relevancy (0-1)
# Measures if answer addresses the question
# Higher = more relevant

# Context Precision (0-1)
# Measures if retrieved contexts are relevant
# Higher = less noise in retrieval

# Context Recall (0-1)
# Measures if context contains needed information
# Higher = more complete retrieval
```

---

## LLM-as-Judge

### Basic LLM Evaluation

```python
from openai import OpenAI

client = OpenAI()

def llm_evaluate(question, answer, reference=None, context=None):
    """
    Use LLM to evaluate answer quality
    """
    prompt = f"""Evaluate the following answer on a scale of 1-5.

Question: {question}

Answer: {answer}
"""

    if reference:
        prompt += f"\nReference Answer: {reference}"

    if context:
        prompt += f"\nContext Used: {context}"

    prompt += """

Rate on these criteria:
1. Accuracy (1-5): Is the answer factually correct?
2. Relevance (1-5): Does it address the question?
3. Completeness (1-5): Is it thorough?
4. Clarity (1-5): Is it well-written?

Provide ratings as JSON:
{"accuracy": X, "relevance": X, "completeness": X, "clarity": X, "reasoning": "..."}
"""

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    import json
    return json.loads(response.choices[0].message.content)
```

### Pairwise Comparison

```python
def pairwise_comparison(question, answer_a, answer_b):
    """
    Compare two answers and pick the better one
    """
    prompt = f"""Compare these two answers and determine which is better.

Question: {question}

Answer A: {answer_a}

Answer B: {answer_b}

Which answer is better? Respond with:
- "A" if Answer A is better
- "B" if Answer B is better
- "TIE" if they're equal

Also explain your reasoning.

Response format:
{{"winner": "A/B/TIE", "reasoning": "..."}}
"""

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    import json
    return json.loads(response.choices[0].message.content)
```

### Faithfulness Check

```python
def check_faithfulness(answer, context):
    """
    Check if answer is faithful to the provided context
    """
    prompt = f"""Analyze if the answer is fully supported by the context.

Context:
{context}

Answer:
{answer}

For each claim in the answer, determine if it's:
1. SUPPORTED: Directly stated or can be inferred from context
2. NOT SUPPORTED: Not found in context (potential hallucination)
3. CONTRADICTED: Contradicts the context

Response format:
{{
    "claims": [
        {{"claim": "...", "verdict": "SUPPORTED/NOT SUPPORTED/CONTRADICTED", "evidence": "..."}}
    ],
    "faithfulness_score": 0.0-1.0,
    "hallucinations": ["..."]
}}
"""

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    import json
    return json.loads(response.choices[0].message.content)
```

---

## End-to-End Evaluation

### Evaluation Pipeline

```python
class RAGEvaluator:
    """
    Comprehensive RAG evaluation
    """
    def __init__(self, rag_system):
        self.rag = rag_system
        self.results = []

    def evaluate_single(self, question, ground_truth, relevant_docs=None):
        """Evaluate single query"""
        # Get RAG response
        response = self.rag.query(question)

        result = {
            "question": question,
            "answer": response.answer,
            "retrieved_docs": response.retrieved_docs,
            "ground_truth": ground_truth,
            "metrics": {}
        }

        # Retrieval metrics (if ground truth docs available)
        if relevant_docs:
            retrieved_ids = [d.id for d in response.retrieved_docs]
            result["metrics"]["recall@5"] = recall_at_k(retrieved_ids, relevant_docs, 5)
            result["metrics"]["mrr"] = reciprocal_rank(retrieved_ids, relevant_docs)

        # Generation metrics
        result["metrics"]["rouge"] = calculate_rouge(ground_truth, response.answer)
        result["metrics"]["bertscore"] = calculate_bertscore([ground_truth], [response.answer])

        # LLM evaluation
        result["metrics"]["llm_eval"] = llm_evaluate(
            question, response.answer, ground_truth,
            "\n".join([d.content for d in response.retrieved_docs])
        )

        self.results.append(result)
        return result

    def evaluate_batch(self, test_set):
        """Evaluate entire test set"""
        for item in test_set:
            self.evaluate_single(
                item["question"],
                item["ground_truth"],
                item.get("relevant_docs")
            )
        return self.get_summary()

    def get_summary(self):
        """Aggregate metrics across all queries"""
        metrics = {}

        # Average retrieval metrics
        if any("recall@5" in r["metrics"] for r in self.results):
            metrics["avg_recall@5"] = np.mean([
                r["metrics"]["recall@5"]
                for r in self.results
                if "recall@5" in r["metrics"]
            ])

        # Average generation metrics
        metrics["avg_rouge_l"] = np.mean([
            r["metrics"]["rouge"]["rougeL"]
            for r in self.results
        ])

        metrics["avg_bertscore_f1"] = np.mean([
            r["metrics"]["bertscore"]["f1"]
            for r in self.results
        ])

        # Average LLM scores
        for key in ["accuracy", "relevance", "completeness", "clarity"]:
            metrics[f"avg_{key}"] = np.mean([
                r["metrics"]["llm_eval"][key]
                for r in self.results
            ])

        return metrics
```

### Metric Selection Guide

```
Goal                        | Metrics
----------------------------|------------------------------------------
Quick sanity check          | Hit Rate, ROUGE-L
Retrieval optimization      | MRR, NDCG, Recall@K
Answer quality              | BERTScore, LLM-as-Judge
Hallucination detection     | Faithfulness (RAGAS), LLM faithfulness check
Full evaluation             | RAGAS suite + LLM-as-Judge
```

---

## See Also

**Prerequisites**
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - General evaluation metrics and methodology
- [Classification Basics](../../ml-fundamentals/reference/classification_basics.md) - Precision, recall, F1 fundamentals

**Related Concepts**
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - Understanding evaluation objectives
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Preparing evaluation data
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - BERTScore for semantic evaluation

**Advanced Topics**
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - LLM-as-Judge prompt design
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - Evaluation model selection
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Fine-tuning evaluation models

**Within This Skill**
- [RAG Architectures](rag_architectures.md) - RAG system design
- [RAG Memory](rag_memory.md) - Memory for evaluation context
- [Hybrid Search](hybrid_search.md) - Improving retrieval quality
- [Embeddings Guide](embeddings_guide.md) - Embedding evaluation metrics
