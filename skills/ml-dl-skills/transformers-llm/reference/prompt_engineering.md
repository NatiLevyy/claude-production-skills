# Prompt Engineering Reference

> Complete guide to crafting effective prompts for LLMs.

## Table of Contents
1. [Prompt Engineering Fundamentals](#prompt-engineering-fundamentals)
2. [The PTCF Framework](#the-ptcf-framework)
3. [Prompting Techniques](#prompting-techniques)
4. [Advanced Strategies](#advanced-strategies)
5. [Common Patterns](#common-patterns)
6. [Troubleshooting](#troubleshooting)

---

## Prompt Engineering Fundamentals

### Why Prompts Matter

```
The same model can give vastly different results based on prompt:

Bad prompt: "Summarize this."
→ Unclear, no context, poor output

Good prompt: "Summarize this research paper in 3 bullet points,
              focusing on the methodology and key findings.
              Use technical language appropriate for ML researchers."
→ Clear, specific, excellent output

Prompt engineering is about bridging the gap between
what you want and what you ask for.
```

### Core Principles

```
1. Be Specific
   ❌ "Write about dogs"
   ✅ "Write a 200-word informative paragraph about Golden Retrievers,
       covering their temperament, exercise needs, and suitability
       as family pets."

2. Provide Context
   ❌ "Fix this code"
   ✅ "Fix this Python code that should sort a list of dictionaries
       by the 'date' key. It currently throws a KeyError."

3. Define the Format
   ❌ "List some ideas"
   ✅ "List 5 ideas, each with:
       - Title (bold)
       - One-sentence description
       - Difficulty rating (Easy/Medium/Hard)"

4. Set the Tone/Role
   ❌ "Explain machine learning"
   ✅ "You are a patient teacher. Explain machine learning to a
       high school student who has no programming experience."
```

---

## The PTCF Framework

### Overview

```
PTCF: Persona, Task, Context, Format

A systematic approach to constructing effective prompts:

┌─────────────────────────────────────────┐
│  P - Persona: Who should the AI be?     │
│  T - Task: What should it do?           │
│  C - Context: What information is       │
│               needed?                    │
│  F - Format: How should output be       │
│              structured?                 │
└─────────────────────────────────────────┘
```

### Detailed Breakdown

```
PERSONA (Who):
- Sets the expertise level and perspective
- Examples: "expert data scientist", "friendly teacher",
            "technical writer", "code reviewer"

TASK (What):
- Clear, specific action verb
- Examples: "Analyze", "Generate", "Explain", "Compare",
            "Debug", "Refactor", "Summarize"

CONTEXT (Background):
- Relevant information for the task
- User's situation, constraints, goals
- Previous conversation or document content

FORMAT (How):
- Output structure and style
- Length constraints
- Formatting requirements (markdown, JSON, etc.)
```

### PTCF Examples

```python
# Example 1: Code Review
prompt = """
[PERSONA]
You are a senior Python developer with expertise in clean code
and best practices.

[TASK]
Review the following code for potential issues.

[CONTEXT]
This code will be part of a production data pipeline that
processes millions of records daily. Performance and
reliability are critical.

[FORMAT]
Provide feedback in this structure:
1. Critical Issues (must fix)
2. Recommendations (should consider)
3. Minor Suggestions (nice to have)

For each item, include:
- The issue
- Why it matters
- How to fix it

[CODE]
{code_to_review}
"""


# Example 2: Content Generation
prompt = """
[PERSONA]
You are an experienced technical writer who specializes in
making complex topics accessible.

[TASK]
Write an introduction to neural networks.

[CONTEXT]
Target audience: Software developers with no ML experience.
This will be the opening section of a tutorial series.

[FORMAT]
- Length: 300-400 words
- Include 2-3 real-world analogies
- End with a hook for the next section
- Use markdown formatting
"""


# Example 3: Data Analysis
prompt = """
[PERSONA]
You are a data analyst with expertise in Python and pandas.

[TASK]
Analyze this dataset and identify key insights.

[CONTEXT]
Dataset contains e-commerce sales data for 2023.
Business goal: Improve quarterly revenue.

[FORMAT]
Return analysis as:
1. Executive Summary (2-3 sentences)
2. Key Metrics (bullet points)
3. Visualizations (Python code)
4. Recommendations (prioritized list)

[DATA]
{dataset_sample}
"""
```

---

## Prompting Techniques

### Zero-Shot Prompting

```python
# Direct instruction, no examples
prompt = "Classify the sentiment of this review as positive, negative, or neutral:\n\n'{review_text}'"

# Good for: Simple, well-defined tasks
```

### Few-Shot Prompting

```python
# Provide examples to guide the model
prompt = """
Classify the sentiment of movie reviews.

Review: "This movie was absolutely fantastic! Best I've seen all year."
Sentiment: Positive

Review: "Waste of time. Plot made no sense."
Sentiment: Negative

Review: "It was okay, nothing special but not bad either."
Sentiment: Neutral

Review: "{new_review}"
Sentiment:"""

# Good for: Pattern matching, specific formats, edge cases
```

### Chain-of-Thought (CoT)

```python
# Encourage step-by-step reasoning
prompt = """
Solve this problem step by step.

Problem: A store sells apples for $2 each. If you have $15 and
need to keep at least $3 for the bus, how many apples can you buy?

Let's think through this step by step:
1. First, calculate available budget for apples
2. Then, divide by price per apple
3. Finally, round down to whole apples

Solution:
"""

# Zero-shot CoT (simpler version)
prompt = """
{problem}

Let's think step by step.
"""

# Good for: Math, logic, complex reasoning
```

### Self-Consistency

```python
# Generate multiple reasoning paths, take majority answer
def self_consistent_answer(prompt, n_samples=5):
    answers = []
    for _ in range(n_samples):
        response = llm(prompt + "\nLet's think step by step.")
        answer = extract_final_answer(response)
        answers.append(answer)

    # Return most common answer
    return max(set(answers), key=answers.count)

# Good for: Improving reliability on complex problems
```

### Role Playing

```python
# Assign specific expertise
prompts_by_role = {
    "debugger": "You are an expert debugger. Find the bug in this code.",
    "optimizer": "You are a performance engineer. Optimize this code.",
    "teacher": "You are a patient teacher. Explain this concept simply.",
    "critic": "You are a harsh critic. Find all weaknesses in this argument."
}

# Combine roles for different perspectives
prompt = """
Analyze this code from three perspectives:

As a SECURITY EXPERT:
[Your security analysis]

As a PERFORMANCE ENGINEER:
[Your performance analysis]

As a MAINTAINABILITY ADVOCATE:
[Your maintainability analysis]
"""
```

---

## Advanced Strategies

### System Prompts

```python
# OpenAI
response = client.chat.completions.create(
    model="gpt-4-turbo-preview",
    messages=[
        {
            "role": "system",
            "content": """You are a helpful coding assistant.
            Rules:
            1. Always explain your reasoning
            2. Include error handling in code
            3. Use type hints in Python
            4. Prefer readability over cleverness"""
        },
        {"role": "user", "content": "Write a function to..."}
    ]
)

# Anthropic
response = client.messages.create(
    model="claude-3-sonnet-20240229",
    system="""You are a helpful coding assistant.
              Always provide working code with explanations.""",
    messages=[{"role": "user", "content": "Write a function to..."}]
)
```

### Prompt Chaining

```python
# Break complex tasks into steps
def analyze_document(document):
    # Step 1: Extract key information
    key_info = llm(f"""
        Extract the following from this document:
        - Main topic
        - Key arguments
        - Conclusions

        Document: {document}
    """)

    # Step 2: Analyze implications
    analysis = llm(f"""
        Based on these key points:
        {key_info}

        Analyze:
        1. Implications for industry
        2. Potential challenges
        3. Opportunities
    """)

    # Step 3: Generate recommendations
    recommendations = llm(f"""
        Given this analysis:
        {analysis}

        Provide 3 actionable recommendations with priorities.
    """)

    return recommendations
```

### Retrieval-Augmented Prompting

```python
# Include relevant context from knowledge base
def rag_prompt(query, retrieved_docs):
    return f"""
    Answer the question using ONLY the provided context.
    If the context doesn't contain the answer, say "I don't have
    enough information."

    Context:
    {retrieved_docs}

    Question: {query}

    Answer:
    """
```

### Constitutional AI / Self-Critique

```python
# Have the model critique and improve its own output
def generate_with_critique(prompt):
    # Generate initial response
    initial = llm(prompt)

    # Self-critique
    critique = llm(f"""
        Review this response for:
        1. Accuracy
        2. Completeness
        3. Clarity

        Response: {initial}

        Critique:
    """)

    # Improve based on critique
    improved = llm(f"""
        Original response: {initial}

        Critique: {critique}

        Provide an improved version addressing the critique:
    """)

    return improved
```

---

## Common Patterns

### Code Generation

```python
prompt = """
Write a Python function that {task}.

Requirements:
- Include type hints
- Add docstring with examples
- Handle edge cases
- Include unit tests

Example usage:
{example}
"""
```

### Structured Output

```python
prompt = """
Extract information from this text and return as JSON:

Text: {input_text}

Return format:
{
    "entities": [{"name": str, "type": str}],
    "relationships": [{"from": str, "to": str, "type": str}],
    "summary": str
}

JSON output:
"""
```

### Translation/Conversion

```python
prompt = """
Convert this {source_format} to {target_format}.

Input:
{input}

Rules:
- Preserve all information
- Use idiomatic {target_format} patterns
- Add comments where logic is complex

Output:
"""
```

### Summarization

```python
prompt = """
Summarize this document.

Document: {document}

Summary requirements:
- Length: {length} words
- Focus on: {focus_areas}
- Audience: {audience}
- Style: {style} (e.g., bullet points, narrative, executive)

Summary:
"""
```

---

## Troubleshooting

### Common Issues and Solutions

```
Problem: Output too verbose
Solution: Add "Be concise." or "Maximum 3 sentences."

Problem: Missing important details
Solution: List specific items to include

Problem: Wrong format
Solution: Provide explicit format example

Problem: Hallucinations
Solution: Add "Only use information provided. Say 'I don't know'
          if uncertain."

Problem: Inconsistent outputs
Solution: Lower temperature, add examples, be more specific

Problem: Ignoring instructions
Solution: Put important instructions at beginning AND end,
          use emphasis (ALL CAPS, **bold**)
```

### Temperature Guide

```python
# Temperature controls randomness

# Low (0.0-0.3): Deterministic, focused
# Good for: Code, factual answers, extraction
client.chat.completions.create(..., temperature=0.1)

# Medium (0.4-0.7): Balanced
# Good for: General tasks, explanations
client.chat.completions.create(..., temperature=0.5)

# High (0.8-1.0): Creative, varied
# Good for: Brainstorming, creative writing
client.chat.completions.create(..., temperature=0.9)
```

### Iterative Refinement

```python
# Start broad, refine based on output
iterations = [
    # v1: Basic prompt
    "Write a Python sorting function.",

    # v2: Add specificity
    "Write a Python function that sorts a list of dictionaries by a given key.",

    # v3: Add constraints
    """Write a Python function that sorts a list of dictionaries by a given key.
    - Handle missing keys gracefully
    - Support both ascending and descending order
    - Include type hints""",

    # v4: Add format and examples
    """Write a Python function that sorts a list of dictionaries by a given key.

    Requirements:
    - Handle missing keys (place at end)
    - Support reverse parameter
    - Include type hints
    - Add docstring with example

    Example:
    data = [{"name": "Alice", "age": 30}, {"name": "Bob", "age": 25}]
    sort_dicts(data, "age") → [{"name": "Bob", "age": 25}, {"name": "Alice", "age": 30}]
    """
]
```

---

## See Also

**Prerequisites**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Text cleaning for prompts
- [BERT Fundamentals](bert_fundamentals.md) - Understanding transformer tokenization

**Related Concepts**
- [LLM Ecosystem](llm_ecosystem.md) - Available LLM models and their strengths
- [HuggingFace Guide](huggingface_guide.md) - Zero-shot and few-shot with HuggingFace

**Advanced Topics**
- [RAG Architectures](../../rag-retrieval/reference/rag_architectures.md) - Retrieval-augmented prompting
- [Chunking Strategies](../../data-pipeline/reference/chunking_strategies.md) - Preparing documents for context windows
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Semantic search for relevant context
- [RAG Evaluation](../../rag-retrieval/reference/rag_evaluation.md) - Evaluating RAG pipeline outputs

**Within This Skill**
- [Transformer Architecture](transformer_architecture.md) - How transformers process prompts
