# Structured Output from LLMs & Pydantic Validation

> **Source**: Hebrew University AI Engineering Course - Lecture 2
> **Topic**: Structured output, JSON validation, and PydanticAI
> **Instructor**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [Overview](#overview)
2. [Why Structured Output Matters](#why-structured-output-matters)
3. [Methods for Getting Structured Output](#methods-for-getting-structured-output)
4. [Prompt-Based Structured Output](#prompt-based-structured-output)
5. [Complete Pipeline: PDF to Database](#complete-pipeline-pdf-to-database)
6. [PydanticAI: Validating Structured Output](#pydanticai-validating-structured-output)
7. [LangChain + Pydantic Integration](#langchain--pydantic-integration)
8. [Key Takeaways](#key-takeaways)
9. [Quick Reference](#quick-reference)

---

## Overview

LLMs are not just for generating natural language - they can also return **structured data**:
- JSON objects
- YAML documents
- Markdown tables
- CSV, XML, SQL row inserts

> This enables seamless integration into downstream pipelines (databases, APIs, dashboards).

---

## Why Structured Output Matters

| Benefit | Description |
|---------|-------------|
| **Predictable format** | Reliable for APIs, dashboards, and automation |
| **Validation** | Catch errors before they break downstream systems |
| **Consistency** | Same field names/types every time |

---

## Methods for Getting Structured Output

```
Prompt -> LLM -> Schema Enforcement -> App
```

| Method | Description | Pros/Cons |
|--------|-------------|-----------|
| **Prompt-only** | "Respond in JSON with keys: ..." | Simple, but prone to drift |
| **Model-native schema** | OpenAI Function Calling / Gemini response_schema | Enforces schema at generation |
| **Framework tools** | LangChain StructuredTool, Guardrails, Instructor | Built-in validation layers |

---

## Prompt-Based Structured Output

The simplest approach - just ask the LLM to return structured data:

```python
prompt = """
Suggest three movies for someone who enjoys science fiction.
Respond ONLY in valid JSON with this structure:
[
  { "title": string, "year": integer, "genre": string }
]
"""

response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": prompt}]
)

# Output:
# [
#   { "title": "Arrival", "year": 2016, "genre": "Science Fiction" },
#   { "title": "Ex Machina", "year": 2014, "genre": "Science Fiction" },
#   { "title": "Blade Runner 2049", "year": 2017, "genre": "Science Fiction" }
# ]
```

### Limitations of Prompt-Only Approach
- LLM may not always follow the schema exactly
- No automatic type validation
- May include extra text or markdown formatting
- Inconsistent field names across calls

---

## Complete Pipeline: PDF to Database

A real-world example of extracting structured data from PDFs and storing in a database:

```python
import os
import pdfplumber
import json
import mysql.connector
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Step 1: Extract text from PDF
with pdfplumber.open("report.pdf") as pdf:
    raw_text = "\n".join([page.extract_text() for page in pdf.pages])

# Step 2: Generate structured output using LLM
prompt = f"""
Extract the following fields from this report:
- patient_name
- age
- symptoms
- diagnosis
Return a JSON object.

Report:
{raw_text}
"""

response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": prompt}]
)

structured_data = json.loads(response.choices[0].message.content)

# Step 3: Save to Database
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="password",
    database="medical_db"
)
cursor = conn.cursor()

cursor.execute(
    "INSERT INTO patients (name, age, symptoms, diagnosis) VALUES (%s, %s, %s, %s)",
    (
        structured_data["patient_name"],
        structured_data["age"],
        structured_data["symptoms"],
        structured_data["diagnosis"]
    )
)
conn.commit()
```

---

## PydanticAI: Validating Structured Output

### What is PydanticAI?

A toolkit that uses **Pydantic models** to validate and parse LLM outputs into clean, typed Python objects.

**Benefits:**
- Enforces type safety and required fields
- Provides clear error messages on invalid output
- Supports nested schemas for complex data

**GitHub:** https://github.com/pydantic/pydantic-ai

### Installation

```bash
pip install pydantic
```

### Define a Pydantic Model

```python
from pydantic import BaseModel, Field, ValidationError

class PatientSummary(BaseModel):
    name: str
    age: int = Field(..., ge=0)  # Must be >= 0
    diagnosis: str
    summary: str
```

### Complete PydanticAI Example

```python
import os
import json
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class PatientSummary(BaseModel):
    name: str
    age: int = Field(..., ge=0)
    diagnosis: str
    summary: str

def get_structured_summary() -> str:
    """Prompt LLM to return structured output."""
    prompt = """
    Extract patient info and return as JSON:
    {
      "name": "John Doe",
      "age": 45,
      "diagnosis": "Crohn's Disease",
      "summary": "Brief summary of the condition and treatment"
    }
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def validate_output(output: str) -> PatientSummary:
    """Validate LLM output with Pydantic."""
    try:
        data = json.loads(output)
        return PatientSummary.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as e:
        print("Validation failed:", e)
        raise

if __name__ == "__main__":
    print("Getting structured output from LLM...")
    output = get_structured_summary()

    print("Validating with Pydantic...")
    validated = validate_output(output)

    print("\nValidated Patient Info:")
    print(validated.model_dump_json(indent=2))
```

**Output:**
```json
{
  "name": "John Doe",
  "age": 45,
  "diagnosis": "Crohn's Disease",
  "summary": "Brief summary of the condition and treatment"
}
```

### Pydantic Model Features

```python
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from datetime import date

class MedicalRecord(BaseModel):
    patient_id: str
    name: str
    age: int = Field(..., ge=0, le=150)  # Constraints
    diagnosis: str
    medications: List[str] = []  # Default empty list
    notes: Optional[str] = None  # Optional field
    visit_date: date

    @field_validator('name')
    @classmethod
    def name_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError('Name cannot be empty')
        return v.strip()
```

---

## LangChain + Pydantic Integration

Combining LangChain tools with Pydantic validation for robust structured output:

```python
from langchain.tools import tool
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage
import json

@tool("save_patient_summary", args_schema=PatientSummary)
def save_patient_summary_tool(data: PatientSummary) -> str:
    """Store a validated patient summary."""
    # In real code, persist to DB here
    return data.model_dump_json()

# Bind tool to LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0).bind_tools([save_patient_summary_tool])

prompt = """Extract patient info from the text and CALL the tool with args:
Text:
- Name: Jane Smith
- Age: 32
- Dx: Ulcerative Colitis
- Plan: 5-ASA; monitor symptoms.
Return nothing else; just call the tool."""

ai_msg = llm.invoke([HumanMessage(content=prompt)])

# Execute tool(s)
results = []
for call in getattr(ai_msg, "tool_calls", []) or []:
    name = call["name"]
    args = call["args"] if isinstance(call, dict) else call.args

    # Validate explicitly (tool already validates via args_schema)
    validated = PatientSummary.model_validate(args)
    out = save_patient_summary_tool.func(validated)
    results.append({"tool": name, "output": out})

print("Tool results:", json.dumps(results, indent=2))
```

---

## Key Takeaways

### LLMs as Instruments

| Capability | Description |
|------------|-------------|
| **Data Processing** | Process and structure unstructured data from PDFs, HTML, and plain text |
| **Data Cleansing** | Normalization, deduplication, and schema alignment at scale |
| **Structured Output** | Return JSON/YAML/tables for easy integration with databases and APIs |
| **Function Calling** | Safely invoke external tools using schemas |
| **Agents** | Orchestrate complex workflows with memory, tool use, and multi-step reasoning |

### Best Practices Summary

```
+-------------------------------------------------------------+
|                   LLM PIPELINE CHECKLIST                    |
+-------------------------------------------------------------+
| Use appropriate chunking strategy for your data             |
| Add metadata enrichment for RAG pipelines                   |
| Define JSON schemas for function calling                    |
| Validate outputs with Pydantic                              |
| Use LangChain for complex multi-tool workflows              |
| Handle errors gracefully (JSON decode, validation)          |
| Start simple, add complexity as needed                      |
+-------------------------------------------------------------+
```

---

## Quick Reference

### Pydantic Model Cheat Sheet

```python
from pydantic import BaseModel, Field
from typing import List, Optional

class MyModel(BaseModel):
    # Required field
    name: str

    # With constraints
    age: int = Field(..., ge=0, le=150)

    # Optional field
    notes: Optional[str] = None

    # List with default
    tags: List[str] = []

    # Validate and convert
    def model_dump_json(self, indent=2):
        return super().model_dump_json(indent=indent)
```

### JSON Validation Pattern

```python
import json
from pydantic import ValidationError

def safe_parse(llm_output: str, model_class):
    """Safely parse and validate LLM output."""
    try:
        # Remove markdown code blocks if present
        cleaned = llm_output.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]

        data = json.loads(cleaned)
        return model_class.model_validate(data)
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        return None
    except ValidationError as e:
        print(f"Validation error: {e}")
        return None
```

### Structured Output Approaches

```
+-------------------------------------------------------------+
|              STRUCTURED OUTPUT METHODS                       |
+-------------------------------------------------------------+
| 1. Prompt-only    -> Simple but unreliable                  |
| 2. JSON mode      -> OpenAI's response_format parameter     |
| 3. Function call  -> Schema enforced at generation          |
| 4. Pydantic       -> Post-generation validation             |
| 5. Instructor     -> Pydantic + retry logic built-in        |
+-------------------------------------------------------------+
```

### OpenAI JSON Mode

```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}],
    response_format={"type": "json_object"}  # Ensures valid JSON
)
```

---

## Resources & Further Reading

### GitHub Repositories

| Repository | Description |
|------------|-------------|
| [OpenAI Cookbook](https://github.com/openai/openai-cookbook) | Function calling examples |
| [LangChain](https://github.com/langchain-ai/langchain) | Tools, loaders, agents |
| [Unstructured](https://github.com/Unstructured-IO/unstructured) | Document parsing library |
| [PydanticAI](https://github.com/pydantic/pydantic-ai) | Validated LLM outputs |

### Colab Notebooks

- [LangChain PDF Ingestion](https://colab.research.google.com/github/langchain-ai/langchain/blob/master/cookbook/pdf_ingestion.ipynb)
- [OpenAI Function Calling Demo](https://colab.research.google.com/github/openai/openai-cookbook/blob/main/examples/Function_calling.ipynb)

### Documentation

- [LangChain Document Loaders](https://python.langchain.com/docs/how_to/#document-loaders)
- [OpenAI Function Calling Guide](https://platform.openai.com/docs/guides/function-calling)
- [Pydantic Documentation](https://docs.pydantic.dev/)

---

## Related Files

- `llm_api_setup.md` - LLM API configuration
- `pdf_extraction.md` - PDF parsing with pdfplumber, PyMuPDF, OCR
- `chunking_strategies.md` - Document chunking for LLMs
- `function_calling.md` - Function calling and tools

---

## See Also

**Prerequisites**
- [LLM API Setup](llm_api_setup.md) - Configuring API access before generating structured output
- [Data Foundations](data_foundations.md) - Understanding data types and validation basics in Python/Pandas

**Related Concepts**
- [Function Calling](function_calling.md) - Function calling uses JSON schemas similar to structured output validation
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Crafting prompts that reliably produce structured output
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - Different LLMs have varying support for structured output modes

**Advanced Topics**
- [RAG Architectures](../../rag-retrieval/reference/rag_architectures.md) - Structured output enables clean data flow in RAG pipelines
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Evaluating the accuracy of extracted structured data
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Fine-tuning models to produce better structured output

---

## Changelog

- **2026-01**: Initial version from Hebrew University AI Engineering Lecture 2
