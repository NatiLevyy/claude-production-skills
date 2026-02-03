# PDF Extraction & OCR Guide

> **Source**: Hebrew University AI Engineering Course - Lecture 2
> **Topic**: PDF ingestion, text extraction, and OCR for scanned documents
> **Instructor**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [Data Ingestion Overview](#data-ingestion-overview)
2. [Text Document Extraction](#text-document-extraction)
3. [HTML Parsing](#html-parsing)
4. [PDF Ingestion Libraries](#pdf-ingestion-libraries)
5. [PDF Extraction Code Examples](#pdf-extraction-code-examples)
6. [OCR & Scanned PDF Extraction](#ocr--scanned-pdf-extraction)
7. [Quick Reference Card](#quick-reference-card)

---

## Data Ingestion Overview

### LLM-Assisted Data Pipeline

```
+---------------------------------------------------------------------+
|                    DATA INGESTION & CLEANSING                       |
+---------------------------------------------------------------------+
| Diverse Source Ingestion                                            |
|   - Text Sources (TXT, CSV, JSON)                                   |
|   - Web & HTML (requests, BeautifulSoup)                            |
|   - PDFs & Scanned Docs (pdfplumber, PyMuPDF, OCR)                  |
+---------------------------------------------------------------------+
| Preprocessing Pipelines                                             |
|   - Normalization (text cleaning, encoding)                         |
|   - Noise Filtering (headers, footers, boilerplate)                 |
|   - Schema Alignment (consistent field names)                       |
+---------------------------------------------------------------------+
| LLM-Assisted Cleansing Tasks                                        |
|   - Entity Standardization (names, dates, addresses)                |
|   - Error Correction & Deduplication                                |
|   - Content Extraction (structured from unstructured)               |
+---------------------------------------------------------------------+
| Chunking & Context Management                                       |
|   - Semantic Splitting (by topic/section)                           |
|   - Token Budgeting (fit context window)                            |
+---------------------------------------------------------------------+
| Integration Patterns                                                |
|   - Function Calling / Tool Use                                     |
|   - Orchestration (LangChain, etc.)                                 |
+---------------------------------------------------------------------+
```

---

## Text Document Extraction

### Basic Pattern: Read -> Prompt -> LLM

```python
import os
from openai import OpenAI

# Set up OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def read_file(file_path: str) -> str:
    """Read text file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()

def create_prompt(note_text: str, task_prompt: str) -> str:
    """Combine the task-specific prompt with the text."""
    return f"{task_prompt}\n\n{note_text}"

def process_text(full_prompt: str) -> str:
    """Send a custom prompt (including text) to the LLM."""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": full_prompt}]
    )
    return response.choices[0].message.content
```

### Multi-Task Text Processing

```python
if __name__ == "__main__":
    file_path = "local_data/encounter_note.txt"
    note_text = read_file(file_path)

    # Define task-specific prompts
    task_prompts = {
        "summarization": "Summarize the following clinical encounter in 2 sentences:",

        "metadata_extraction": """Extract the following fields:
            - Patient Name
            - Date of Birth
            - Visit Date
            - Chief Complaint
            - Diagnosis
            - Medications Mentioned
            - Lab Tests Ordered
            - Follow-Up Instructions""",

        "translation": "Translate the following text to English:",

        "query_rewriting": """Reformulate the following into a structured
            database query or JSON.
            Also flag any regulatory/PHI compliance issues:"""
    }

    # Process each task
    for task in task_prompts:
        full_prompt = create_prompt(note_text, task_prompts[task])
        output = process_text(full_prompt)
        print(f"\n{task.upper()} Result:")
        print(output)
```

### Example Outputs

**Summarization Result:**
> Michael Robinson, a 45-year-old with a history of hypertension and smoking, presents with chest discomfort and shortness of breath during moderate physical activity. Suspected stable angina is the leading diagnosis, with a plan for a stress test and lipid panel, starting low-dose aspirin, continuing atenolol, and scheduling a cardiology consult within 1 week.

**Metadata Extraction Result:**
```
- Patient Name: Michael Robinson
- Date of Birth: 08/14/1978
- Visit Date: 2024-04-10
- Chief Complaint: Patient reports chest discomfort and shortness of breath during moderate physical activity
- Diagnosis: Suspected stable angina. Rule out acute coronary syndrome.
- Medications Mentioned: low-dose aspirin and atenolol
- Lab Tests Ordered: stress test and lipid panel
- Follow-Up Instructions: Schedule cardiology consult within 1 week
```

---

## HTML Parsing

### Full Pipeline: Fetch -> Parse -> Summarize

```python
import os
import requests
from bs4 import BeautifulSoup
from openai import OpenAI

# Set up OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def fetch_article_html(url: str) -> str:
    """Download HTML content from a webpage."""
    response = requests.get(url)
    response.raise_for_status()
    return response.text

def parse_article(html: str) -> str:
    """Extract main article text using BeautifulSoup."""
    soup = BeautifulSoup(html, "html.parser")

    # This works for many articles
    title = soup.find("h1").text.strip()
    paragraphs = [p.text.strip() for p in soup.find_all("p") if p.text.strip()]
    body = "\n".join(paragraphs[:5])  # Use first 5 paragraphs for brevity

    return f"Title: {title}\n\n{body}"

def ask_llm_to_summarize(article_text: str) -> str:
    """Send article content to LLM for summarization."""
    prompt = f"Summarize the following health article in 3 sentences:\n\n{article_text}"

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    # Article URL
    url = "https://www.health.harvard.edu/heart-health/reading-the-new-blood-pressure-guidelines"

    html = fetch_article_html(url)
    article_text = parse_article(html)
    summary = ask_llm_to_summarize(article_text)

    print("\nArticle Summary:")
    print(summary)
```

### Common Pitfalls

1. **Website structure varies** - `soup.find("h1")` might not work everywhere
2. **Rate limiting** - Add delays between requests
3. **robots.txt** - Respect website crawling policies
4. **Dynamic content** - May need Selenium for JavaScript-rendered pages

---

## PDF Ingestion Libraries

### Library Comparison Table

| Library | Strengths | Notes |
|---------|-----------|-------|
| **pdfplumber** | Best for layout-aware parsing and tables | Preserves line breaks, handles multi-column PDFs, supports table extraction |
| **PyMuPDF (fitz)** | Very fast and accurate | Great for plain text and layout-aware parsing; supports image & metadata extraction |
| **PyMuPDFLoader** | LangChain-native, LLM-ready chunks | Wraps PyMuPDF for LangChain; returns Document objects ready for LLMs, great for pipelines |
| **PyPDF2** | Simple text extraction, widely used | Not great with formatting or complex layout |
| **pdfminer.six** | Low-level and powerful | Good control over layout, character positioning, but complex to use |
| **unstructured** | LLM-ready output formats | Produces structured Markdown/JSON/HTML, ideal for document pipelines |
| **Tika** | Handles a wide range of formats | Uses Apache Tika under the hood (requires Java), returns metadata and text |

### Task-Based Recommendations

| Task | Recommended Parser |
|------|-------------------|
| Simple text extraction | PyPDF2, pdfplumber, PyMuPDFLoader |
| Layout-aware extraction | pdfplumber, PyMuPDF, PyMuPDFLoader |
| Table parsing | **pdfplumber** (best!) |
| Complex documents / lots of noise | unstructured, pdfminer.six |
| LLM pipelines with Markdown or JSON | unstructured, PyMuPDFLoader |
| Batch ingesting scanned documents | Tika (with OCR), or unstructured + OCR |

### Installation

```bash
pip install pdfplumber
pip install pymupdf  # For PyMuPDF (fitz)
pip install pypdf2
pip install pdfminer.six
pip install unstructured
pip install apache-tika  # Requires Java
```

---

## PDF Extraction Code Examples

### PDF Extraction with pdfplumber

```python
import os
import pdfplumber
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def extract_text_from_pdf(file_path: str) -> str:
    """Extract all text from a PDF file using pdfplumber."""
    with pdfplumber.open(file_path) as pdf:
        text = "\n".join(
            page.extract_text() for page in pdf.pages
            if page.extract_text()
        )
    return text

def summarize_pdf_text(text: str) -> str:
    """Send extracted PDF text to LLM for summarization."""
    prompt = f"Summarize the following patient medical report in 2 sentences:\n\n{text}"

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    pdf_path = "local_data/Crohn's Disease - Harvard Health.pdf"
    text = extract_text_from_pdf(pdf_path)
    summary = summarize_pdf_text(text)

    print("\nSummary:")
    print(summary)
```

**Output:**
> Crohn's Disease is an inflammatory bowel disease that causes inflammation and injury to the intestines. It is a chronic condition that typically begins between ages 15 and 40, with symptoms including abdominal pain, diarrhea with blood, sores around the anus, and more.

### Table Extraction with pdfplumber

```python
import pdfplumber

def extract_tables_from_pdf(file_path: str):
    """Extract tables from PDF using pdfplumber."""
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            tables = page.extract_tables()
            for j, table in enumerate(tables):
                print(f"\nPage {i+1}, Table {j+1}:")
                for row in table:
                    print(row)
```

### PyMuPDF (fitz) - Fast Text Extraction

```python
import fitz  # PyMuPDF

def extract_text_with_pymupdf(file_path: str) -> str:
    """Fast text extraction using PyMuPDF."""
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text

def extract_images_from_pdf(file_path: str, output_dir: str):
    """Extract images from PDF."""
    doc = fitz.open(file_path)
    for page_num, page in enumerate(doc):
        images = page.get_images(full=True)
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]

            with open(f"{output_dir}/page{page_num}_img{img_index}.{image_ext}", "wb") as f:
                f.write(image_bytes)
    doc.close()
```

### LangChain PyMuPDFLoader

```python
from langchain_community.document_loaders import PyMuPDFLoader

def load_pdf_for_langchain(file_path: str):
    """Load PDF as LangChain Document objects."""
    loader = PyMuPDFLoader(file_path)
    documents = loader.load()

    for doc in documents:
        print(f"Page {doc.metadata.get('page', 'N/A')}:")
        print(doc.page_content[:500])  # First 500 chars
        print("---")

    return documents
```

---

## OCR & Scanned PDF Extraction

### The Problem

Many PDFs (especially scans) contain **images of text** rather than selectable text, making them unreadable for standard text parsers.

### Solution: LLM + OCR Pipeline

```
Scanned PDF -> OCR (pytesseract) -> Raw Text -> LLM -> Structured Output
```

### Tool Comparison

| Tool | Purpose | Notes |
|------|---------|-------|
| **pytesseract** | OCR engine to extract text from images | Works with pdf2image for scanned PDFs |
| **pdfplumber** | Text & layout extraction (if selectable text exists) | Best for non-scanned PDFs |
| **unstructured** | Preprocessing + chunking for LLMs | Great for semi-structured docs |

### Installation

```bash
# Install Python packages
pip install pytesseract pdf2image

# Install system dependencies:
# Windows: Download Poppler from https://github.com/oschwartz10612/poppler-windows
# Mac: brew install poppler tesseract
# Linux: apt-get install poppler-utils tesseract-ocr
```

### Complete OCR Pipeline Code

```python
from pdf2image import convert_from_path
import pytesseract
from openai import OpenAI
import os

# Convert scanned PDF to images
# WARNING: Install poppler and tesseract on your machine first!
images = convert_from_path(
    "local_data/Crohns_Disease_Scanned.pdf",
    dpi=300,
    poppler_path=r"C:\Program Files\poppler-24.08.0\Library\bin"  # Windows path
)

# OCR to extract text from all pages
ocr_text = "\n".join(pytesseract.image_to_string(img) for img in images)

# Summarize using LLM
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": f"Summarize this scanned document:\n{ocr_text}"}]
)

print(response.choices[0].message.content)
```

### Common Issues

1. **Poppler not found**: Set `poppler_path` explicitly on Windows
2. **Tesseract not found**: Add to PATH or set `pytesseract.pytesseract.tesseract_cmd`
3. **Low quality OCR**: Increase `dpi=300` or higher for better results
4. **Hebrew/RTL text**: Use `lang='heb'` parameter in `image_to_string()`

---

## Quick Reference Card

### PDF Library Quick Pick

```
Simple text       -> PyPDF2, pdfplumber
Tables            -> pdfplumber
Speed             -> PyMuPDF
LangChain/RAG     -> PyMuPDFLoader, unstructured
Scanned/OCR       -> Tika, unstructured + OCR
```

### OCR Setup Checklist

```bash
# 1. Install Python packages
pip install pytesseract pdf2image

# 2. Install Tesseract
# Windows: Download installer from https://github.com/UB-Mannheim/tesseract/wiki
# Mac: brew install tesseract
# Linux: apt-get install tesseract-ocr

# 3. Install Poppler (for pdf2image)
# Windows: Download from https://github.com/oschwartz10612/poppler-windows
# Mac: brew install poppler
# Linux: apt-get install poppler-utils

# 4. Set paths in Python if needed
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

### Common OCR Languages

```python
# English (default)
pytesseract.image_to_string(img)

# Hebrew
pytesseract.image_to_string(img, lang='heb')

# Multiple languages
pytesseract.image_to_string(img, lang='eng+heb')
```

---

## Related Files

- `llm_api_setup.md` - LLM API configuration
- `chunking_strategies.md` - Document chunking for LLMs
- `function_calling.md` - Function calling and tools
- `structured_output.md` - Pydantic validation and JSON output

---

## See Also

**Prerequisites**
- [Text Preprocessing](../../nlp-classical/reference/text_preprocessing.md) - Cleaning and normalizing extracted text before further processing
- [Data Foundations](data_foundations.md) - Working with extracted data in Pandas DataFrames

**Related Concepts**
- [Chunking Strategies](chunking_strategies.md) - How to split extracted PDF content for LLM processing
- [Image Preprocessing](../../cnn-vision/reference/image_preprocessing.md) - Processing images extracted from PDFs or handling scanned documents

**Advanced Topics**
- [RAG Architectures](../../rag-retrieval/reference/rag_architectures.md) - End-to-end pipelines that use PDF extraction as data ingestion
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Converting extracted text to vectors for semantic search
- [Vector Stores](../../rag-retrieval/reference/vector_stores.md) - Storing extracted and embedded content for retrieval

---

## Changelog

- **2026-01**: Initial version from Hebrew University AI Engineering Lecture 2
- **2026-01**: Added OCR extraction section
