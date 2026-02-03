# Function Calling & LangChain Tools

> **Source**: Hebrew University AI Engineering Course - Lecture 2
> **Topic**: Function calling, tool use, and LangChain agents
> **Instructor**: Dr. Zvi Ben Ami, 2026

---

## Table of Contents

1. [What is Function Calling?](#what-is-function-calling)
2. [Step-by-Step Implementation](#step-by-step-implementation)
3. [The @tool Decorator](#the-tool-decorator)
4. [Multiple Tools Example](#multiple-tools-example)
5. [LangChain Tools & Agents](#langchain-tools--agents)
6. [Comparison: Direct API vs LangChain Agent](#comparison-direct-api-vs-langchain-agent)
7. [Quick Reference](#quick-reference)

---

## What is Function Calling?

Function calling allows LLMs to **invoke external tools or APIs** based on user intent. You define your tool using a JSON Schema - the model reads this and calls the tool with valid arguments.

**Enables structured, safe, and controllable interaction with code, APIs, and business logic.**

### The Function Calling Flow

```
User prompt -> LLM decides -> fills parameters -> calls function -> returns structured output
```

### Example Use Cases

- Get weather by location
- Search medical database
- Summarize document
- Trigger notification
- Query database
- Send email/notification

---

## Step-by-Step Implementation

### Step 1: Define the Tool with JSON Schema

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather for a given location using WeatherAPI.com",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name (e.g. 'London')"
                    }
                },
                "required": ["location"]
            }
        }
    }
]
```

**Schema Components:**

| Component | Purpose |
|-----------|---------|
| `name` | Function identifier (used in call) |
| `description` | What the function does (for LLM to understand) |
| `parameters` | Input specification using JSON Schema |

### Step 2: Send User Prompt with Tools

```python
from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "user", "content": "What's the weather like in London?"}
    ],
    tools=tools,
    tool_choice="auto"  # LLM decides when to use tools
)
```

### Step 3: LLM Fills Parameters

The LLM constructs a valid JSON object according to the schema:
```json
{"location": "London"}
```

```python
tool_calls = response.choices[0].message.tool_calls

if tool_calls:
    for call in tool_calls:
        args = eval(call.function.arguments)  # Or json.loads()
```

### Step 4: Execute the Function

```python
import requests

WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")

def get_current_weather(location: str) -> dict:
    """Fetch current weather from WeatherAPI."""
    print(f"Fetching weather for: {location}")

    url = "http://api.weatherapi.com/v1/current.json"
    params = {
        "key": WEATHER_API_KEY,
        "q": location,
        "aqi": "no"
    }

    response = requests.get(url, params=params)
    data = response.json()
    current = data["current"]

    return {
        "location": data["location"]["name"],
        "region": data["location"]["region"],
        "country": data["location"]["country"],
        "temperature_c": current["temp_c"],
        "condition": current["condition"]["text"],
        "wind_kph": current["wind_kph"]
    }

# Execute
result = get_current_weather(**args)
```

### Step 5: Return Structured Output

The structured result is converted back into natural language:
```
London, UK: 21.0C, Partly cloudy (Wind: 12.4 kph)
```

---

## The @tool Decorator

A more Pythonic and concise way to define tools, replacing manual JSON schema definitions.

**Why use @tool?**
- Eliminates boilerplate JSON schema
- Type hints define parameter types automatically
- Docstrings become tool descriptions
- Functions can be passed directly to `tools=[...]`

```python
from langchain.tools import tool

@tool
def get_current_weather(location: str) -> dict:
    """Returns the current weather for a given city using WeatherAPI"""
    print(f"Fetching weather for: {location}")
    # ... implementation
```

> This decorator works in both vanilla OpenAI and LangChain

---

## Multiple Tools Example

When the LLM needs to call multiple tools in one request, you need to handle the tool routing properly:

```python
import os, json, requests
from openai import OpenAI

# ---------- Local tool implementations ----------
def get_color_fact(color: str) -> str:
    """Return a fun fact about a color."""
    facts = {
        "blue": "Blue is the most commonly used favorite color worldwide.",
        "red": "Red is the first color a baby sees.",
        "yellow": "Yellow is the most luminous color.",
    }
    return facts.get(color.lower(), "I don't have a specific fact for that color.")

def get_current_weather(location: str) -> dict:
    """Get the current weather using WeatherAPI.com."""
    api_key = os.getenv("WEATHERAPI_KEY")
    if not api_key:
        return {"error": "Missing WEATHERAPI_KEY env var."}
    try:
        r = requests.get(
            "https://api.weatherapi.com/v1/current.json",
            params={"key": api_key, "q": location, "aqi": "no"},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
        return {
            "location": f'{data["location"]["name"]}, {data["location"]["country"]}',
            "temp_c": data["current"]["temp_c"],
            "condition": data["current"]["condition"]["text"],
        }
    except Exception as e:
        return {"error": str(e)}

# ---------- Tool schemas ----------
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather for a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"}
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_color_fact",
            "description": "Return a short fun fact about a given color",
            "parameters": {
                "type": "object",
                "properties": {
                    "color": {"type": "string", "description": "Color name"}
                },
                "required": ["color"],
                "additionalProperties": False,
            },
        },
    },
]

# ---------- Chat flow with tool routing ----------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

messages = [
    {"role": "system", "content": "Be concise. Use only the tools provided."},
    {"role": "user", "content": "Two things: What's the weather in Tel Aviv, and a fun fact about blue."},
]

# First model pass: let it pick tools
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    tools=tools,
    tool_choice="auto",
)

assistant_msg = resp.choices[0].message
messages.append(assistant_msg)

# Execute tool calls and append results
tool_outputs = []
if assistant_msg.tool_calls:
    for call in assistant_msg.tool_calls:
        fn_name = call.function.name
        args = json.loads(call.function.arguments or "{}")

        if fn_name == "get_current_weather":
            result = get_current_weather(**args)
        elif fn_name == "get_color_fact":
            result = {"fact": get_color_fact(**args)}
        else:
            result = {"error": f"Unknown function: {fn_name}"}

        # Append tool result with required role="tool"
        tool_outputs.append({
            "role": "tool",
            "tool_call_id": call.id,
            "name": fn_name,
            "content": json.dumps(result, ensure_ascii=False),
        })

    messages.extend(tool_outputs)

# Second model pass: synthesize final reply
final = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages
)

print(final.choices[0].message.content)
# -> "Tel Aviv is 24C and sunny. Fun fact: Blue is the most commonly used favorite color worldwide."
```

**Key Pattern:**
```
1. First API call -> LLM decides which tools to call
2. Execute each tool locally
3. Append results as "tool" role messages
4. Second API call -> LLM synthesizes final answer
```

---

## LangChain Tools & Agents

### What is LangChain?

**LangChain** is an open-source framework that simplifies the integration of language models with real-world data, tools, and APIs.

**Key Features:**
- Abstractions for calling external functions
- Managing conversation state
- Retrieving documents
- Making decisions dynamically

> Makes it ideal for building LLM-based applications that are interactive, context-aware, and tool-enabled.

### Installation

```bash
pip install langchain langchain-openai
```

**Website:** https://www.langchain.com/

### Key Concepts

| Concept | Description |
|---------|-------------|
| **LangChain** | Framework to build applications with LLMs + tools + memory + retrieval |
| **Tool** | A Python function with metadata, callable by the LLM |
| **Agent** | Controls the logic and tool usage based on the prompt |
| **OPENAI_FUNCTIONS** | Agent type that supports OpenAI's native tool-calling mechanism |

### Why Use LangChain Agent Instead of Direct API?

**Key Benefits:**
- **Agent logic is built-in**: Parses tool calls automatically, executes functions, sends results back
- **Automatic chaining**: Model can call multiple tools in sequence (e.g., get capital -> fetch weather)
- **Verbose debugging**: `verbose=True` shows the reasoning process

### Define a LangChain Tool

```python
import os
import requests
from langchain.tools import tool
from langchain.chat_models import ChatOpenAI
from langchain.agents import initialize_agent
from langchain.agents.agent_types import AgentType

@tool
def get_current_weather(location: str) -> dict:
    """Returns the current weather for a given city using WeatherAPI"""
    print(f"Fetching weather for: {location}")
    # ... API call implementation
    return weather_data
```

### Create an Agent

The agent receives a list of tools and a language model. It interprets the user's request and autonomously selects and invokes the correct tool.

```python
# Initialize LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# Create agent with tools
agent = initialize_agent(
    tools=[get_current_weather],
    llm=llm,
    agent=AgentType.OPENAI_FUNCTIONS,
    verbose=True  # Shows reasoning steps
)

# Run the agent
response = agent.run("What's the weather like in London?")
```

### What Happens Behind the Scenes

1. **Prompt**: User says, "What's the weather in London?"
2. **LLM Reasoning**: Agent parses intent and selects the right tool
3. **Tool Call**: Builds valid JSON input: `{"location": "London"}`
4. **Execution**: Python function runs and returns structured result
5. **Response**: LLM formats output into natural language

> This setup allows LLMs to act like **intelligent agents** that reason and execute API calls dynamically - not just text generation.

### Use Cases

- Workflows involving multiple steps
- Business logic integration
- Dynamic data pipelines
- Multi-tool orchestration

---

## Comparison: Direct API vs LangChain Agent

| Feature | Direct API Call | LangChain Agent |
|---------|----------------|-----------------|
| **Tool call parsing** | Manual | Automatic |
| **Multi-step reasoning** | You implement | Built-in |
| **Code length** | Short for single call | Short for multi-step workflows |
| **Flexibility** | Maximum control | Quick prototyping |
| **Debugging** | Manual print/logging | `verbose=True` built-in |

**When to use Direct API:**
- Simple, single-tool calls
- Maximum control over the flow
- Production systems with specific requirements

**When to use LangChain Agent:**
- Multi-step reasoning required
- Rapid prototyping
- Complex workflows with tool chaining

---

## Quick Reference

### Function Calling Checklist

```
1. Define tool schema (JSON Schema format)
2. Send prompt with tools to LLM
3. Parse tool_calls from response
4. Execute function with args
5. Return result to user (or back to LLM)
```

### Tool Schema Template

```python
{
    "type": "function",
    "function": {
        "name": "function_name",
        "description": "What the function does",
        "parameters": {
            "type": "object",
            "properties": {
                "param1": {"type": "string", "description": "..."},
                "param2": {"type": "integer", "description": "..."}
            },
            "required": ["param1"],
            "additionalProperties": False
        }
    }
}
```

### LangChain Agent Quick Setup

```python
from langchain.tools import tool
from langchain.chat_models import ChatOpenAI
from langchain.agents import initialize_agent, AgentType

@tool
def my_tool(arg: str) -> str:
    """Tool description for LLM"""
    return result

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
agent = initialize_agent(
    tools=[my_tool],
    llm=llm,
    agent=AgentType.OPENAI_FUNCTIONS,
    verbose=True
)
response = agent.run("User query here")
```

### Multiple Tools Pattern

```
+-------------------------------------------------------------+
|                 MULTI-TOOL FLOW                              |
+-------------------------------------------------------------+
| 1. Define multiple tool schemas                              |
| 2. First API call: LLM decides which tools to use           |
| 3. Route tool calls to correct functions                     |
| 4. Execute each function                                     |
| 5. Append results as role="tool" messages                    |
| 6. Second API call: LLM synthesizes final answer            |
+-------------------------------------------------------------+
```

---

## Related Files

- `llm_api_setup.md` - LLM API configuration
- `pdf_extraction.md` - PDF parsing with pdfplumber, PyMuPDF, OCR
- `chunking_strategies.md` - Document chunking for LLMs
- `structured_output.md` - Pydantic validation and JSON output

---

## See Also

**Prerequisites**
- [LLM API Setup](llm_api_setup.md) - Setting up API keys and providers before using function calling
- [LLM Ecosystem](../../transformers-llm/reference/llm_ecosystem.md) - Understanding which models support function calling

**Related Concepts**
- [Structured Output](structured_output.md) - Combining function calling with Pydantic validation for reliable outputs
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Crafting prompts that effectively trigger tool use
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Similar callback/hook patterns used in model training

**Advanced Topics**
- [RAG Architectures](../../rag-retrieval/reference/rag_architectures.md) - Agentic RAG systems that use function calling for retrieval
- [Code Templates](../../pytorch-mastery/reference/code_templates.md) - Reusable patterns that can be exposed as tools
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Using local models with tool calling capabilities

---

## Changelog

- **2026-01**: Initial version from Hebrew University AI Engineering Lecture 2
- **2026-01-22**: Added Multiple Tools Example and Direct API vs LangChain comparison
