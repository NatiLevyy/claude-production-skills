# Code Templates Reference

Complete code templates for building AI agent systems with Claude Agent SDK. Load this file when generating code after the architectural interview is complete.

## Table of Contents

- [A — Simple Agent Query](#a--simple-agent-query)
- [B — Custom MCP Tool](#b--custom-mcp-tool)
- [C — Sequential Pipeline (Multiple Agents)](#c--sequential-pipeline-multiple-agents)
- [D — Orchestrator with Subagents](#d--orchestrator-with-subagents)
- [E — Parallel Subagents](#e--parallel-subagents)
- [F — Safety Hooks](#f--safety-hooks)
- [G — RAG Integration](#g--rag-integration)
- [H — Full Project main.py](#h--full-project-mainpy)
- [I — Agent Definitions (YAML Config)](#i--agent-definitions-yaml-config)
- [J — Pipeline with Quality Loop](#j--pipeline-with-quality-loop)
- [K — Ralph Command Center Bridge](#k--ralph-command-center-bridge)
- [L — Full Agent: AgentDefinition + Skills + MCP + Conversational Loop](#l--full-agent-agentdefinition--skills--mcp--conversational-loop)

---

## A — Simple Agent Query

```python
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

async def main():
    options = ClaudeAgentOptions(
        system_prompt="""You are a Market Research Analyst.
Your goal is to research AI productivity tools.
Background: You specialize in market analysis with 10 years experience.""",
        allowed_tools=["WebSearch", "WebFetch", "Read"],
        max_turns=10
    )

    async for message in query(
        prompt="Research top 5 AI productivity tools, their market size and trends",
        options=options
    ):
        if hasattr(message, "content"):
            for block in message.content:
                if block.type == "text":
                    print(block.text)

asyncio.run(main())
```

---

## B — Custom MCP Tool

```python
from claude_agent_sdk import tool, create_sdk_mcp_server, ClaudeAgentOptions, query

@tool("search_database", "Search internal product database", {"query": str, "limit": int})
async def search_database(args):
    # Your implementation here
    results = f"Found {args['limit']} results for: {args['query']}"
    return {"content": [{"type": "text", "text": results}]}

@tool("save_report", "Save analysis report to file", {"filename": str, "content": str})
async def save_report(args):
    with open(args["filename"], "w") as f:
        f.write(args["content"])
    return {"content": [{"type": "text", "text": f"Saved to {args['filename']}"}]}

# Create MCP server with custom tools
tools_server = create_sdk_mcp_server(
    name="my-tools",
    version="1.0.0",
    tools=[search_database, save_report]
)

# Use with agent
options = ClaudeAgentOptions(
    mcp_servers={"tools": tools_server},
    allowed_tools=["mcp__tools__search_database", "mcp__tools__save_report"]
)
```

---

## C — Sequential Pipeline (Multiple Agents)

```python
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

# Agent definitions as system prompts
RESEARCHER_PROMPT = """You are a Senior Market Researcher.
Goal: Research and gather comprehensive data on the given topic.
Output: Structured research findings with sources."""

STRATEGIST_PROMPT = """You are a Content Strategist.
Goal: Create actionable strategy based on research data.
Output: Strategy document with clear recommendations."""

WRITER_PROMPT = """You are a Professional Content Writer.
Goal: Transform strategy into compelling content.
Output: Polished, publication-ready content."""

async def run_pipeline(topic: str):
    # Stage 1: Research
    research_output = ""
    async for msg in query(
        prompt=f"Research this topic thoroughly: {topic}",
        options=ClaudeAgentOptions(
            system_prompt=RESEARCHER_PROMPT,
            allowed_tools=["WebSearch", "WebFetch"]
        )
    ):
        if hasattr(msg, "result"):
            research_output = msg.result

    # Stage 2: Strategy (receives research output)
    strategy_output = ""
    async for msg in query(
        prompt=f"Based on this research, create a content strategy:\n\n{research_output}",
        options=ClaudeAgentOptions(system_prompt=STRATEGIST_PROMPT)
    ):
        if hasattr(msg, "result"):
            strategy_output = msg.result

    # Stage 3: Writing (receives strategy output)
    async for msg in query(
        prompt=f"Write content based on this strategy:\n\n{strategy_output}",
        options=ClaudeAgentOptions(system_prompt=WRITER_PROMPT)
    ):
        if hasattr(msg, "result"):
            return msg.result

asyncio.run(run_pipeline("AI Agents in Healthcare"))
```

---

## D — Orchestrator with Subagents

```python
import asyncio
from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions

ORCHESTRATOR_PROMPT = """You are a Project Manager coordinating a research team.

You have access to specialized subagents:
1. research_agent - For gathering information
2. analysis_agent - For data analysis
3. writing_agent - For content creation

Delegate tasks appropriately and synthesize results.
Think step by step about which agent to use for each subtask."""

async def run_orchestrated_project(task: str):
    options = ClaudeAgentOptions(
        system_prompt=ORCHESTRATOR_PROMPT,
        allowed_tools=["Bash", "Read", "Edit", "WebSearch"],
        max_turns=20
    )

    async with ClaudeSDKClient(options=options) as client:
        await client.query(task)
        async for msg in client.receive_response():
            if hasattr(msg, "content"):
                for block in msg.content:
                    if block.type == "text":
                        print(block.text)

asyncio.run(run_orchestrated_project("Create a comprehensive market analysis report"))
```

**Note**: For the modern AgentDefinition pattern (recommended), see Template L.
The `AgentDefinition` class provides a cleaner way to define subagents with `description`, `prompt`, and `tools`. All subagent tools must also appear in the main agent’s `allowed_tools`.

---

## E — Parallel Subagents

```python
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

async def research_subtask(topic: str, focus: str) -> str:
    result = ""
    async for msg in query(
        prompt=f"Research {topic} focusing on: {focus}",
        options=ClaudeAgentOptions(
            system_prompt=f"You are a specialist in {focus}.",
            allowed_tools=["WebSearch", "WebFetch"]
        )
    ):
        if hasattr(msg, "result"):
            result = msg.result
    return result

async def parallel_research(topic: str):
    # Run multiple research agents in parallel
    tasks = [
        research_subtask(topic, "market size and growth"),
        research_subtask(topic, "key players and competition"),
        research_subtask(topic, "technology trends"),
        research_subtask(topic, "regulatory landscape")
    ]

    results = await asyncio.gather(*tasks)

    # Synthesize results
    combined = "\n\n".join([f"## {focus}\n{result}"
                            for focus, result in zip(
                                ["Market Size", "Competition", "Tech Trends", "Regulations"],
                                results
                            )])

    # Final synthesis agent
    async for msg in query(
        prompt=f"Synthesize these research findings into a cohesive report:\n\n{combined}",
        options=ClaudeAgentOptions(
            system_prompt="You are a senior analyst who synthesizes research."
        )
    ):
        if hasattr(msg, "result"):
            return msg.result

asyncio.run(parallel_research("AI in Healthcare"))
```

---

## F — Safety Hooks

```python
from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk.hooks import Hook

# Pre-execution hook for safety
def block_dangerous_commands(tool_name: str, tool_input: dict) -> dict:
    """Block dangerous bash commands."""
    if tool_name == "Bash":
        command = tool_input.get("command", "")
        dangerous = ["rm -rf", "sudo", "chmod 777", "> /dev/"]
        if any(d in command for d in dangerous):
            return {
                "decision": "block",
                "reason": f"Blocked dangerous command: {command}"
            }
    return {"continue_": True}

# Topic guardrail hook
def topic_guardrail(prompt: str) -> dict:
    """Block banned topics."""
    banned = ["politics", "religion", "personal_data"]
    if any(b in prompt.lower() for b in banned):
        return {
            "decision": "block",
            "reason": "This topic is outside my area of expertise."
        }
    return {"continue_": True}

# Apply hooks to options
options = ClaudeAgentOptions(
    hooks=[
        Hook(type="pre_tool", handler=block_dangerous_commands),
        Hook(type="pre_query", handler=topic_guardrail)
    ]
)
```

---

## G — RAG Integration

```python
import asyncio
from claude_agent_sdk import tool, create_sdk_mcp_server, query, ClaudeAgentOptions
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Initialize vector store (do once)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

@tool("rag_search", "Search internal knowledge base", {"query": str, "k": int})
async def rag_search(args):
    docs = vectorstore.similarity_search(args["query"], k=args.get("k", 3))
    results = []
    for i, doc in enumerate(docs):
        results.append(f"[KB-{i+1}] {doc.page_content[:500]}")
    return {"content": [{"type": "text", "text": "\n\n".join(results)}]}

rag_server = create_sdk_mcp_server(
    name="rag",
    version="1.0.0",
    tools=[rag_search]
)

async def rag_agent(question: str):
    options = ClaudeAgentOptions(
        system_prompt="""You are a research agent with access to an internal knowledge base.
Always search the knowledge base first using rag_search.
Cite your sources using [KB-#] notation.""",
        mcp_servers={"rag": rag_server},
        allowed_tools=["mcp__rag__rag_search"]
    )

    async for msg in query(prompt=question, options=options):
        if hasattr(msg, "result"):
            return msg.result

asyncio.run(rag_agent("What does our documentation say about authentication?"))
```

---

## H — Full Project main.py

```python
#!/usr/bin/env python3
"""
Multi-Agent System built with Claude Agent SDK
Works with Claude MAX subscription - no API keys needed
"""

import asyncio
import sys
from pathlib import Path

from claude_agent_sdk import query, ClaudeAgentOptions, ClaudeSDKClient
from claude_agent_sdk import tool, create_sdk_mcp_server

# Import custom tools
from tools.custom_tools import tools_server
# Import hooks
from hooks.safety_hooks import safety_hooks
# Import agent definitions
from agents.definitions import AGENTS

async def run_sequential(topic: str):
    """Run agents in sequence, passing outputs."""
    context = {"topic": topic}

    for agent_name in ["researcher", "strategist", "writer"]:
        agent = AGENTS[agent_name]
        prompt = agent["task_template"].format(**context)

        async for msg in query(
            prompt=prompt,
            options=ClaudeAgentOptions(
                system_prompt=agent["system_prompt"],
                allowed_tools=agent.get("tools", []),
                mcp_servers={"custom": tools_server} if agent.get("use_custom_tools") else {},
                hooks=safety_hooks
            )
        ):
            if hasattr(msg, "result"):
                context[f"{agent_name}_output"] = msg.result
                print(f"\n{'='*50}")
                print(f"{agent_name.upper()} completed")
                print(f"{'='*50}\n")

    return context.get("writer_output", "No output generated")

async def run_parallel(topic: str, focuses: list[str]):
    """Run multiple research agents in parallel."""
    async def single_research(focus: str):
        async for msg in query(
            prompt=f"Research {topic} focusing on: {focus}",
            options=ClaudeAgentOptions(
                system_prompt=f"You specialize in {focus} analysis.",
                allowed_tools=["WebSearch", "WebFetch"]
            )
        ):
            if hasattr(msg, "result"):
                return {"focus": focus, "result": msg.result}
        return {"focus": focus, "result": "No results"}

    results = await asyncio.gather(*[single_research(f) for f in focuses])
    return results

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <topic>")
        sys.exit(1)

    topic = " ".join(sys.argv[1:])
    print(f"Starting multi-agent analysis on: {topic}\n")

    result = asyncio.run(run_sequential(topic))
    print("\n" + "="*60)
    print("FINAL OUTPUT")
    print("="*60)
    print(result)

if __name__ == "__main__":
    main()
```

---

## I — Agent Definitions (YAML Config)

Optional YAML-driven agent configuration pattern:

```yaml
# config/prompts.yaml
researcher:
  system_prompt: |
    You are a Senior Market Researcher.
    Goal: Research and gather comprehensive data on the given topic.
    Background: You specialize in market analysis with 10 years experience.
    Think step by step before choosing a tool.
  task_template: "Research this topic thoroughly: {topic}"
  tools: ["WebSearch", "WebFetch"]
  max_turns: 10

strategist:
  system_prompt: |
    You are a Content Strategist.
    Goal: Create actionable strategy based on research data.
    Background: Expert in turning data into strategy.
  task_template: "Based on this research, create a content strategy:\n\n{researcher_output}"
  tools: []
  max_turns: 5

writer:
  system_prompt: |
    You are a Professional Content Writer.
    Goal: Transform strategy into compelling content.
    Background: Published author and content expert.
  task_template: "Write content based on this strategy:\n\n{strategist_output}"
  tools: ["Read", "Write"]
  max_turns: 10
```

**Loading in Python:**

```python
import yaml
from claude_agent_sdk import ClaudeAgentOptions

with open("config/prompts.yaml") as f:
    AGENTS = yaml.safe_load(f)

def get_agent_options(agent_name: str) -> ClaudeAgentOptions:
    agent = AGENTS[agent_name]
    return ClaudeAgentOptions(
        system_prompt=agent["system_prompt"],
        allowed_tools=agent.get("tools", []),
        max_turns=agent.get("max_turns", 10)
    )
```

---

## J — Pipeline with Quality Loop

```python
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

async def pipeline_with_loop(topic: str, max_iterations: int = 3):
    """Sequential pipeline with quality-check loop."""

    # Stage 1: Research (runs once)
    research_output = ""
    async for msg in query(
        prompt=f"Research this topic: {topic}",
        options=ClaudeAgentOptions(
            system_prompt="You are a thorough researcher.",
            allowed_tools=["WebSearch", "WebFetch"]
        )
    ):
        if hasattr(msg, "result"):
            research_output = msg.result

    # Stage 2-3: Generate + Evaluate (loops on failure)
    feedback = "First iteration - explore all options."
    quality_passed = False

    for iteration in range(1, max_iterations + 1):
        print(f"\n{'='*50}")
        print(f"ITERATION {iteration}/{max_iterations}")
        print(f"{'='*50}")

        # Generate
        generated = ""
        async for msg in query(
            prompt=f"Generate output based on:\nResearch: {research_output}\nFeedback: {feedback}",
            options=ClaudeAgentOptions(
                system_prompt="You are an expert content generator."
            )
        ):
            if hasattr(msg, "result"):
                generated = msg.result

        # Evaluate
        evaluation = ""
        async for msg in query(
            prompt=f"Evaluate this output critically:\n\n{generated}\n\nDoes it meet quality standards? Reply PASS or FAIL with feedback.",
            options=ClaudeAgentOptions(
                system_prompt="You are a strict quality evaluator. Be honest."
            )
        ):
            if hasattr(msg, "result"):
                evaluation = msg.result

        if "PASS" in evaluation.upper():
            quality_passed = True
            print(">>> QUALITY CHECK: PASSED!")
            break

        feedback = f"Iteration {iteration} failed. Evaluator said: {evaluation[:500]}"
        print(f">>> QUALITY CHECK: FAILED. Retrying...")

    if not quality_passed:
        print(f"Max iterations ({max_iterations}) reached. Using best result.")

    # Stage 4: Final report
    async for msg in query(
        prompt=f"Write final report.\nResearch: {research_output}\nContent: {generated}\nQuality: {'PASSED' if quality_passed else 'BEST EFFORT'}",
        options=ClaudeAgentOptions(
            system_prompt="You are an academic report writer."
        )
    ):
        if hasattr(msg, "result"):
            return msg.result

asyncio.run(pipeline_with_loop("Hebrew ASR Text Correction"))
```

---

## K — Ralph Command Center Bridge

Connects Claude Agent SDK agents to the Ralph Command Center dashboard for real-time monitoring.

```python
import os, uuid, threading
from datetime import datetime
from typing import Optional, Dict, Any
import requests

class RalphBridge:
    """Bridge between Claude Agent SDK and Ralph Command Center."""

    def __init__(self, project_name: str, api_key: str = None, base_url: str = "http://localhost:3001"):
        self.project_name = project_name
        self.api_key = api_key or os.getenv("RALPH_API_KEY", "")
        self.base_url = base_url
        self.session_id = uuid.uuid4().hex[:16]
        self._task_map = {}
        self._agent_ids = {}
        self._enabled = bool(self.api_key)

    def _headers(self):
        return {"Content-Type": "application/json", "X-API-Key": self.api_key}

    def _sanitize_id(self, text):
        return "".join(c if c.isalnum() or c == "-" else "-" for c in text.lower())[:50]

    def _post(self, path, data):
        if not self._enabled: return
        def _send():
            try:
                requests.post(f"{self.base_url}{path}", json=data, headers=self._headers(), timeout=5)
            except Exception: pass
        threading.Thread(target=_send, daemon=True).start()

    def register_agent(self, name: str, agent_type: str = "worker"):
        aid = self._sanitize_id(name)
        self._agent_ids[name] = aid
        self._post("/agents/register", {
            "agent_id": aid, "name": name, "type": agent_type,
            "project": self.project_name, "status": "idle",
        })

    def send_event(self, event_type, summary="", payload=None):
        self._post("/events", {
            "app": self._sanitize_id(self.project_name), "session_id": self.session_id,
            "event_type": event_type, "payload": payload or {}, "summary": summary[:500],
        })

    def agent_started(self, name: str):
        self.send_event("PostToolUse", f"{name} started", {"agent": name})

    def agent_completed(self, name: str, output: str = ""):
        self.send_event("AgentComplete", f"{name} completed", {"agent": name, "output_preview": output[:300]})

    def pipeline_started(self):
        self.send_event("UserPromptSubmit", f"Pipeline '{self.project_name}' started")

    def pipeline_completed(self, output: str = ""):
        self.send_event("Stop", f"Pipeline '{self.project_name}' completed",
                        {"output_preview": output[:300]})
```

**Usage in pipeline:**

```python
bridge = RalphBridge(project_name="my-agent-system")
bridge.pipeline_started()

for agent_name in agents:
    bridge.agent_started(agent_name)
    # ... run agent ...
    bridge.agent_completed(agent_name, result)

bridge.pipeline_completed(final_output)
```

**Full template details:** See [references/ralph-bridge-template.md](references/ralph-bridge-template.md)

---

## L — Full Agent: AgentDefinition + Skills + MCP + Conversational Loop

Complete example combining AgentDefinition, Skills, MCP output destination, and conversational loop — based on Claude Agent SDK course patterns.

```python
import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, AgentDefinition

load_dotenv()

# --- Prompts as Markdown Files ---
PROMPTS_DIR = Path(__file__).parent / "prompts"

def load_prompt(name: str) -> str:
    """Load agent prompt from markdown file."""
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")

async def main():
    # Load prompts from markdown files (not inline strings)
    main_prompt = load_prompt("main_agent")
    researcher_prompt = load_prompt("docs_researcher")
    analyzer_prompt = load_prompt("repo_analyzer")
    web_prompt = load_prompt("web_researcher")

    # --- Subagent Definitions using AgentDefinition ---
    agents = {
        "docs_researcher": AgentDefinition(
            description="Finds and analyzes official documentation for a given topic",
            prompt=researcher_prompt,
            tools=["WebSearch", "WebFetch"]
        ),
        "repo_analyzer": AgentDefinition(
            description="Clones and analyzes GitHub repositories, examining code structure",
            prompt=analyzer_prompt,
            tools=["WebSearch", "Bash", "Read", "Glob", "Grep"]
        ),
        "web_researcher": AgentDefinition(
            description="Searches for articles, tutorials, videos, and community content",
            prompt=web_prompt,
            tools=["WebSearch", "WebFetch"]
        ),
    }

    # --- MCP Server for Output Destination ---
    mcp_servers = {
        "notion": {
            "command": "npx",
            "args": ["-y", "@notionhq/notion-mcp-server"],
            "env": {"NOTION_TOKEN": os.getenv("NOTION_TOKEN")}
        }
    }

    # --- Main Agent Configuration ---
    options = ClaudeAgentOptions(
        system_prompt=main_prompt,
        allowed_tools=[
            # Direct tools for main agent
            "Bash", "Write", "WebSearch", "WebFetch",
            # Subagent dispatch (required for orchestrator pattern)
            "Task",
            # Skill loading (required if using guiding skills)
            "Skill",
            # MCP output destination (wildcard = all Notion tools)
            "mcp_notion_*",
        ],
        # Note: Read, Grep, Glob are allowed by default (read-only)
        agents=agents,
        mcp_servers=mcp_servers,
        # Skill discovery: user (~/.claude/skills/) + project (.claude/skills/)
        setting_sources=["user", "project"],
        max_turns=20
    )

    # --- Conversational Loop ---
    async with ClaudeSDKClient(options=options) as client:
        print("Agent ready. Type your request (or 'quit' to exit):\n")
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ("quit", "exit"):
                break
            response = await client.query(user_input)
            print(f"\nAgent: {response}\n")

asyncio.run(main())
```

**Key patterns in this template:**

| Pattern | Implementation |
|---------|---------------|
| AgentDefinition | `AgentDefinition(description, prompt, tools)` for each subagent |
| Prompts as files | Markdown files in `prompts/`, loaded at runtime |
| MCP output | `mcp_servers=` with Notion config, `mcp_notion_*` wildcard |
| Skill discovery | `setting_sources=["user", "project"]` |
| Task tool | Listed in `allowed_tools` for subagent dispatch |
| Skill tool | Listed in `allowed_tools` for skill invocation |
| Conversational | `while True` loop with `input()` + `query()` |
| Read-only default | Read, Grep, Glob not listed (allowed by default) |

**Prompt file example** (`prompts/docs_researcher.md`):

```markdown
You are a Documentation Research Specialist.

## Process
1. Search for official documentation using WebSearch
2. Fetch and analyze key pages using WebFetch
3. Extract structured information per the extraction instructions

## Input Format
Topic name + specific extraction focus areas from the orchestrator

## Guidelines
- Prioritize official docs over third-party
- Maximum 5 web fetches per research task
- Always note the documentation version/date
- If docs not found, report clearly — do not fabricate

## Output Format
Return findings as structured markdown:
- ## Overview (what the tool/library does)
- ## Key Features (bullet list)
- ## API Reference (main endpoints/functions)
- ## Getting Started (installation + hello world)
```
