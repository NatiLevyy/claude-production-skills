# Knowledge Base Reference

Architectural knowledge for building AI agent systems with Claude Agent SDK. Consult this file when making design decisions during or after the architectural interview.

## Table of Contents

- [Claude Agent SDK vs CrewAI](#claude-agent-sdk-vs-crewai)
- [Cost Strategy](#cost-strategy)
- [Context Sharing](#context-sharing)
- [Common Pitfalls & Solutions](#common-pitfalls--solutions)
- [Real-World Use Cases](#real-world-use-cases)
- [Project Structure](#project-structure)
- [Guardrails Implementation Details](#guardrails-implementation-details)
- [Ralph Command Center Integration](#ralph-command-center-integration)
- [Skill as Orchestrator Guide](#skill-as-orchestrator-guide)
- [Tool Permission Architecture](#tool-permission-architecture)
- [Output Destination MCP](#output-destination-mcp)
- [Progressive Disclosure in Skills](#progressive-disclosure-in-skills)
- [Package Management: uv vs pip](#package-management-uv-vs-pip)

---

## Claude Agent SDK vs CrewAI

### Cost Comparison

| Approach | Monthly Cost | Setup |
|----------|-------------|-------|
| CrewAI + API keys | Variable ($10-500+) | API keys required per provider |
| Claude Agent SDK + MAX | Fixed $100-200 | MAX subscription, no API keys |

### Feature Comparison

| Feature | CrewAI | Claude Agent SDK |
|---------|--------|------------------|
| Multi-agent | Native Crew | Orchestrator + subagents |
| Sequential | Process.sequential | Chained query() calls |
| Hierarchical | manager_agent | Orchestrator pattern |
| Custom tools | BaseTool | @tool decorator + MCP |
| External tools | crewai_tools | MCP servers |
| Context management | Automatic via context= | Manual prompt chaining |
| Prompt caching | No | Yes, built-in |
| File operations | Via tools | Native (Read/Edit/Write) |
| Web access | Via SerperDev | Native (WebSearch/WebFetch) |
| YAML config | agents.yaml/tasks.yaml | Optional (Python dicts or YAML) |
| Hooks/Safety | Limited | Full hook system (pre/post) |
| Subscription model | Pay-per-token API | Fixed monthly (MAX) |

### Key Mapping: CrewAI -> Agent SDK

| CrewAI Concept | Claude Agent SDK Equivalent |
|----------------|----------------------------|
| `Agent(role, goal, backstory)` | System prompt in `ClaudeAgentOptions` |
| `Task(description, expected_output)` | Prompt string with clear instructions |
| `Crew(agents, tasks, process)` | `query()` or `ClaudeSDKClient` |
| `Process.sequential` | Sequential `query()` calls or single agent |
| `Process.hierarchical` | Orchestrator agent that spawns subagents |
| `BaseTool` with `_run()` | `@tool` decorator + `create_sdk_mcp_server()` |
| `crewai_tools` | Built-in tools: `Bash`, `Read`, `Edit`, `Glob`, `WebSearch`, `WebFetch` |
| `context=[task1]` | Include previous output in next prompt |
| `kickoff()` | `async for msg in query(...)` |
| `Flow` with `@start`, `@listen` | Python async orchestration with multiple `query()` |
| `manager_agent` with `allow_delegation` | Main agent that can spawn subagents |
| `max_iterations` | `max_turns` in options |
| `verbose=True` | Print messages in the async loop |

### When to Use Claude Agent SDK

Use Agent SDK when:
- You have Claude MAX subscription
- You want predictable monthly costs
- You need file/code operations (native tools)
- You want built-in prompt caching
- Single developer / small team
- You prefer Python-native over YAML config

Consider CrewAI when:
- You need complex multi-agent orchestration with YAML configs
- You want the CrewAI Enterprise platform
- You're building for a team with API budget
- You need LiteLLM multi-provider support

---

## Cost Strategy

### Claude MAX Subscription

With Claude MAX ($100-200/mo), all agents use Claude — no per-token costs:

| Aspect | Details |
|--------|---------|
| **Cost** | Fixed monthly ($100-200) |
| **API Keys** | Not needed for Claude |
| **Model** | Claude (latest, via SDK) |
| **Prompt Caching** | Built-in, automatic |
| **Token Limits** | Based on subscription tier |

### For External Services

If your agents need external APIs beyond Claude:

```bash
# .env (only for external services)
SERPER_API_KEY=...       # If using web search API
RALPH_API_KEY=...        # If using Ralph Command Center
DATABASE_URL=...         # If using custom database
```

### LLM Pricing (API users only)

> **Note:** This section is for users who choose API-based approach instead of MAX.

| Model | Provider String | Input | Output | Total (1M+1M) |
|-------|----------------|-------|--------|---------------|
| Gemini 2.0 Flash | `gemini/gemini-2.0-flash` | $0.10 | $0.40 | $0.50 |
| GPT-4o Mini | `openai/gpt-4o-mini` | $0.15 | $0.60 | $0.75 |
| Claude Haiku 3.5 | `anthropic/claude-3-5-haiku` | $0.80 | $4.00 | $4.80 |
| Claude Sonnet 4 | `anthropic/claude-sonnet-4` | $3.00 | $15.00 | $18.00 |

---

## Context Sharing

### Sequential Pipeline Context

In a sequential pipeline, each agent's output is manually passed to the next agent's prompt:

```python
# Stage 1 output becomes Stage 2 input
research_output = await run_agent("researcher", topic)

# Explicitly include in next prompt
strategy_output = await run_agent(
    "strategist",
    f"Based on this research:\n\n{research_output}\n\nCreate a strategy."
)
```

### Shared State Pattern

For complex pipelines, use a shared state dictionary:

```python
state = {"topic": "AI in Healthcare"}

for agent_name in pipeline_order:
    prompt = AGENTS[agent_name]["task_template"].format(**state)
    result = await run_agent(agent_name, prompt)
    state[f"{agent_name}_output"] = result
```

### Context Best Practices

| Practice | Details |
|----------|---------|
| Trim outputs | Only pass relevant parts to next agent (not everything) |
| Use summaries | For long outputs, have a summarizer agent first |
| Structured output | Ask agents to output JSON for easier parsing |
| State dictionary | Use a shared dict to track all intermediate results |

---

## Common Pitfalls & Solutions

| Pitfall | Description | Solution |
|---------|-------------|----------|
| **Prompt Injection** | User injects instructions that alter agent behavior | Input sanitization + hooks |
| **Infinite Loops** | Agent stuck in reasoning loop | `max_turns` limit + early exit |
| **Tool Misuse** | Wrong tool selected or invalid input format | Better tool descriptions, hooks for validation |
| **Missing Memory** | Stateless agent forgets previous steps | Pass context explicitly between agents |
| **Stale Context** | Reusing old context | Refresh context per session |
| **Latency Bottlenecks** | Especially in multi-agent pipelines | Parallel agents with `asyncio.gather()` |
| **Hallucinations** | LLM fabricates facts | RAG + guardrails + verified data sources |
| **Token Waste** | Verbose agents on simple tasks | Trim prompts, use max_turns wisely |
| **Subagent Tool Denied** | Subagent can't use a tool you defined | Add ALL subagent tools to main agent's `allowed_tools` |
| **Skills Not Found** | Agent can't discover skills | Add `setting_sources=["user", "project"]` to options |
| **Task Tool Missing** | Orchestrator can't spawn subagents | Add `"Task"` to `allowed_tools` |
| **Skill Tool Missing** | Agent can't invoke skills | Add `"Skill"` to `allowed_tools` |

---

## Real-World Use Cases

| Domain | Use Case | Recommended Architecture |
|--------|----------|-------------------------|
| **Healthcare** | Summarize medical records, suggest treatment plans | Sequential pipeline: Research -> Analysis -> Report |
| **DevOps** | Read logs, identify failures, trigger alerts | Single agent with Bash + Read tools |
| **Finance** | Analyze anomalies, summarize financial reports | Parallel research + synthesis agent |
| **Education** | Private tutor + automated examiner | Orchestrator + specialized subagents |
| **Content** | Blog writing based on research | Sequential: Research -> Strategy -> Write -> Edit |
| **Travel** | Full trip planning with hotels, flights, budget | Parallel research + orchestrator synthesis |
| **Startup** | Market research + strategy + pitch | Sequential pipeline with quality loop |

---

## Project Structure

### Standard Claude Agent SDK Project

```
my_agent/
├── main.py              # Entry point with query()
├── agents/
│   ├── __init__.py
│   └── definitions.py   # System prompts per "agent"
├── tools/
│   ├── __init__.py
│   └── custom_tools.py  # @tool decorated functions
├── hooks/
│   └── safety_hooks.py  # Pre/post execution hooks
├── config/
│   └── prompts.yaml     # Agent prompts (optional YAML config)
├── knowledge/           # RAG knowledge base files
├── .env                 # External API keys only (not Claude)
└── requirements.txt     # pip dependencies
```

### File Purposes

| File | Purpose |
|------|---------|
| main.py | Entry point — runs the agent pipeline |
| agents/definitions.py | System prompts and agent configurations |
| tools/custom_tools.py | Custom MCP tools with @tool decorator |
| hooks/safety_hooks.py | Pre/post execution hooks for safety |
| config/prompts.yaml | Optional YAML-driven agent configuration |
| knowledge/ | RAG knowledge base files (PDFs, markdown) |
| .env | External service API keys (not needed for Claude) |

### Setup Commands

```bash
# Install Claude Agent SDK
pip install claude-agent-sdk

# Ensure Claude Code CLI is authenticated
claude --version

# Run the agent system
python main.py
```

---

## Guardrails Implementation Details

### Hook-Based Guardrails

The primary guardrail mechanism in Claude Agent SDK is hooks:

```python
from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk.hooks import Hook

def block_dangerous_commands(tool_name: str, tool_input: dict) -> dict:
    if tool_name == "Bash":
        command = tool_input.get("command", "")
        dangerous = ["rm -rf", "sudo", "chmod 777"]
        if any(d in command for d in dangerous):
            return {"decision": "block", "reason": f"Blocked: {command}"}
    return {"continue_": True}

options = ClaudeAgentOptions(
    hooks=[Hook(type="pre_tool", handler=block_dangerous_commands)]
)
```

### Topic Guardrails

```python
def topic_guardrail(prompt: str) -> dict:
    banned = ["politics", "religion", "personal_data"]
    if any(b in prompt.lower() for b in banned):
        return {"decision": "block", "reason": "Topic not allowed."}
    return {"continue_": True}
```

### Three Guardrail Scenarios

1. **Toxicity Control** — User says offensive things -> agent de-escalates instead of amplifying
2. **Domain Relevance** — Banking agent asked about cats -> agent redirects to finance topics
3. **Hallucination Prevention** — User asks account balance -> agent calls verified API instead of fabricating

---

## Ralph Command Center Integration

### Overview

Ralph Command Center is a real-time observability dashboard for monitoring agent systems. It provides a visual "captain's bridge" — a single place to see all agents, tasks, and events as they happen.

**Stack:** React + Express.js + SQLite + WebSocket
**URLs:** Dashboard `http://localhost:5174` | API `http://localhost:3001` | WebSocket `ws://localhost:8766`

### Architecture

```
Agent Pipeline (Python)
    |
    +-- ralph_bridge.py --> POST /agents/register   (register agents)
    +-- agent callbacks --> POST /events            (stream events)
    +-- pipeline lifecycle -> POST /agents/status   (agent status)
                                    |
                              Ralph Backend (Express.js)
                                    |
                              WebSocket broadcast
                                    |
                              React Dashboard (Vite)
                              +-- Dashboard: live event stream
                              +-- Tasks: kanban board
                              +-- Agents: registered agents
                              +-- Analytics: charts & trends
```

### API Endpoints Used by the Bridge

| Endpoint | Method | Purpose | Auth |
|----------|--------|---------|------|
| `/agents/register` | POST | Register an agent | API Key |
| `/agents/status` | POST | Update agent status (active/idle) | API Key |
| `/events` | POST | Send events (tool use, completion, etc.) | API Key |
| `/tasks` | POST | Create a task | Validation |
| `/tasks/:id/start` | POST | Mark task as in_progress | None |
| `/tasks/:id/complete` | POST | Mark task as completed | None |

### Setup Requirements

1. **Ralph Command Center running** — `npm start` in `dashboard/apps/server`
2. **API Key** — generated from the dashboard Setup tab
3. **`RALPH_API_KEY`** in `.env`
4. **`requests`** Python package — `pip install requests`

### Bridge Behavior

- **Non-blocking**: All HTTP calls run in daemon threads
- **Fail-silent**: If dashboard is not running, bridge silently ignores errors
- **Auto-disable**: If `RALPH_API_KEY` is not set, bridge disables itself
- **Session tracking**: Each pipeline run gets a unique session ID

For implementation details and code templates, see [references/ralph-bridge-template.md](references/ralph-bridge-template.md) and Template K in [references/code-templates.md](references/code-templates.md).

---

## Skill as Orchestrator Guide

A Skill can serve as a runtime workflow guide for the orchestrator agent — not just build-time instructions for humans.

### Pattern

The orchestrator skill defines:
1. **Research Phase**: What each subagent should investigate (extraction instructions)
2. **Structure Phase**: How to organize results (progressive levels)
3. **Output Phase**: Exact format for final deliverable

### Key Principles

- The skill guides the **ORCHESTRATOR only**, not individual subagents
- Subagents have their own prompts with Process + Input + Guidelines + Output
- The skill creates **predictable, repeatable** behavior across runs
- Use **progressive disclosure**: reference additional .md files for detailed specs

### When to Use

- Repeatable workflows (research → synthesize → output)
- Need consistent output format across different topics
- Multiple subagents that need coordinated dispatch
- Want to package the workflow as a reusable pattern

### Example

```
skill/
├── SKILL.md              # Main workflow: phases, dispatch rules, output format
├── output-format.md       # Detailed output structure specification
└── progressive-levels.md  # Content organization levels (beginner → advanced)
```

The orchestrator loads the skill, follows the workflow phases, dispatches subagents with specific extraction instructions per phase, and synthesizes results into the exact output format.

---

## Tool Permission Architecture

### Critical Rule

ALL tools used by ANY subagent MUST appear in the main agent's `allowed_tools`. If missing, the subagent CANNOT use the tool — even if defined in its AgentDefinition.

### Default-Allowed Tools (read-only, no listing needed)

- `Read`, `Grep`, `Glob`

### Must Be Explicitly Listed in allowed_tools

- `Bash`, `Write`, `Edit` — file/command operations
- `WebSearch`, `WebFetch` — web access
- `Task` — subagent dispatch (required for orchestrator pattern)
- `Skill` — skill loading (required if agent uses skills)
- `mcp_<server>_*` — MCP server tools (wildcard or specific)

### MCP Wildcard Pattern

```python
# Allow ALL tools from an MCP server:
allowed_tools=["mcp_notion_*"]

# Or list specific tools:
allowed_tools=["mcp_notion_create_page", "mcp_notion_search"]
```

### Common Mistake

```python
# WRONG: tools defined in AgentDefinition but missing from allowed_tools
agents = {
    "researcher": AgentDefinition(
        prompt="...",
        tools=["WebSearch", "WebFetch"]  # These ALSO need to be in allowed_tools!
    )
}
options = ClaudeAgentOptions(
    allowed_tools=["Task"],  # Missing WebSearch, WebFetch — subagent will fail!
    agents=agents
)
```

---

## Output Destination MCP

MCP servers can be used not just as data sources, but as **output destinations**.

### Pattern

1. Agent produces results (markdown, data, reports)
2. MCP server writes results to external platform
3. Examples: Notion pages, Slack messages, Google Sheets rows, GitHub issues

### Configuration

```python
mcp_servers = {
    "notion": {
        "command": "npx",
        "args": ["-y", "@notionhq/notion-mcp-server"],
        "env": {"NOTION_TOKEN": os.getenv("NOTION_TOKEN")}
    }
}

options = ClaudeAgentOptions(
    mcp_servers=mcp_servers,
    allowed_tools=["mcp_notion_*"]  # Wildcard for all Notion tools
)
```

### Format Conversion

When writing to external platforms, the agent may need to convert formats:
- Markdown → Notion blocks (rich text, headings, lists)
- Markdown → Slack mrkdwn format
- Data → Google Sheets rows

Include conversion instructions in the orchestrator's system prompt or guiding skill.

---

## Progressive Disclosure in Skills

Break complex skill specifications into multiple markdown files.

### Pattern

```
skill-name/
├── SKILL.md              # Main instructions (lean, high-level)
├── references/
│   ├── workflow.md        # Detailed step-by-step process
│   ├── output-format.md   # Exact output structure
│   └── examples.md        # Example inputs and outputs
```

### Benefits

- Main skill stays lean and focused (under 200 lines)
- Detailed specs loaded only when needed
- Easier to maintain and update independently
- Matches GSD's context engineering principle: load only what's needed

---

## Package Management: uv vs pip

| Feature | pip | uv |
|---------|-----|-----|
| Speed | Standard | 10-100x faster |
| Project init | manual setup | `uv init` |
| Install | `pip install X` | `uv add X` |
| Run | `python main.py` | `uv run main.py` |
| Lock file | requirements.txt (manual) | uv.lock (automatic) |
| Virtual env | manual venv creation | automatic |

**Recommendation**: Use `uv` for new projects. Use `pip` if team already uses it.
