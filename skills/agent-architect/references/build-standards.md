# Build Standards Reference

Standards for generating code after the architectural interview is complete (Phase 5).

---

## 1. Prerequisites

- Claude Code CLI installed and authenticated with MAX subscription
- Python 3.10+

## 2. Installation

```bash
# Option A: pip
pip install claude-agent-sdk

# Option B: uv (modern, faster)
uv init && uv add claude-agent-sdk
```

## 3. Project Structure

```
my_agent/
├── main.py              # Entry point with query() or ClaudeSDKClient
├── prompts/             # Agent prompts as markdown files
│   ├── main_agent.md    # Orchestrator prompt
│   ├── researcher.md    # Subagent prompt
│   └── analyzer.md      # Subagent prompt
├── agents/
│   ├── __init__.py
│   └── definitions.py   # AgentDefinition instances
├── tools/
│   ├── __init__.py
│   └── custom_tools.py  # @tool decorated functions
├── hooks/
│   └── safety_hooks.py  # Pre/post execution hooks
├── config/
│   └── prompts.yaml     # Optional YAML config
└── .claude/skills/      # Orchestration skill (if created)
    └── <skill-name>/
        └── SKILL.md
```

## 4. SDK Configuration (Critical)

**Tool Permissions:**
- ALL tools used by ANY subagent MUST be in the main agent's `allowed_tools`
- If a tool is missing, the subagent CANNOT use it — even if defined in AgentDefinition
- Read-only tools (Read, Grep, Glob) are allowed by default — no need to list them
- Add `Task` to allowed_tools for subagent dispatch
- Add `Skill` to allowed_tools for skill loading

**MCP Server Tools:**
- Wildcard: `"mcp_<server>_*"` allows all tools from an MCP server
- Specific: `"mcp_notion_create_page"` allows one tool

**Skills Discovery:**
- Set `setting_sources=["user", "project"]` in ClaudeAgentOptions
- "user" = `~/.claude/skills/` | "project" = `.claude/skills/`

**Prompts as Markdown Files:**
- Store agent prompts in `prompts/*.md`, loaded at runtime
- Pattern: `Path("prompts/agent.md").read_text()`
- Enables editing without code changes, progressive disclosure, version control

## 5. Implementation

- Entry point: `main.py` with `query()` or `ClaudeSDKClient`
- Agent definitions: `AgentDefinition(description, prompt, tools)` in `agents/definitions.py`
- Agents dict passed via `agents=` keyword argument to `ClaudeAgentOptions`
- Custom tools: `@tool` decorator in `tools/custom_tools.py`
- **If Custom MCP chosen:** generate `@tool` functions + `create_sdk_mcp_server()`
- **If RAG chosen:** generate RAG tool with ChromaDB + Embeddings
- **If Orchestrator:** Main agent with subagent spawning via Task tool
- **If Parallel:** `asyncio.gather()` with multiple `query()` calls
- **If Orchestration Skill chosen:** generate `.claude/skills/<name>/SKILL.md`
- **If Output Destination MCP chosen:** configure `mcp_servers=` with output server
- **If Conversational mode:** implement `while` loop with `input()` + `query()`
- **If Ralph Dashboard chosen:** generate `ralph_bridge.py`, wire event sending.
  See [ralph-bridge-template.md](ralph-bridge-template.md)

## 6. LLM Config

Claude Agent SDK uses your Claude MAX subscription — no API keys needed for Claude.
- **All agents:** Claude (via MAX subscription) — fixed monthly cost
- `max_turns` for iteration limits
- Built-in prompt caching for efficiency
- No LLM tiering needed — single provider, predictable cost

## 7. Production

- No `.env` needed for Claude (MAX subscription handles auth)
- For external MCP servers or services, add their keys to `.env`
- `max_turns` per agent
- Hooks for guardrails
- "Think step by step" in system prompts

## 8. GSD Integration

- If project uses GSD orchestration, architecture is saved to `.gsd/phases/phase-N/ARCHITECTURE.md`
- Keep ARCHITECTURE.md under 300 lines (GSD file size constraint)
- Structure sections for per-task context loading (agents, tools, orchestration as separate sections)
- Each section should be independently readable

## 9. Execution

```bash
# pip
python main.py

# uv
uv run main.py
```

---

Use the code templates in [code-templates.md](code-templates.md) when generating code.
Consult [knowledge-base.md](knowledge-base.md) for pitfalls and architectural decisions.
