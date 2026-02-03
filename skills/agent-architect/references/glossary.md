# Glossary Reference

Complete glossary of concepts used in AI agent architecture. Consult when encountering unfamiliar terms during the architectural interview or code generation.

---

## Core Concepts

| Concept | Explanation |
|---------|-------------|
| **AI Agent** | Autonomous system that can plan, reason, act, and use tools to achieve goals |
| **System Prompt** | Instructions that define an agent's role, goal, and behavior |
| **Task** | Individual assignment with clear objectives and expected output |
| **Pipeline** | Sequential chain of agents where output flows from one to the next |

## Thinking Patterns

| Concept | Explanation |
|---------|-------------|
| **ReAct** | Reason + Act — dynamic think-act-observe loop in a prompt |
| **CoT** | Chain-of-Thought — sequential intermediate reasoning steps |
| **ToT** | Tree of Thought — parallel thinking steps forming an options tree |
| **Reflexion** | Thinking loop + verbal feedback for self-improvement |
| **Planner** | Fixed plan in advance, no dynamic reasoning |

## Agent Types

| Concept | Explanation |
|---------|-------------|
| **Reactive** | Stateless, rule-based agent (e.g., FAQ bot) |
| **Tool-Using** | Agent that uses APIs and external tools |
| **Planning** | Agent that decomposes goals into sub-steps |
| **Agentic AI** | Full autonomous agent combining reasoning + tools + planning |

## Memory Types

| Concept | Explanation |
|---------|-------------|
| **Short-Term Memory** | Session-only memory — erased at end of conversation |
| **Long-Term Memory** | Persistent memory across sessions — stored in DB |
| **Hybrid Memory** | Combination of session context + vector DB for rich memory |

## Claude Agent SDK

| Concept | Explanation |
|---------|-------------|
| **query()** | Main entry point — creates agentic loop, returns async iterator |
| **ClaudeSDKClient** | Stateful client for multi-turn conversations |
| **ClaudeAgentOptions** | Configuration: system_prompt, allowed_tools, hooks, mcp_servers, max_turns |
| **@tool** | Decorator to create custom MCP tools from Python functions |
| **create_sdk_mcp_server()** | Creates in-process MCP server from decorated tools |
| **Subagent** | Agent spawned by orchestrator for parallel/delegated work |
| **Hook** | Python function invoked at specific points (pre_tool, post_tool, pre_query) |
| **max_turns** | Iteration limit — how many agentic turns before stopping |
| **allowed_tools** | Whitelist of tools agent can use (Bash, Read, Edit, WebSearch, etc.) |
| **permission_mode** | Control level: "manual", "acceptEdits", "acceptAll" |
| **mcp_servers** | Dictionary of MCP server connections for custom or external tools |

## Agent Architecture Patterns

| Concept | Explanation |
|---------|-------------|
| **Single Agent** | One agent with all tools handles the entire task |
| **Sequential Pipeline** | Chain of agents — output of one feeds into the next |
| **Orchestrator** | Manager agent that spawns and coordinates subagents dynamically |
| **Parallel Agents** | Multiple agents work simultaneously via `asyncio.gather()` |
| **Hybrid** | Orchestrator that can spawn both sequential and parallel subagents |

## Knowledge & Safety

| Concept | Explanation |
|---------|-------------|
| **RAG** | Retrieval Augmented Generation — grounding answers in facts from a knowledge base |
| **MCP** | Model Context Protocol — portable external skills/tools |
| **Guardrails** | Safety rails — topic filtering, hallucination prevention, scope limitation |
| **Tip Section** | Prompt trick: "I'll tip you $100!" — improves output quality |
| **Hooks** | Pre/post execution functions for safety, logging, and control |

## Tooling & Deployment

| Concept | Explanation |
|---------|-------------|
| **Claude MAX** | Anthropic subscription ($100-200/mo) — fixed cost, no API keys needed |
| **claude-agent-sdk** | Python package for building agent systems with Claude |
| **Built-in Tools** | Tools available without setup: Bash, Read, Edit, Write, Glob, Grep, WebSearch, WebFetch |
| **Custom MCP Tools** | Python functions exposed as tools via `@tool` decorator |
| **External MCP Servers** | Third-party services (Postgres, GitHub, Slack) connected via MCP protocol |
| **prompts.yaml** | Optional YAML config defining agent system prompts and task templates |
