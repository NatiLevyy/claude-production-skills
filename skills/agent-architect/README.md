# Agent Architect

> Build autonomous AI agent systems using Claude Agent SDK

[![Version](https://img.shields.io/badge/version-1.0.0-blue)]()
[![Claude SDK](https://img.shields.io/badge/Claude%20SDK-compatible-green)]()

## Overview

Agent Architect conducts a professional 5-phase architectural interview before writing any code. It covers subagents, MCP tools, hooks, orchestration, and production deployment.

Works with Claude MAX subscription - no API keys required.

## Features

- **5-Phase Architectural Interview**: Comprehensive design before coding
- **Code Templates**: Ready-to-use patterns for all agent types
- **Production Guardrails**: Security, monitoring, rate limiting
- **Ralph Dashboard Integration**: Real-time agent monitoring
- **Skill Packaging**: Export agents as reusable skills

## Quick Start

```bash
# Start architectural interview
/agent-architect "Build a research assistant that finds and summarizes papers"

# Or just invoke without arguments
/agent-architect
```

## The 5 Phases

### Phase 1: Strategy
- Problem definition
- Pattern selection (ReAct vs Planner)
- Multimedia strategy (if applicable)

### Phase 2: Team Definition
- Agent types and roles
- Identity (system_prompt)
- Task dispatch templates
- Tools architecture (built-in, MCP, RAG)
- Memory strategy
- Output destination

### Phase 3: Orchestration
- Architecture (single/sequential/orchestrator/parallel/hybrid)
- Orchestration style (guide vs prompts)
- Interaction mode (one-shot/conversational/plan-first)

### Phase 4: Production Readiness
- Guardrails and safety
- Prompt engineering techniques
- Security & monitoring
- Dashboard integration
- Success metrics

### Phase 5: Code Generation
- Architecture approval
- Standards verification
- Code generation from templates

## Iron Rule

**Do not generate code until all 5 phases are completed and approved.**

The interview ensures the right architecture before writing a single line of code.

## Agent Patterns

| Pattern | Use Case | Example |
|---------|----------|---------|
| Single Agent | Simple query-response | FAQ bot |
| Sequential Pipeline | Fixed multi-step process | ETL pipeline |
| Orchestrator + Workers | Dynamic task dispatch | Research system |
| Parallel Subagents | Independent concurrent tasks | Multi-source search |
| Hybrid | Complex workflows | Full assistant |

## Tool Architecture

### Built-in Tools
Read, Write, Edit, Bash, WebSearch, Task, Skill

### Custom MCP Tools
```python
@tool
def search_database(query: str) -> str:
    """Search the internal database."""
    # Implementation
```

### External MCP Servers
- Postgres, GitHub, Slack, Google Sheets
- See [knowledge-base.md](references/knowledge-base.md) for setup

## Integration

### With gsd-orchestration
- Invoked automatically during `gsd discuss` for AI phases
- Output saved to `.gsd/phases/phase-N/ARCHITECTURE.md`

### With ml-dl-skills
- Load for ML/DL domain patterns
- Model inference tools, evaluation metrics

## Documentation

- [SKILL.md](SKILL.md) - Complete interview process
- [references/code-templates.md](references/code-templates.md) - All code patterns
- [references/knowledge-base.md](references/knowledge-base.md) - Pitfalls & use cases
- [references/glossary.md](references/glossary.md) - Terminology
- [references/ralph-bridge-template.md](references/ralph-bridge-template.md) - Dashboard
- [references/skill-packaging-template.md](references/skill-packaging-template.md) - Export

## Requirements

- Claude Code CLI
- Claude MAX subscription (recommended)

## License

MIT
