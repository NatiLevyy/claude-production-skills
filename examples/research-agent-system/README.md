# Agent Architect Example: Research Agent System

This example demonstrates a complete multi-agent research system built using agent-architect.

## What This Example Shows

1. **Complete architecture** - Result of 5-phase interview
2. **Orchestrator pattern** - Main agent + specialized workers
3. **Production code** - Ready-to-run Python implementation
4. **MCP tools** - Custom tool definitions
5. **System prompts** - Professional agent definitions

## System Overview

```
┌─────────────────────────────────────────┐
│           Research Orchestrator          │
│         (Coordinates all agents)         │
└─────────────┬───────────────┬───────────┘
              │               │
    ┌─────────▼─────────┐ ┌───▼───────────┐
    │  Web Researcher   │ │ Content Writer │
    │  (Finds sources)  │ │ (Synthesizes)  │
    └───────────────────┘ └────────────────┘
```

## How This Was Built

```bash
# 1. Start architectural interview
/agent-architect "Build a research system that finds papers and writes summaries"

# 2. Phase 1: Strategy
# - Problem: Manual research is time-consuming
# - Pattern: Combined (ReAct for research + Planner for writing)

# 3. Phase 2: Team Definition
# - Orchestrator: Coordinates workflow
# - Researcher: Web search, paper finding
# - Writer: Summarization, synthesis

# 4. Phase 3: Orchestration
# - Pattern: Orchestrator + Subagents
# - Interaction: One-shot with progress updates

# 5. Phase 4: Production
# - Guardrails: Source verification, citation required
# - Monitoring: Research quality metrics

# 6. Phase 5: Code Generation
# - Generated: main.py, agents/, prompts/, tools/
```

## File Structure

```
research-agent-system/
├── README.md                 # This file
├── ARCHITECTURE.md           # Interview results
├── main.py                   # Orchestrator entry point
├── agents/
│   ├── __init__.py
│   ├── researcher.py         # Web research agent
│   └── writer.py             # Content synthesis agent
├── prompts/
│   ├── orchestrator_system.md
│   ├── researcher_system.md
│   └── writer_system.md
├── tools/
│   └── web_search.py         # Custom MCP tool
└── requirements.txt
```

## Running the Example

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment (if needed)
export ANTHROPIC_API_KEY=your_key

# Run a research task
python main.py "What are the latest advances in quantum computing?"
```

## Key Learnings

### Architecture Decisions
1. **Orchestrator pattern** chosen for flexibility
2. **Separate prompts** for maintainability
3. **Custom tools** for specialized searches

### Production Considerations
1. **Source verification** - All claims need citations
2. **Rate limiting** - Avoid API throttling
3. **Quality metrics** - Track research depth

## Integration with GSD

If this was part of a larger project:
```
.gsd/phases/phase-2/ARCHITECTURE.md → This ARCHITECTURE.md
```

The architecture feeds directly into GSD task planning.
