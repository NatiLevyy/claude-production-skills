# Agent Architect - Mastery Guide

> How to get maximum value from agent-architect

## When to Use Agent-Architect

**Perfect for:**
- Multi-agent systems (orchestrator + workers)
- AI assistants with tools
- Automated pipelines
- Research/analysis systems
- Any project needing AI architecture design

**Skip for:**
- Simple single-prompt tasks
- Non-AI projects
- Quick prototypes

## The Iron Rule

**Never skip phases. Never generate code early.**

The 5-phase interview exists because:
1. Architecture decisions are hard to change later
2. Prompts and tools need careful design
3. Production concerns (security, monitoring) matter

## The 5 Phases Explained

### Phase 1: Strategy
**Goal**: Understand the problem before designing solution

Questions:
- What problem are we solving?
- What pattern fits? (ReAct vs Planner vs Combined)
- Any multimedia needs?

**Pro tip**: Be specific about current pain points:
- ❌ "I want to automate research"
- ✅ "Currently spend 4 hours manually searching papers, need 3+ sources per topic, results should be synthesized into report"

### Phase 2: Team Definition
**Goal**: Define each agent's identity and tools

For each agent:
1. **Identity** (system_prompt):
   - Role
   - Goal
   - Backstory
   - Guidelines

2. **Task dispatch template**:
   - Process steps
   - Input format
   - Guidelines
   - Output format

**Pro tip**: The identity shapes behavior. A "research librarian" behaves differently than a "search engine".

### Phase 3: Orchestration
**Goal**: Design how agents work together

Patterns:
| Pattern | Use When |
|---------|----------|
| Single | Simple query-response |
| Sequential | Fixed pipeline |
| Orchestrator + Workers | Dynamic task dispatch |
| Parallel | Independent concurrent tasks |
| Hybrid | Complex workflows |

**Pro tip**: Start with the simplest pattern that works. You can always add complexity.

### Phase 4: Production Readiness
**Goal**: Make it safe and observable

Checklist:
- [ ] Guardrails (scope limits, anti-loop, hallucination prevention)
- [ ] Input validation
- [ ] Error handling
- [ ] Logging
- [ ] Rate limiting
- [ ] Success metrics

**Pro tip**: Define what "success" looks like before building. How will you know it's working?

### Phase 5: Code Generation
**Goal**: Generate from approved architecture

Only now do we write code, using:
- Approved templates
- Build standards
- Tested patterns

## Pro Tips

### 1. Two-Part Agent Definition

Always define both parts:

**Part A: Identity (WHO)**
```
You are a Research Librarian...
Role: Find credible sources
Goal: Locate authoritative papers
Backstory: Expert in academic databases
```

**Part B: Task Dispatch (HOW)**
```xml
<task>
  <process>1. Search databases 2. Extract key findings</process>
  <input>{{topic}}</input>
  <guidelines>Minimum 3 sources, recent publications</guidelines>
  <output>Structured findings with citations</output>
</task>
```

### 2. Tool Architecture Clarity

Three types of tools:
1. **Built-in**: Read, Write, WebSearch (already available)
2. **Custom MCP**: Your own `@tool` decorated functions
3. **External MCP**: Third-party servers (GitHub, Slack, etc.)

Be explicit about which you need.

### 3. Memory Matters

Choose wisely:
| Type | Use When |
|------|----------|
| None | Stateless queries |
| Short-term | Single conversation |
| Long-term | User preferences, history |
| Hybrid | Complex systems |

### 4. Ralph Dashboard

For production visibility, integrate Ralph:
- Real-time task tracking
- Agent activity logs
- Error monitoring

See `references/ralph-bridge-template.md`

## Common Mistakes

### Mistake 1: Skipping to Code
```
User: "Build me a research agent"
Claude: *starts writing main.py*  # ❌
```

Fix: Always complete 5-phase interview first.

### Mistake 2: Vague Agent Identities
```
"You are a helpful assistant."  # ❌ Too generic
```

Fix: Specific role, goal, backstory, guidelines.

### Mistake 3: No Guardrails
```
# Production agent with no limits  # ❌
```

Fix: Always define scope limits, anti-loop measures.

### Mistake 4: Monolithic Design
```
One agent that does everything  # ❌
```

Fix: Separate concerns into focused agents.

## Integration with GSD

When invoked from GSD:

1. GSD detects AI/agent in project
2. Offers agent-architect during `gsd discuss`
3. Complete 5-phase interview
4. Architecture saved to `.gsd/phases/phase-N/ARCHITECTURE.md`
5. GSD uses architecture for task planning

## Output Checklist

A complete agent-architect session produces:

- [ ] Problem statement
- [ ] Pattern selection with rationale
- [ ] Agent definitions (identity + task dispatch for each)
- [ ] Tool architecture (built-in + custom + external)
- [ ] Memory strategy
- [ ] Orchestration pattern
- [ ] Guardrails specification
- [ ] Success metrics
- [ ] Code templates

## Quick Reference

| Phase | Key Question | Output |
|-------|--------------|--------|
| 1. Strategy | What problem? What pattern? | Problem + Pattern |
| 2. Team | Who are the agents? | Agent definitions |
| 3. Orchestration | How do they work together? | Architecture diagram |
| 4. Production | Is it safe? Observable? | Guardrails + Metrics |
| 5. Build | Ready to code? | Working system |
