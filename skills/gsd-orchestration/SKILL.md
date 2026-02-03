---
name: gsd-orchestration
description: |
  Spec-driven development orchestration with context engineering for solo developers.
  Prevents context rot through fresh subagent contexts and atomic task execution.
  Use when: starting projects, planning features, executing development phases,
  or when user says "gsd", "plan", "new project", "execute phase".
  Triggers: /gsd init, /gsd plan, /gsd execute, /gsd status, /gsd verify
allowed-tools: Read Write Edit Task Skill Bash(git *)
---

# GSD Orchestration

> "The complexity is in the system, not in your workflow." — TÂCHES

## Philosophy

GSD solves **context rot** — the quality degradation as Claude fills its context window.
Each task runs in fresh context. Plans are atomic. Verification is built-in.

## Quick Reference

| Command | Purpose |
|---------|---------|
| `gsd init` | New project: questions → research → requirements → roadmap |
| `gsd discuss [N]` | Capture decisions for phase N (NO CODE) |
| `gsd plan [N]` | Create atomic task plans for phase N |
| `gsd execute [N]` | Run tasks with fresh context per task |
| `gsd verify [N]` | Verify deliverables work as expected |
| `gsd status` | Current position and next action |
| `gsd complete [N]` | Archive phase, update state |

## Core Workflow
```
gsd init → gsd discuss 1 → gsd plan 1 → gsd execute 1 → gsd verify 1 → gsd complete 1
                ↓
         gsd discuss 2 → gsd plan 2 → ...
```

For detailed workflow instructions, see [references/WORKFLOW.md](references/WORKFLOW.md).

## Project Structure
```
.gsd/
├── PROJECT.md         # Vision, goals, tech stack (always loaded)
├── REQUIREMENTS.md    # Scoped v1/v2 requirements
├── ROADMAP.md         # All phases with status
├── STATE.md           # Current position, blockers, decisions
└── phases/
    └── phase-N/
        ├── CONTEXT.md       # Decisions from discuss
        ├── ARCHITECTURE.md  # AI agent architecture (if AI phase)
        ├── RESEARCH.md      # Domain research (optional)
        ├── PLAN-1.md        # Atomic task plan
        ├── PLAN-2.md        # Atomic task plan
        └── SUMMARY.md       # What was built
```

## Context Engineering Rules

**Critical**: These rules prevent context rot.

1. **Fresh context per task** - Clear mental state between tasks
2. **Load only relevant files** - Never load all .gsd/ files at once
3. **Maximum 3 tasks per plan** - Keeps execution focused
4. **Size limits**:
   - PROJECT.md: ~500 lines max
   - Each PLAN.md: ~200 lines max
   - RESEARCH.md: ~1000 lines max

For context engineering principles, see [references/CONTEXT-ENGINEERING.md](references/CONTEXT-ENGINEERING.md).

## Configuration

This skill is configured for:
- **Project types**: Mixed (all types - adaptive based on project)
- **Verification**: Automated tests + manual checks
- **Planning depth**: Adaptive (adjust based on complexity)
- **Git workflow**: Atomic commits per task with conventional format

---

## Command Implementations

### `gsd init`

**Context to load**: Nothing - fresh start

**Process**:
1. Ask 5 focused questions: project description, core problem, target user, tech stack, success criteria
2. Optional: Spawn research subagent for complex domains
3. Generate: PROJECT.md, REQUIREMENTS.md, ROADMAP.md, STATE.md

**Output**: "Project initialized. Run `gsd discuss 1` to begin."

---

### `gsd discuss [N]`

**Context to load**:
- PROJECT.md (full)
- ROADMAP.md (phase N section only)
- STATE.md (decisions only)

**CRITICAL RULE**: NO CODE. NO FILE CREATION. Only conversation.

**Process**:
1. Summarize phase goal

2. **Architectural Interview Offer** (for every phase):
   - Offer professional architectural interview using agent-architect:
     ```
     Use AskUserQuestion:

     "For this phase, I can run a professional architectural interview
     using agent-architect. This covers:

     - Strategy & pattern selection (ReAct / Planner / Combined)
     - Agent/component definition with dual templates (Identity + Task Dispatch)
     - Tool architecture (built-in, custom MCP, external MCP, RAG)
     - Output destination (local files, Notion, Slack, API endpoints)
     - Orchestration pattern with optional guiding Skill
     - Interaction mode (one-shot / conversational / plan-first)
     - Production readiness (guardrails, security, tool confirmation UI)

     Works for ANY complex phase — not just AI agents.

     What would you like to do?"

     Options:
     [1] Run agent-architect interview (Recommended — ensures thorough planning)
     [2] Continue with standard GSD discuss
     ```
   - If user chooses [1]:
     - Invoke `/agent-architect` skill
     - Save architecture → `.gsd/phases/phase-N/ARCHITECTURE.md`
     - Reference in CONTEXT.md: "See ARCHITECTURE.md for architectural design"
   - Continue with step 3

3. Identify gray areas based on phase type:
   - **Visual features** → Layout, density, interactions
   - **APIs** → Response format, error handling
   - **Data** → Schema, validation, edge cases
   - **CLI** → Arguments, output format, error messages
   - **AI Agents** → Already handled by agent-architect (if invoked)

4. Ask clarifying questions until clear

5. Generate `.gsd/phases/phase-N/CONTEXT.md`

**Output format**:
```
## Phase [N] Discussion Complete

### Decisions Made:
- [Decision 1 with reasoning]
- [Decision 2 with reasoning]

### Out of Scope:
- [Deferred item with reason]

### Edge Cases Identified:
- [Edge case 1 and how to handle]
- [Edge case 2 and how to handle]

Ready to plan? Run: `gsd plan [N]`
```

**CONTEXT.md template**:
```markdown
# Phase [N] Context

## Decisions
- **[Topic]**: [Decision] - [Reasoning]
- **[Topic]**: [Decision] - [Reasoning]

## Out of Scope
- [Item] - [Why deferred/rejected]

## Edge Cases
- [Case] → [How to handle]

## Open Questions
- [Question that needs answering during planning]
```

---

### `gsd plan [N]`

**Context to load**:
- PROJECT.md (tech stack section)
- ROADMAP.md (phase N only)
- CONTEXT.md (if exists)
- **ARCHITECTURE.md (if exists from agent-architect)** ← Architectural decisions
- Previous phase SUMMARY.md (if exists)

**Process**:
1. **Research** (optional): Spawn researcher subagent for complex/unfamiliar domains

2. **Plan**: Break into 2-3 atomic tasks
   - **If ARCHITECTURE.md present** (agent-architect was used):
     - Use agent definitions (identity + task dispatch templates) → Task for implementing agents
     - Use tool specifications (built-in + custom MCP + external MCP) → Task for tools + MCP setup
     - Use orchestration pattern + guiding skill → Task for orchestration + interaction loop
     - Reference architecture decisions in all plans
     - Instruct prompts to be stored as markdown files in `prompts/` directory
   - **Standard phases**: Break phase into logical atomic tasks

3. **Validate**: Check plan completeness

**Generate**: Task plans using XML format.

For XML task templates, see [references/XML-TEMPLATES.md](references/XML-TEMPLATES.md).

**Output**: `.gsd/phases/phase-N/PLAN-1.md`, `PLAN-2.md`, etc.

**Planning depth** (adaptive based on configuration):
- **Quick**: Minimal specs, basic acceptance criteria
- **Standard**: Clear descriptions, testable criteria
- **Comprehensive**: Detailed specs, edge cases, examples
- **Adaptive**: Adjust based on task complexity

Each PLAN.md should be **executable** - another Claude instance can implement it without additional context.

---

### `gsd execute [N]`

**For EACH task in phase**:

**Context to load (fresh per task)**:
- PROJECT.md (tech stack only - ~50 lines)
- Current PLAN-X.md (full)
- Relevant source files only

**Process**:
1. Announce: "Starting Task [X]: [Name]"
2. Execute according to plan
3. Self-verify against acceptance criteria
4. Commit (if git workflow enabled):
   ```bash
   git add -A && git commit -m "type(phase-N): description

   - Detail 1
   - Detail 2

   Co-Authored-By: Claude <noreply@anthropic.com>"
   ```
5. Announce: "Task [X] complete - [summary]"
6. **Clear context**
7. Next task

**Commit types**: feat, fix, docs, refactor, test, chore

**Between tasks output**:
```
---
✓ Task 1 complete: [one-line summary]

Clearing context for Task 2...
Loading: PROJECT.md (tech), PLAN-2.md, [relevant files]

Starting Task 2: [Name]
---
```

**Important**: The "clearing context" announcement is a mental cue to actually reset context. Don't carry forward details from previous tasks.

---

### `gsd verify [N]`

**Context to load**:
- ROADMAP.md (phase N goals)
- All PLAN-X.md files for phase
- STATE.md

**Process**:
1. Extract testable deliverables from plans
2. For each deliverable:
   - **Automated**: Run test commands (based on configuration)
   - **Manual**: Provide verification instructions
3. Document results
4. If all pass → suggest `gsd complete [N]`
5. If any fail → identify failing task, suggest fix

**Verification based on configuration**:
- **Automated tests**: pytest, jest, npm test, go test, etc.
- **Manual checks**: curl commands, UI walkthrough, CLI usage

**Output**:
```
## Verification Results: Phase [N]

### Automated Tests
[✓ / ✗] Unit tests pass
[✓ / ✗] Integration tests pass
[✓ / ✗] Type checking clean
[✓ / ✗] Linter clean

### Manual Checks
- [ ] Check 1: [specific instruction]
- [ ] Check 2: [specific instruction]

### Overall Status
[PASS / FAIL with summary]

[If PASS]
All verification passed. Run `gsd complete [N]` to finalize.

[If FAIL]
Issues found:
- Task [X]: [specific failure]
Suggested action: Fix and re-verify
```

---

### `gsd status`

**Context to load**: STATE.md only

**Output**:
```
# GSD Status

**Project**: [Name]
**Phase**: [N] - [Phase Name]
**Status**: [Not Started / Planning / Executing / Verifying]

## Progress
[■■■□□□□□□□] 30% (3/10 phases)

## Completed Phases
- Phase 1: [Name] ✓
- Phase 2: [Name] ✓

## Current Phase Tasks
- [x] Task 1: [brief description]
- [ ] Task 2: [brief description] ← YOU ARE HERE
- [ ] Task 3: [brief description]

## Next Action
`gsd execute 3` (continue with task 2)

## Recent Decisions
- [Most recent decision from STATE.md]

## Blockers
[None / list of blockers]
```

---

### `gsd complete [N]`

**Process**:
1. Generate SUMMARY.md (deliverables, files, decisions, metrics)
2. Update STATE.md (mark complete, advance to N+1)
3. Update ROADMAP.md (mark requirements done)
4. Optional: Git tag if milestone complete

**Output**: "Phase [N] complete ✓. Run `gsd discuss [N+1]` for next phase."

---

## Additional Commands

### `gsd add-phase`
Append a new phase to the roadmap interactively.

### `gsd pause`
Save current state for resuming later. Updates STATE.md with pause timestamp and context.

### `gsd resume`
Restore from paused state. Shows what was in progress and suggests next action.

### `gsd quick [description]`
Execute a quick ad-hoc task without full planning workflow. Useful for small fixes.

---

## Subagent Architecture

When spawning subagents, use minimal focused context:

| Subagent | Purpose | Context |
|----------|---------|---------|
| Researcher | Investigate domain | Query + PROJECT.md tech stack |
| Planner | Create task plans | Phase goal + CONTEXT.md |
| Checker | Validate plans | Plan + requirements |
| Executor | Implement tasks | Single PLAN.md + relevant files |

**Rule**: The orchestrator (main GSD) never does heavy lifting. It spawns, waits, integrates.

---

## Best Practices

1. **Fresh context per task** - Never accumulate across tasks
2. **No code during discuss** - Discuss is for requirements only
3. **Atomic means atomic** - If >15 min, split it
4. **Verify everything** - Even if it "looks right"
5. **Document decisions** - Future Claude instances need this
6. **Commit per task** - Git bisect finds exact failures
7. **Keep PROJECT.md lean** - Details go in REQUIREMENTS or phase docs
8. **One phase at a time** - Complete current before planning next
9. **Prompts as markdown files** - For agent projects, store prompts in `prompts/*.md`

For complete command reference, see [references/COMMANDS-REFERENCE.md](references/COMMANDS-REFERENCE.md).

---

## When to Use GSD

**Use GSD when**:
- Projects taking > 2 hours
- Multiple interconnected features
- Need to maintain context across sessions
- Want systematic verification
- Working on production code

**Skip GSD when**:
- Quick scripts (< 1 hour)
- Exploratory prototyping
- Single-file changes
- Emergency hotfixes
- You already have detailed specs

---

## Architectural Integration (agent-architect)

GSD integrates with **agent-architect** for professional architectural design of ANY complex phase.

### When to Use

**For every `gsd discuss [N]`**, GSD offers the agent-architect interview.

agent-architect provides structured 5-phase architectural design:
- Phase 1: Strategy & Pattern Selection
- Phase 2: Team/Components & Tools
- Phase 3: Orchestration & Structure
- Phase 4: Production Readiness (Security, Guardrails, Monitoring)
- Phase 5: Implementation Plan Approval

**Works for ANY complex system** - API design, data pipelines, AI agents, microservices, frontends, etc.

### How It Works

1. **Offer**: During `gsd discuss [N]`, AskUserQuestion offers agent-architect
2. **User Choice**: Accept (recommended) or skip to standard discuss
3. **Architecture**: If accepted, agent-architect runs 5-phase interview
4. **Integration**: Architecture saved to `ARCHITECTURE.md`
5. **Planning**: GSD loads `ARCHITECTURE.md` during planning
6. **Implementation**: Fresh context per task with architecture guidance

### File Structure with Architecture

```
.gsd/phases/phase-N/
├── CONTEXT.md         # Standard GSD decisions
├── ARCHITECTURE.md    # Professional architecture from agent-architect ← NEW
├── PLAN-1.md          # Implements component 1 (references ARCHITECTURE.md)
├── PLAN-2.md          # Implements component 2
├── PLAN-3.md          # Implements component 3
└── SUMMARY.md         # What was built
```

### Benefits

- ✅ **Architectural rigor**: Professional 5-phase design process for any system
- ✅ **Consistent quality**: Fresh context per task prevents degradation
- ✅ **Seamless integration**: Architecture flows naturally into planning
- ✅ **Universal**: Works for AI agents, APIs, pipelines, frontends - anything complex
- ✅ **User control**: Semi-automatic with approval points

### Learn More

For complete integration guide with examples and detailed workflows:
**[references/ARCHITECT-INTEGRATION.md](references/ARCHITECT-INTEGRATION.md)**

---

## Domain Skill Integration

GSD integrates with domain-specific skill systems for specialized expertise during all phases.

### How It Works

1. **`gsd init`**: Tech stack captured in PROJECT.md → domain detected from keywords
2. **`gsd discuss`**: Domain detected → offer domain skill consultation alongside agent-architect
3. **`gsd plan`**: Domain profile informs task decomposition → sub-skill references in PLAN actions
4. **`gsd execute`**: PLAN action fields include domain skill pattern references → best practices enforced via rules
5. **`gsd verify`**: Domain-specific verification checklist appended to standard checks

### Supported Domains

| Domain | Skill System | Detection Keywords | Profile |
|--------|-------------|-------------------|---------|
| ML/DL | `ml-dl-skills` | PyTorch, TensorFlow, sklearn, neural network, model training, CNN, BERT, RAG, embeddings, deep learning, NLP, computer vision | [DOMAIN-INTEGRATION.md](references/DOMAIN-INTEGRATION.md) |

### Domain Detection in `gsd discuss [N]`

After the agent-architect offer (step 2), add domain detection (step 3):

1. Scan PROJECT.md tech stack for domain keywords
2. If domain detected, offer domain skill consultation:
   ```
   Use AskUserQuestion:
   "ML/DL domain detected in your project. I can load
   specialized ML/DL expertise for this phase — covering
   data strategy, model selection, evaluation planning,
   and ML best practices.

   What would you like to do?"

   Options:
   [1] Load ML/DL expert consultation (Recommended)
   [2] Continue with standard discuss
   ```
3. If accepted: Load domain profile from DOMAIN-INTEGRATION.md
4. Ask domain-specific clarification questions
5. Include domain decisions in CONTEXT.md under `## Domain Decisions` section

### Domain-Aware Planning

When CONTEXT.md contains domain decisions, `gsd plan` should:
- Reference specific sub-skill patterns in PLAN `<action>` fields
- Use `<domain-skill>` tag to declare which skill the executor should consult
- Include domain-specific verification in `<verify>` fields

For complete domain integration guide: [references/DOMAIN-INTEGRATION.md](references/DOMAIN-INTEGRATION.md)

---

## File Size Management

To keep context loading efficient:

| File | Target Lines | Max Lines |
|------|--------------|-----------|
| PROJECT.md | 200-300 | 500 |
| REQUIREMENTS.md | 500-800 | 1000 |
| ROADMAP.md | 300-400 | 500 |
| STATE.md | 100-150 | 200 |
| PLAN-X.md | 100-150 | 200 |
| CONTEXT.md | 150-200 | 300 |

If files exceed max, refactor or split into reference documents.
