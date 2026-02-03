# GSD Orchestration - Mastery Guide

> How to get maximum value from gsd-orchestration

## When to Use GSD

**Perfect for:**
- Projects taking > 2 hours
- Multiple interconnected features
- Production code development
- When you need systematic verification
- Long sessions where context rot is a risk

**Skip GSD for:**
- Quick fixes (< 30 min)
- Single-file changes
- Exploratory coding
- Learning/experimenting

## The Golden Workflow

```
gsd init
    │
    ▼
gsd discuss 1 ──► (Offer: agent-architect for AI projects)
    │
    ▼
gsd plan 1 ──► Validate with: python scripts/validate_plan.py
    │
    ▼
gsd execute 1 ──► Fresh context per task, ~15 min each
    │
    ▼
gsd verify 1 ──► Run tests, manual checks
    │
    ▼
gsd complete 1 ──► Git commit, update STATE.md
    │
    ▼
gsd discuss 2 ──► Next phase...
```

## Pro Tips

### 1. Init Questions Matter

During `gsd init`, be specific:
- ❌ "A todo app"
- ✅ "A REST API for todos with JWT auth, PostgreSQL, and soft delete"

### 2. Use Agent-Architect for AI Phases

When building anything with AI/agents:
```
gsd discuss 1
> Detected AI/agent keywords
> Offer: Run agent-architect interview? [Y]
```

This creates `.gsd/phases/phase-1/ARCHITECTURE.md` with:
- Agent definitions
- Tool architecture
- Orchestration pattern
- Production guardrails

### 3. Keep Plans Atomic

Each PLAN-X.md should:
- Be completable in ~15 minutes
- Modify 2-3 files maximum
- Have clear verification

**Too big:**
```xml
<task>
  <name>Implement entire auth system</name>
  <files>15 files</files>
</task>
```

**Right size:**
```xml
<task>
  <name>Create User model and migration</name>
  <files>prisma/schema.prisma, src/lib/prisma.ts</files>
</task>
```

### 4. Validate Plans Before Executing

```bash
python scripts/validate_plan.py .gsd/phases/phase-1/PLAN-1.md
```

Catches:
- Missing required fields
- Plans that are too large
- Vague verification commands

### 5. Use State for Continuity

`STATE.md` is your breadcrumb trail:
- Current position
- Recent decisions
- Blockers
- Next actions

Before ending a session:
```
gsd pause
```

Next session:
```
gsd resume
```

### 6. Quick for Small Tasks

Don't over-engineer small tasks:
```
gsd quick "Add error logging to auth middleware"
```

Runs a single task without full planning.

## Common Mistakes

### Mistake 1: Skipping Discuss Phase
```
gsd init
gsd plan 1  # ❌ Skipped discuss!
```

Fix: Always `gsd discuss N` first to capture decisions.

### Mistake 2: Loading All Files
```
# In your task context
Read: PROJECT.md, REQUIREMENTS.md, ROADMAP.md, STATE.md, CONTEXT.md,
      PLAN-1.md, PLAN-2.md, PLAN-3.md, ARCHITECTURE.md...
```

Fix: Only load files listed in the current PLAN.

### Mistake 3: Not Verifying
```
gsd execute 1
gsd complete 1  # ❌ Skipped verify!
```

Fix: Always `gsd verify N` before completing.

## Integration Combos

### GSD + Agent-Architect
For building AI systems:
1. `gsd init` with AI project
2. `gsd discuss 1` → Accept agent-architect
3. Complete 5-phase interview
4. ARCHITECTURE.md guides your plans

### GSD + ML/DL Skills
For ML projects:
1. `gsd init` with ML tech stack (PyTorch, etc.)
2. ML domain patterns auto-loaded
3. `/debug-training` available during execute
4. ML-specific verification checklist

## Metrics for Success

After using GSD, you should see:
- **Context quality**: Consistent output quality across tasks
- **Completion rate**: Higher finish rate on projects
- **Recovery speed**: Easy pickup after breaks
- **Verification confidence**: Know when things work

## Quick Reference Card

| Command | When | Load Context |
|---------|------|--------------|
| `gsd init` | New project | Nothing |
| `gsd discuss N` | Start phase | PROJECT.md, REQUIREMENTS.md |
| `gsd plan N` | After discuss | + CONTEXT.md |
| `gsd execute N` | After plan | Only PLAN-X.md files |
| `gsd verify N` | After execute | PLAN files + code |
| `gsd complete N` | After verify | STATE.md |
| `gsd status` | Anytime | STATE.md only |
| `gsd quick` | Small tasks | Minimal |
