# GSD Example: Todo API Project

This example demonstrates a complete GSD project structure for a simple Todo API.

## What This Example Shows

1. **Complete .gsd/ structure** - All required files and organization
2. **Phase-based development** - How phases are structured
3. **XML task templates** - How PLAN files are formatted
4. **Context management** - How to keep files focused and sized appropriately

## How This Project Was Built

```bash
# 1. Initialize project
/gsd init
# Answered: Todo API, REST endpoints, Node.js/Express, PostgreSQL

# 2. Discuss phase 1 (Data Layer)
/gsd discuss 1
# Decided: Prisma ORM, UUID for IDs, soft delete

# 3. Plan phase 1
/gsd plan 1
# Created: PLAN-1.md (schema), PLAN-2.md (migrations)

# 4. Execute phase 1
/gsd execute 1
# Each task ran in fresh context

# 5. Verify phase 1
/gsd verify 1
# Ran tests, checked migrations

# 6. Complete phase 1
/gsd complete 1
# Archived, moved to phase 2
```

## File Structure

```
.gsd/
├── PROJECT.md         # ~150 lines - Vision, tech stack
├── REQUIREMENTS.md    # ~200 lines - Scoped requirements
├── ROADMAP.md         # ~100 lines - 3 phases
├── STATE.md           # ~50 lines - Current position
└── phases/
    └── phase-1/
        ├── CONTEXT.md       # ~80 lines - Decisions made
        ├── PLAN-1.md        # ~100 lines - First task
        ├── PLAN-2.md        # ~90 lines - Second task
        └── SUMMARY.md       # ~60 lines - Deliverables
```

## Key Learnings

### Context Engineering
- PROJECT.md stays under 500 lines
- Each PLAN file under 200 lines
- Only load relevant files per command

### Task Atomicity
- Each task: 15-20 minutes
- Each task: 2-3 files modified
- Clear verification for each

### Integration Points
- Could use `agent-architect` if building AI features
- Database design decisions captured in CONTEXT.md

## Try It Yourself

1. Review the files in this example
2. Use this as a template for your own project
3. Run `/gsd init` to start fresh
