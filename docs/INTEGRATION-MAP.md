# Skill Integration Map

## Overview Diagram

```
                    ┌─────────────────┐
                    │  prompt-master  │
                    │  Creates Prompts│
                    └────────┬────────┘
                             │ Creates prompts for
                             ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ svg-logo-design │    │ agent-architect │◄───│ gsd-orchestrat. │
│   SVG Output    │    │   AI Systems    │    │   Orchestration │
└─────────────────┘    └────────┬────────┘    └────────┬────────┘
                                │                      │
                                └──────────┬───────────┘
                                           │ Domain expertise
                                           ▼
                                ┌─────────────────────┐
                                │    ml-dl-skills     │
                                │   17 Sub-skills     │
                                └─────────────────────┘
```

## Integration Points

### 1. gsd-orchestration ↔ agent-architect

**When**: During `gsd discuss [N]` for AI agent phases

**How**: GSD detects AI/agent keywords in project and offers agent-architect interview

**Trigger Keywords**: agent, AI system, orchestration, multi-agent, autonomous

**Flow**:
```
gsd discuss 1
    │
    ├─► Detects "agent" in PROJECT.md tech stack
    │
    └─► Offers: "Would you like to run agent-architect interview? [Y/n]"
            │
            └─► If Y: Invokes /agent-architect
                    │
                    └─► Saves output to: .gsd/phases/phase-1/ARCHITECTURE.md
```

**Output**: `.gsd/phases/phase-N/ARCHITECTURE.md` containing:
- Agent definitions
- Tool architecture
- Orchestration pattern
- Memory strategy
- Guardrails

**Documentation**: `skills/gsd-orchestration/references/ARCHITECT-INTEGRATION.md`

---

### 2. gsd-orchestration ↔ ml-dl-skills

**When**: Tech stack contains ML/DL keywords

**How**: GSD detects domain and loads appropriate ml-dl sub-skills

**Trigger Keywords**: PyTorch, TensorFlow, ML, machine learning, neural network, transformer, BERT, GPT, RAG, embedding, training, model, dataset

**Flow**:
```
gsd discuss 1
    │
    ├─► Detects "PyTorch" in PROJECT.md
    │
    └─► Loads relevant ml-dl sub-skills:
            ├─► pytorch-mastery (for implementation)
            ├─► deep-learning-core (for architecture)
            └─► mlops-experiment (for tracking)
```

**Available Task Skills**:
- `/debug-training [error]` - 4-phase debugging for training issues
- `/explain-concept [concept]` - Explanations with diagrams
- `/find-dataset [task]` - Data sourcing guidance

**Documentation**: `skills/gsd-orchestration/references/DOMAIN-INTEGRATION.md`

---

### 3. prompt-master ↔ agent-architect

**When**: Creating prompts for multi-agent systems

**How**: prompt-master Phase 0 scans available skills and offers agent-architect

**Flow**:
```
/prompt-master
    │
    ├─► Phase 0: Skill Scan
    │       └─► Discovers agent-architect
    │
    ├─► Phase 1: Discovery Interview
    │       │
    │       └─► User selects "Agent System" type
    │               │
    │               └─► Offers: "Want to use agent-architect for full design?"
    │
    └─► If accepted: Invokes /agent-architect
            │
            └─► Returns to prompt-master with agent definitions
                    │
                    └─► Builds system prompts for each agent
```

**Output**: Production-ready system prompts for:
- Orchestrator agent
- Worker agents
- Tool definitions

---

### 4. prompt-master ↔ gsd-orchestration

**When**: Task requires full project scope

**How**: prompt-master detects "full project" scope and offers GSD initialization

**Flow**:
```
/prompt-master
    │
    ├─► Phase 1: Discovery Interview
    │       │
    │       └─► User selects "Full Project" scope
    │               │
    │               └─► Offers: "Want to initialize GSD for structured development?"
    │
    └─► If accepted: Invokes /gsd init
            │
            └─► GSD creates project structure
                    │
                    └─► Prompts become phase deliverables
```

---

### 5. agent-architect ↔ ml-dl-skills

**When**: Building ML/DL agent systems

**How**: agent-architect Phase 2 suggests ML domain tools and references

**Flow**:
```
/agent-architect
    │
    ├─► Phase 2: Team Definition
    │       │
    │       └─► Detects ML/DL task description
    │               │
    │               └─► Suggests:
    │                       ├─► ml-dl-skills for domain patterns
    │                       ├─► RAG architecture from rag-retrieval
    │                       └─► Training patterns from pytorch-mastery
    │
    └─► Phase 4: Production Readiness
            │
            └─► References:
                    ├─► mlops-experiment for tracking
                    └─► model-interpretability for explainability
```

---

## Cross-Skill Workflows

### Workflow 1: Full AI Project from Scratch

```
1. /gsd init                    # Initialize project structure
   └─► Creates: .gsd/PROJECT.md, REQUIREMENTS.md, ROADMAP.md

2. /gsd discuss 1               # Design phase 1
   ├─► Offered: /agent-architect (for AI architecture)
   └─► Offered: ml-dl-skills (if ML detected)

3. /agent-architect             # 5-phase interview
   └─► Saves: .gsd/phases/phase-1/ARCHITECTURE.md

4. /gsd plan 1                  # Create atomic tasks
   └─► References: ARCHITECTURE.md for task breakdown

5. /gsd execute 1               # Implement with fresh context
   └─► Each task: ~15 min, 2-3 files

6. /gsd verify 1                # Verify against checklist
   └─► Runs: test commands, manual checks

7. /gsd complete 1              # Archive, move to phase 2
```

### Workflow 2: Create Agent System Prompts

```
1. /prompt-master               # Start prompt engineering
   └─► Phase 0: Scans available skills

2. Select "Agent System" type   # In discovery interview
   └─► Triggers routing to agent-architect

3. /agent-architect             # Full architecture
   └─► 5-phase interview
   └─► Returns agent definitions

4. prompt-master continues      # Builds prompts
   └─► Creates system prompt for each agent
   └─► Adds guardrails from Phase 4

5. Delivery                     # Production-ready
   └─► System prompts
   └─► Task dispatch templates
   └─► Tool definitions
```

### Workflow 3: ML Project with Domain Expertise

```
1. /gsd init                    # Project: "Build sentiment analyzer"
   └─► PROJECT.md includes: PyTorch, Transformers

2. /gsd discuss 1               # Phase 1: Data Pipeline
   └─► ML/DL keywords detected
   └─► Loads: data-pipeline, nlp-classical

3. /find-dataset sentiment      # Data sourcing
   └─► Suggests: IMDb, SST, custom scraping

4. /gsd plan 1                  # Task breakdown
   └─► Tasks reference ml-dl patterns

5. /gsd execute 1               # Implementation
   └─► Rules enforce: ml-best-practices.md

6. /debug-training loss_nan     # If issues
   └─► 4-phase debugging with pytorch-mastery

7. /gsd verify 1                # Verification
   └─► ML-specific checklist
```

### Workflow 4: Brand Identity Project

```
1. /prompt-master               # Design brand voice prompt
   └─► Creates: Brand personality prompt

2. /svg-logo-designer           # Create visual identity
   └─► 7-phase design process
   └─► Delivers: 30-75 SVG files

3. (Optional) /gsd init         # If full brand system
   └─► Phase 1: Logo design
   └─► Phase 2: Brand guidelines
   └─► Phase 3: Marketing assets
```

---

## Integration Configuration

### Enable/Disable Integrations

In each skill's SKILL.md, the `integrations` field controls behavior:

```yaml
integrations:
  agent-architect: auto    # Offer automatically when relevant
  ml-dl-skills: auto       # Load when ML keywords detected
  gsd-orchestration: manual # Only invoke explicitly
```

Values:
- `auto`: Offer/load automatically based on context
- `manual`: Only invoke with explicit command
- `disabled`: Never integrate

### Context Sharing

Skills share context through:

1. **File system**: `.gsd/` structure, `ARCHITECTURE.md`
2. **Skill invocation**: `Skill("skill-name", "args")`
3. **Rules**: Shared rules in `.claude/rules/`

---

## Dependency Graph

```
gsd-orchestration
├── Requires: Python 3.8+ (validation scripts)
├── Uses: Task tool (subagents)
├── Uses: Skill tool (domain skills)
├── Integrates: agent-architect (during discuss)
├── Integrates: ml-dl-skills (domain detection)
└── Scripts: validate_plan.py, check_state.py

agent-architect
├── Requires: Claude Agent SDK
├── Uses: Bash (claude *, pip *, uv *)
├── Uses: Read (project context)
├── Integrates: ml-dl-skills (ML/DL agents)
├── Integrates: Ralph Command Center (optional)
└── Can be packaged as: Reusable Skill

ml-dl-skills
├── Contains: 17 sub-skills
├── Uses: All standard tools
├── Integrates: gsd-orchestration (phase awareness)
└── Task skills: /debug-training, /explain-concept, /find-dataset

prompt-master
├── Uses: AskUserQuestion (interview)
├── Uses: Skill (integration scan)
├── Integrates: agent-architect (agent prompts)
├── Integrates: gsd-orchestration (project scope)
└── References: 4 technique documents

svg-logo-designer
├── Uses: Write (SVG files)
├── Uses: AskUserQuestion (requirements)
└── Standalone (no integrations)
```

---

## Troubleshooting Integrations

### Integration not triggering?

1. Check SKILL.md has correct keywords in `description`
2. Verify PROJECT.md contains trigger keywords
3. Check integrations are not set to `disabled`

### Wrong skill being invoked?

1. Be more specific in your request
2. Use explicit command: `/skill-name`
3. Check keyword overlap between skills

### Context not shared?

1. Verify file paths are correct
2. Check `.gsd/` structure exists
3. Ensure previous phase completed successfully
