# Skill Packaging Template

Use this template when Phase 6 is triggered — packaging a built CrewAI crew as a reusable Claude Code skill.

## Table of Contents

- [Generated SKILL.md Template](#generated-skillmd-template)
- [Generated default-agents.md Template](#generated-default-agentsmd-template)
- [Generated default-tasks.md Template](#generated-default-tasksmd-template)
- [Generated default-tools.md Template](#generated-default-toolsmd-template)
- [Packaging Checklist](#packaging-checklist)

---

## Generated SKILL.md Template

Generate this file adapted to the specific crew that was built:

```yaml
---
name: {skill-name}
description: |
  {One-line description of what this crew does and when to use it.}
  {Second line: specific triggers — "Use when the user asks about X, Y, or Z."}
allowed-tools: Read, Bash(crewai *), Bash(uv *)
argument-hint: "{hint about expected arguments}"
---
```

```markdown
# {Skill Display Name}

Build and run a {crew type} crew for {purpose}.

## What This Crew Does

{2-3 sentences describing the crew's purpose, agents, and output.}

## Architecture

- **Process:** {Sequential / Hierarchical / Flow}
- **Agents:** {N} — {list of roles}
- **Tools:** {list of tools used}
- **Memory:** {Short-Term / Long-Term / Hybrid / None}
- **Guardrails:** {list of guardrails}

## Quick Start

Run immediately with defaults:

    crewai create crew {project-name}
    # Copy agents.yaml, tasks.yaml, crew.py from references
    crewai install
    crewai run

## Agent & Task Details

- Agent configurations: [references/default-agents.md](references/default-agents.md)
- Task configurations: [references/default-tasks.md](references/default-tasks.md)
- Custom tools: [references/default-tools.md](references/default-tools.md)

## Customization

Adjust these parameters to adapt the crew:

| Parameter | File | Description |
|-----------|------|-------------|
| {param1} | agents.yaml | {what it controls} |
| {param2} | tasks.yaml | {what it controls} |
| {param3} | .env | {what it controls} |

## Environment Variables

    ANTHROPIC_API_KEY=...    # Required
    {OTHER_KEY}=...          # {description}
```

**Rules for the generated SKILL.md:**
- Under 200 lines
- No interview flow — decisions are already baked in
- Focus on quick start + customization
- Reference files for details, not inline code

---

## Generated default-agents.md Template

Extract from the built crew's agent definitions:

```markdown
# Default Agent Configurations

## Agent 1: {Role Name}

**agents.yaml entry:**

    {agent_key}:
      role: >
        {role}
      goal: >
        {goal}
      backstory: >
        {backstory}

**Python definition:**

    @agent
    def {agent_key}(self) -> Agent:
        return Agent(
            config=self.agents_config['{agent_key}'],
            tools=[{tools}],
            verbose=True,
            max_iter={N},
            allow_delegation={True/False}
        )

---

## Agent 2: {Role Name}

{Same structure, repeat for each agent}
```

---

## Generated default-tasks.md Template

Extract from the built crew's task definitions:

```markdown
# Default Task Configurations

## Task 1: {Task Name}

**tasks.yaml entry:**

    {task_key}:
      description: >
        {description}
      expected_output: >
        {expected_output}
      agent: {agent_key}

**Python definition:**

    @task
    def {task_key}(self) -> Task:
        return Task(
            config=self.tasks_config['{task_key}'],
            context=[{dependencies}]  # if any
        )

**Depends on:** {list of upstream tasks, or "None (first task)"}

---

## Task 2: {Task Name}

{Same structure, repeat for each task}
```

---

## Generated default-tools.md Template

Only generate this file if custom tools were created:

```markdown
# Custom Tool Implementations

## Tool 1: {Tool Name}

**Purpose:** {what this tool does}

**Input schema:**

    class {ToolName}Input(BaseModel):
        {field}: {type} = Field(..., description="{description}")

**Implementation:**

    class {ToolName}(BaseTool):
        name: str = "{tool_name}"
        description: str = "{description}"
        args_schema: Type[BaseModel] = {ToolName}Input

        def _run(self, {field}: {type}) -> str:
            {implementation}

**Used by:** {agent name(s)}

---

## Tool 2: {Tool Name}

{Same structure, repeat for each custom tool}
```

---

## Packaging Checklist

Before finalizing the skill package, verify:

| # | Check | Details |
|---|-------|---------|
| 1 | SKILL.md under 200 lines | Focused, no interview flow |
| 2 | YAML frontmatter complete | name, description, allowed-tools |
| 3 | Description explains WHEN to use | Triggers, not just "what" |
| 4 | References one level deep | SKILL.md -> references/*.md |
| 5 | All agents documented | default-agents.md has every agent |
| 6 | All tasks documented | default-tasks.md has every task with dependencies |
| 7 | Custom tools extracted | default-tools.md (only if custom tools exist) |
| 8 | Environment variables listed | .env requirements in SKILL.md |
| 9 | Customization section present | Parameters users might change |
| 10 | Quick start works | Copy-paste commands to get running |
| 11 | No secrets in files | API keys only referenced, never hardcoded |
| 12 | kebab-case name | Lowercase, hyphens, max 64 chars |
