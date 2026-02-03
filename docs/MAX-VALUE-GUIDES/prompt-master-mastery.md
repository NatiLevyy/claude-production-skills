# Prompt Master - Mastery Guide

> How to get maximum value from prompt-master

## When to Use Prompt Master

**Perfect for:**
- Creating production prompts
- Optimizing existing prompts
- Building prompt chains
- Designing skill prompts
- Claude-specific optimization

**Skip for:**
- One-off questions
- Simple tasks
- When you already know exactly what you want

## The 5-Phase Process

### Phase 0: Skill Scan
**What happens**: Automatically scans available skills

**Why it matters**: Detects if your task should use:
- `gsd-orchestration` (full project)
- `agent-architect` (agent system)
- Other specialized skills

### Phase 1: Discovery
**What happens**: Structured interview

Questions cover:
- Prompt type (task, system, agent, chain)
- Scope (quick, production, full system)
- Task details
- Target model (Claude, GPT, universal)
- Output format
- Expertise level
- Audience
- Examples availability
- Edge case handling

**Pro tip**: Be specific. The more detail, the better the prompt.

### Phase 2: Analysis
**What happens**: Technique selection

Output:
```
## Thinking Pattern Analysis

**Classification**: [type]
**Complexity**: Simple/Medium/Complex
**Framework**: XML-First (Claude native)

**Techniques Applied:**
- [x] Role/Persona — clear expertise needed
- [x] Chain of Thought — complex reasoning
- [ ] Few-Shot — consistent format not critical
- [x] XML Tags — Claude optimization
...
```

**Pro tip**: Trust the technique selection but request changes if you know better.

### Phase 3: Construction
**What happens**: Prompt built with selected techniques

Output structure:
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THE PROMPT (English)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[Complete, copy-paste ready prompt]

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PROMPT BLUEPRINT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Architecture: [Framework + why]
Techniques: [List with justification]
Variables: [{{PLACEHOLDERS}}]
Usage: [Where to use]

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
USAGE GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

How to use: [Steps]
Tuning tips: [What to adjust]
```

### Phase 4: Refine
**What happens**: Quality evaluation

10-point rubric:
1. Clarity (1-10)
2. Specificity (1-10)
3. Structure (1-10)
4. Examples (1-10)
5. Constraints (1-10)
6. Output Format (1-10)
7. Edge Cases (1-10)
8. Role Definition (1-10)
9. Reasoning (1-10)
10. Completeness (1-10)

**Score guide:**
- 90-100: Production-ready
- 75-89: Minor refinements
- 60-74: Several improvements
- Below 60: Rebuild

## Technique Cheat Sheet

| Technique | When to Use | Claude Benefit |
|-----------|-------------|----------------|
| Role/Persona | Need expertise | Better quality |
| Chain of Thought | Complex reasoning | Accuracy |
| Few-Shot | Consistent format | Reliability |
| XML Tags | Structure | Native parsing |
| Prefill | Control output start | Format control |
| Self-Verification | High accuracy | Error reduction |
| Prompt Chaining | Multi-step | Maintainability |

## Framework Selection

| Framework | Best For |
|-----------|----------|
| **XML-First** | Claude (default) - structured, reliable |
| **CO-STAR** | Communication tasks - context-focused |
| **RISEN** | Process tasks - step-oriented |
| **Mega-Prompt** | Production systems - comprehensive |

## Pro Tips

### 1. Claude-Specific Optimization

XML tags are Claude's native language:
```xml
<role>You are a senior code reviewer</role>
<context>
{{code_to_review}}
</context>
<instructions>
Review for: security, performance, maintainability
</instructions>
<output_format>
1. Summary
2. Critical Issues
3. Suggestions
</output_format>
```

### 2. Document Placement

For prompts with long context:
```
[System instructions here - SHORT]

<documents>
[Long context here - can be huge]
</documents>

[Instructions referencing documents - SHORT]
```

This improves output quality by ~30%.

### 3. Prefill for Control

Start Claude's response:
```json
{"analysis":
```

Claude continues from there, ensuring JSON output.

### 4. NEVER/ALWAYS Rules

Be explicit about constraints:
```
NEVER:
- Make up citations
- Skip the summary section
- Use technical jargon without explanation

ALWAYS:
- Cite sources with [Source Name]
- Include uncertainty when unsure
- End with actionable next steps
```

## Common Mistakes

### Mistake 1: Vague Instructions
```
"Write something good."  # ❌
```

Fix: Be specific about format, length, style, audience.

### Mistake 2: Missing Examples
```
"Format the output nicely."  # ❌
```

Fix: Show exactly what you want:
```xml
<example>
Input: [example input]
Output: [exact format you want]
</example>
```

### Mistake 3: No Edge Case Handling
```
# What if input is empty? Malformed? Too long?
```

Fix: Define behavior for edge cases explicitly.

### Mistake 4: Wrong Placement
```
[20,000 words of context]
[Instructions at the end]  # ❌ Instructions lost
```

Fix: Instructions at start, then context, then specific questions.

## Special Modes

### Optimize Existing Prompt
```
/prompt-master "Optimize this prompt: [your prompt]"
```

Gets: Score, strengths, improvements, optimized version.

### Build Prompt Chain
```
/prompt-master "Create a prompt chain for [multi-step process]"
```

Gets: Multiple prompts with handoff tags.

### Create Skill Prompt
```
/prompt-master "Create a skill prompt for [capability]"
```

Gets: YAML frontmatter + skill-formatted prompt.

## Integration Patterns

### With GSD
When scope is "full project":
1. Prompt Master offers GSD initialization
2. Accept to get structured development
3. Prompts become phase deliverables

### With Agent-Architect
When type is "agent system":
1. Prompt Master offers agent-architect
2. Accept to run 5-phase interview
3. Get system prompts for each agent

## Quality Checklist

Before using your prompt:

- [ ] Clear role definition
- [ ] Specific task instructions
- [ ] Output format specified
- [ ] Examples provided (if needed)
- [ ] Edge cases handled
- [ ] No ambiguous language
- [ ] Appropriate length
- [ ] Tested with sample inputs
