# Prompt Master

> Expert prompt engineer that creates perfect, optimized prompts for any task

[![Version](https://img.shields.io/badge/version-1.0.0-blue)]()
[![Languages](https://img.shields.io/badge/languages-EN%20%7C%20HE-orange)]()

## Overview

Prompt Master conducts a structured interview, scans available skills for integration, selects the right techniques, and builds Claude-optimized prompts. The interface is in Hebrew, but prompts are generated in English.

## Features

- **5-Phase Process**: Discovery → Analysis → Construction → Refine
- **Skill Integration**: Auto-scans for gsd-orchestration, agent-architect
- **12+ Techniques**: CoT, Few-Shot, XML Tags, Prefill, and more
- **4 Frameworks**: CO-STAR, RISEN, XML-First, Mega-Prompt
- **10-Point Quality Rubric**: Automatic evaluation
- **Bilingual**: Hebrew interface, English output

## Quick Start

```bash
# Start prompt engineering
/prompt-master "Create a code review assistant"

# Or with an existing prompt to optimize
/prompt-master "Optimize this prompt: [your prompt]"
```

## The 5 Phases

### Phase 0: Skill Scan
- Scans available skills
- Identifies integration opportunities

### Phase 1: Discovery
- Structured interview via AskUserQuestion
- Core intent, scope, task details
- Target model, output format
- Skill integration offer

### Phase 2: Analysis
- Task classification
- Complexity assessment
- Framework selection
- Technique selection with rationale

### Phase 3: Construction
- Build the prompt with selected techniques
- Apply Claude-specific optimizations
- Include all required sections
- Provide usage guide

### Phase 4: Refine
- Evaluate against 10-point checklist
- Identify improvement areas
- Iterate until quality threshold met

## Techniques Available

| Technique | Complexity | Use When |
|-----------|------------|----------|
| Role/Persona | Low | Need specific expertise |
| Chain of Thought | Low | Complex reasoning |
| Few-Shot Examples | Medium | Consistent format needed |
| XML Tags | Low | Claude (structure) |
| Prefill Response | Low | Control start of output |
| Self-Correction | High | High accuracy needed |
| Prompt Chaining | High | Multi-step process |

## Frameworks

| Framework | Best For |
|-----------|----------|
| **XML-First** | Claude-native, best quality |
| **CO-STAR** | Communication-focused tasks |
| **RISEN** | Process-oriented tasks |
| **Mega-Prompt** | Complex production prompts |

## Integration

### With gsd-orchestration
When task is a full project, offers GSD initialization for structured development.

### With agent-architect
When task requires AI agent system, offers agent-architect interview.

## Documentation

- [SKILL.md](SKILL.md) - Complete process
- [references/technique-catalog.md](references/technique-catalog.md) - All techniques
- [references/frameworks.md](references/frameworks.md) - Framework templates
- [references/claude-optimization.md](references/claude-optimization.md) - Claude-specific rules
- [references/prompt-quality-checklist.md](references/prompt-quality-checklist.md) - Quality rubric

## Requirements

- Claude Code CLI

## License

MIT
