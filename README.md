# Claude Production Skills

> A curated collection of production-ready skills for Claude Code CLI

[![Version](https://img.shields.io/badge/version-1.0.0-blue)]()
[![Claude Code](https://img.shields.io/badge/Claude%20Code-compatible-green)]()
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Languages](https://img.shields.io/badge/languages-EN%20%7C%20HE-orange)]()

## Overview

This repository contains 5 battle-tested, production-ready skills for Claude Code that work together as an integrated development ecosystem. Each skill is designed to maximize developer productivity while maintaining high code quality.

## Skills Included

| Skill | Description | Use When |
|-------|-------------|----------|
| **gsd-orchestration** | Spec-driven development with context engineering | Projects > 2 hours, multiple features |
| **agent-architect** | Build AI agent systems with structured interviews | Creating multi-agent systems |
| **ml-dl-skills** | 17 specialized ML/DL sub-skills | Any machine learning project |
| **prompt-master** | Professional prompt engineering | Need optimized prompts |
| **svg-logo-designer** | Create professional SVG logos | Brand identity, logos |

## Quick Start

### One-Line Installation (Recommended)

```bash
npx claude-production-skills
```

That's it! All 5 skills will be installed to your `~/.claude/skills/` directory.

### Alternative: PowerShell Installation

```powershell
# Clone the repository
git clone https://github.com/NatiLevyy/claude-production-skills.git

# Run the installer
cd claude-production-skills
.\scripts\install.ps1
```

### Manual Installation

```powershell
# Copy skills to your Claude Code skills directory
xcopy /E /I "skills\*" "%USERPROFILE%\.claude\skills\"
```

### Verify Installation

```bash
# In Claude Code, test a skill
/gsd status
```

## Integration Map

The skills are designed to work together seamlessly:

```
                    ┌─────────────────┐
                    │  prompt-master  │
                    │  Creates Prompts│
                    └────────┬────────┘
                             │
                             ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ svg-logo-design │    │ agent-architect │◄───│ gsd-orchestrat. │
│   SVG Output    │    │   AI Systems    │    │   Orchestration │
└─────────────────┘    └────────┬────────┘    └────────┬────────┘
                                │                      │
                                └──────────┬───────────┘
                                           ▼
                                ┌─────────────────────┐
                                │    ml-dl-skills     │
                                │   17 Sub-skills     │
                                └─────────────────────┘
```

### Key Integration Points

1. **gsd-orchestration ↔ agent-architect**: During `gsd discuss`, architecture interview is offered
2. **gsd-orchestration ↔ ml-dl-skills**: Auto-detection of ML/DL projects
3. **prompt-master ↔ agent-architect**: Creates prompts for multi-agent systems
4. **prompt-master ↔ gsd-orchestration**: Full project prompt workflows

See [docs/INTEGRATION-MAP.md](docs/INTEGRATION-MAP.md) for detailed integration documentation.

## Skill Highlights

### gsd-orchestration (v2.0.0)
- 11 subcommands for complete project lifecycle
- Context engineering prevents context rot
- Atomic task execution with verification
- Python validation scripts included

### agent-architect (v1.0.0)
- 5-phase architectural interview process
- Code templates for all agent patterns
- Production-ready guardrails and monitoring
- Ralph Command Center integration

### ml-dl-skills (v1.0.0)
- 17 specialized sub-skills covering:
  - Fundamentals, PyTorch, NLP, Vision
  - Transformers, RAG, Fine-tuning
  - Generative AI, Reinforcement Learning
  - MLOps, Model Interpretability
- Hebrew + English support

### prompt-master (v1.0.0)
- 5-phase prompt engineering process
- 12+ techniques with selection matrix
- 4 framework templates (CO-STAR, RISEN, XML-First, Mega-Prompt)
- 10-point quality evaluation rubric

### svg-logo-designer (v1.0.0)
- 7-phase design workflow
- Color psychology guide
- Multiple templates (Full, Quick, Hebrew)
- 30-75 SVG files per project

## Documentation

- [Installation Guide](docs/INSTALLATION.md)
- [Integration Map](docs/INTEGRATION-MAP.md)
- [Quick Start](docs/QUICKSTART.md)
- [Windows Guide](docs/WINDOWS-GUIDE.md)

### Mastery Guides (Get Maximum Value)

- [GSD Mastery](docs/MAX-VALUE-GUIDES/gsd-mastery.md)
- [Agent Architect Mastery](docs/MAX-VALUE-GUIDES/agent-architect-mastery.md)
- [ML/DL Skills Mastery](docs/MAX-VALUE-GUIDES/ml-dl-mastery.md)
- [Prompt Master Mastery](docs/MAX-VALUE-GUIDES/prompt-master-mastery.md)
- [SVG Logo Designer Mastery](docs/MAX-VALUE-GUIDES/svg-logo-mastery.md)

## Examples

See the [examples/](examples/) directory for complete working projects:

- `gsd-todo-api/` - Complete GSD project structure example
- `research-agent-system/` - Multi-agent system built with agent-architect

## Requirements

- [Claude Code CLI](https://claude.ai/download) installed and authenticated
- Windows 10/11, macOS 10.15+, or Linux
- Python 3.8+ (for validation scripts)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute.

## License

MIT - see [LICENSE](LICENSE)

## Support

- **Issues**: [GitHub Issues](https://github.com/YOUR_USERNAME/claude-production-skills/issues)
- **Hebrew Documentation**: [README-HE.md](README-HE.md)

---

Made with Claude Code
