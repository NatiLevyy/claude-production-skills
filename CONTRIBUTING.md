# Contributing to Claude Production Skills

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## How to Contribute

### Reporting Issues

1. Check existing issues to avoid duplicates
2. Use the issue templates provided
3. Include:
   - Clear description of the problem
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (OS, Claude Code version)

### Suggesting Enhancements

1. Open an issue with the "enhancement" label
2. Describe the use case
3. Explain how it integrates with existing skills

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Test thoroughly
5. Commit with conventional format: `type(scope): message`
6. Push and create a Pull Request

## Skill Development Guidelines

### SKILL.md Requirements

Every skill must have a `SKILL.md` file with:

```yaml
---
name: "skill-name"
description: "Description with trigger keywords..."
---
```

### File Structure

```
skill-name/
├── SKILL.md              # Main skill file (REQUIRED)
├── README.md             # GitHub documentation
├── manifest.json         # Skill metadata
├── CHANGELOG.md          # Version history
├── references/           # Reference documentation
│   └── *.md
└── examples/             # Usage examples
```

### Code Style

- Use clear, descriptive names
- Include comments for complex logic
- Follow existing patterns in the codebase
- Test on Windows (primary platform)

### Documentation

- Keep SKILL.md under 500 lines
- Include practical examples
- Document integration points
- Support both Hebrew and English where applicable

## Testing

Before submitting:

1. Verify YAML frontmatter is valid
2. Test all commands/triggers
3. Check Windows compatibility
4. Run validation scripts if available

```powershell
python scripts\validate-all.py
```

## Commit Message Format

Use conventional commits:

```
type(scope): description

[optional body]

[optional footer]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Formatting, no code change
- `refactor`: Code restructuring
- `test`: Adding tests
- `chore`: Maintenance tasks

Examples:
```
feat(gsd): add new verify command
fix(ml-dl): correct PyTorch example
docs(readme): update installation steps
```

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help maintain a welcoming community

## Questions?

Open an issue with the "question" label or reach out to maintainers.

---

Thank you for contributing!
