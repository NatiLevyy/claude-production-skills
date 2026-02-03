# Changelog

All notable changes to gsd-orchestration will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2025-01-15

### Added
- **agent-architect integration**: Automatic offer during `gsd discuss` for AI projects
- **ml-dl-skills integration**: Domain detection for ML/DL projects
- **XML task templates**: Structured task specification format
- **Validation scripts**: `validate_plan.py` and `check_state.py`
- **Pause/resume**: Session continuity with `gsd pause` and `gsd resume`
- **Quick command**: Ad-hoc task execution with `gsd quick`
- **Add-phase command**: Dynamically add phases to roadmap

### Changed
- Refactored context engineering rules for better performance
- Improved file size limits and recommendations
- Enhanced verification checklist format

### Fixed
- Context loading for large projects
- Git commit message formatting

## [1.5.0] - 2024-12-01

### Added
- DOMAIN-INTEGRATION.md reference document
- Support for research subagents during init

### Changed
- Improved question flow in `gsd init`
- Better error messages for missing files

## [1.0.0] - 2024-10-15

### Added
- Initial release
- Core commands: init, discuss, plan, execute, verify, complete, status
- Context engineering principles
- Project structure (.gsd/ directory)
- Basic workflow documentation

---

## Migration Guide

### From 1.x to 2.0

1. No breaking changes to existing `.gsd/` structures
2. New features are opt-in (agent-architect, ml-dl integration)
3. Validation scripts require Python 3.8+
4. New reference documents can be added manually or re-init project
