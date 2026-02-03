# SVG Logo Designer

> Create professional SVG logos from descriptions and design specifications

[![Version](https://img.shields.io/badge/version-1.0.0-blue)]()
[![Output](https://img.shields.io/badge/output-SVG-green)]()

## Overview

This skill creates professional, scalable vector graphic (SVG) logos from design specifications. Generates multiple logo variations with different layouts, styles, and concepts.

## Features

- **7-Phase Design Workflow**: From requirements to final delivery
- **Multiple Logo Types**: Wordmark, Lettermark, Pictorial, Abstract, Combination, Emblem
- **Layout Variations**: Horizontal, Vertical, Square, Icon-only, Text-only
- **Color Variations**: Full color, Monochrome, Reversed
- **Production Output**: 30-75 SVG files per project
- **Export Ready**: PNG export instructions included

## Quick Start

```bash
# Full professional brief
/svg-logo-designer "Create a logo for TechFlow, a SaaS startup"

# Quick design
"I need a minimalist logo for my coffee shop called Bean & Brew"
```

## The 7 Phases

### Phase 1: Requirements Gathering
- Brand information (name, industry, audience)
- Design preferences (logo type, style)
- Technical requirements (sizes, applications)

### Phase 2: Concept Development
- Multiple concepts based on requirements
- Different design directions
- Rationale for each concept

### Phase 3: Layout Variations
- Horizontal (headers, business cards)
- Vertical (social media, apps)
- Square (favicon, app icon)
- Icon only (small sizes)
- Text only (wordmark)

### Phase 4: SVG Generation
- Clean, semantic code
- Scalable design
- Color management
- Accessibility

### Phase 5: Presentation
- Organized markdown
- Design thinking explanation
- Color variations

### Phase 6: File Generation
- Naming conventions
- File organization

### Phase 7: Usage Guidelines
- Clear space rules
- Minimum sizes
- Color usage
- Incorrect usage warnings

## Logo Types

| Type | Description | Best For |
|------|-------------|----------|
| **Wordmark** | Text-based | Unique company names |
| **Lettermark** | Initials | Long company names |
| **Pictorial** | Icon/symbol | Strong visual identity |
| **Abstract** | Geometric form | Tech/modern brands |
| **Combination** | Icon + text | Versatility |
| **Emblem** | Text inside symbol | Traditional feel |

## Color Psychology

| Color | Association |
|-------|-------------|
| Blue | Trust, professionalism |
| Green | Growth, health |
| Red | Energy, passion |
| Purple | Creativity, luxury |
| Orange | Friendly, energetic |
| Black | Sophisticated, luxury |

## Output Structure

```
logo-output/
├── concepts/
│   ├── concept-1/
│   │   ├── horizontal.svg
│   │   ├── vertical.svg
│   │   ├── square.svg
│   │   └── icon.svg
│   └── concept-2/
│       └── ...
├── color-variations/
│   ├── full-color/
│   ├── monochrome-dark/
│   ├── monochrome-light/
│   └── reversed/
└── USAGE-GUIDELINES.md
```

## Documentation

- [SKILL.md](SKILL.md) - Complete workflow
- [references/logo-best-practices.md](references/logo-best-practices.md) - Quick commands and tips

## Requirements

- Claude Code CLI

## License

MIT
