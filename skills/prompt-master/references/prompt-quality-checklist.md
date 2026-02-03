# Prompt Quality Evaluation Checklist

Use this rubric to score and improve any prompt. Score each criterion 1-10.

---

## The 10-Point Quality Rubric

### 1. CLARITY (1-10)
Are instructions unambiguous? Could a smart person with no context follow them?

| Score | Description |
|-------|-------------|
| 1-3 | Vague, multiple interpretations possible |
| 4-6 | Mostly clear but some ambiguous sections |
| 7-8 | Clear instructions, minor improvements possible |
| 9-10 | Crystal clear, no room for misinterpretation |

**Fix**: Replace vague language with specific directives. "Analyze this well" → "Identify 3 key trends, explain their business impact, and recommend one action per trend."

---

### 2. SPECIFICITY (1-10)
Are requirements detailed enough to produce consistent results?

| Score | Description |
|-------|-------------|
| 1-3 | Generic, could produce wildly different outputs |
| 4-6 | Some specifics but key details missing |
| 7-8 | Well-specified with minor gaps |
| 9-10 | Exhaustively specified, outputs will be consistent |

**Fix**: Add numbers (word counts, item counts), name exact formats, specify what "good" looks like.

---

### 3. STRUCTURE (1-10)
Is the prompt well-organized with logical flow?

| Score | Description |
|-------|-------------|
| 1-3 | Wall of text, no organization |
| 4-6 | Some structure but inconsistent |
| 7-8 | Well-organized with clear sections |
| 9-10 | Expertly structured with XML tags, headers, numbered steps |

**Fix**: Add XML tags for Claude, use headers and numbered lists, group related instructions.

---

### 4. EXAMPLES (1-10)
Are good examples included when they would help?

| Score | Description |
|-------|-------------|
| 1-3 | No examples where they're clearly needed |
| 4-6 | 1-2 basic examples, not diverse enough |
| 7-8 | 3+ diverse examples covering main scenarios |
| 9-10 | 3-5 examples with edge cases, wrapped in proper tags |

**Fix**: Add `<example>` tags with `<input>` and `<ideal_output>`. Cover at least one edge case.

**Note**: Score 10 for tasks that genuinely don't need examples (very simple, creative, or exploratory tasks).

---

### 5. CONSTRAINTS (1-10)
Are boundaries clearly defined?

| Score | Description |
|-------|-------------|
| 1-3 | No constraints, free-form output |
| 4-6 | Some constraints but incomplete |
| 7-8 | Clear constraints covering main scenarios |
| 9-10 | NEVER/ALWAYS rules, edge case handling, scope limits |

**Fix**: Add explicit NEVER/ALWAYS rules. Specify what to do when uncertain. Define scope boundaries.

---

### 6. OUTPUT FORMAT (1-10)
Is the desired output clearly specified?

| Score | Description |
|-------|-------------|
| 1-3 | No format specification |
| 4-6 | General format mentioned but not detailed |
| 7-8 | Clear format with structure defined |
| 9-10 | Exact schema, headers, length, structure — with example |

**Fix**: Show the exact output structure. For JSON, provide the schema. For text, specify headers and sections.

---

### 7. EDGE CASES (1-10)
Are unusual situations handled?

| Score | Description |
|-------|-------------|
| 1-3 | No edge case handling |
| 4-6 | Handles obvious cases only |
| 7-8 | Covers most common edge cases |
| 9-10 | Comprehensive: ambiguous input, missing data, conflicting info, empty input |

**Fix**: Add "If [condition], then [action]" rules. Consider: empty input, ambiguous input, conflicting data, extremely long/short input.

---

### 8. ROLE DEFINITION (1-10)
Is the AI persona clear and appropriate?

| Score | Description |
|-------|-------------|
| 1-3 | No role defined |
| 4-6 | Generic role ("you are helpful") |
| 7-8 | Specific role with relevant expertise |
| 9-10 | Detailed persona with domain, experience level, communication style |

**Fix**: Be specific: "Senior data engineer at a fintech startup with 10 years of experience in real-time streaming systems" > "data engineer."

---

### 9. REASONING (1-10)
Is appropriate thinking/reasoning encouraged?

| Score | Description |
|-------|-------------|
| 1-3 | No reasoning guidance for a task that needs it |
| 4-6 | Basic "think carefully" without structure |
| 7-8 | Structured CoT with thinking/answer separation |
| 9-10 | Appropriate reasoning technique matched to task complexity |

**Fix**: Add `<thinking>` tags. For complex tasks, add phased reasoning. Match the technique to the task type.

**Note**: Score 10 for simple tasks that don't need explicit reasoning guidance.

---

### 10. COMPLETENESS (1-10)
Does it cover all aspects of the task?

| Score | Description |
|-------|-------------|
| 1-3 | Missing major components |
| 4-6 | Covers main task but misses supporting elements |
| 7-8 | Comprehensive with minor gaps |
| 9-10 | Complete: role, instructions, format, examples, constraints, edge cases |

**Fix**: Cross-reference against the framework checklist. Ensure every section is addressed.

---

## Scoring Guide

| Total Score | Rating | Action |
|-------------|--------|--------|
| 90-100 | Excellent | Production-ready |
| 75-89 | Good | Minor refinements suggested |
| 60-74 | Adequate | Several areas need improvement |
| 40-59 | Needs Work | Significant revision required |
| Below 40 | Poor | Rebuild from scratch |

---

## Quick Self-Check Before Delivery

Before delivering any prompt, verify:

- [ ] Would a smart person with no context understand what to do?
- [ ] Is the output format explicitly defined?
- [ ] Are there examples (if the task benefits from them)?
- [ ] Are NEVER/ALWAYS rules included for critical behaviors?
- [ ] Are `{{PLACEHOLDER}}` variables clearly marked for dynamic content?
- [ ] For Claude: Are XML tags used for structure?
- [ ] For Claude: Are documents placed BEFORE instructions?
- [ ] Is the role specific enough for the domain?
- [ ] Are edge cases handled?
- [ ] Would this produce consistent results across multiple runs?
