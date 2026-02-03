# Technique Catalog — When to Apply What

Complete decision guide for selecting prompt engineering techniques.

---

## Quick Selection Matrix

| Technique | Best For | Complexity Cost |
|-----------|----------|-----------------|
| Role/Persona | Domain-specific tasks, expertise needed | Low |
| Be Clear & Direct | ALL prompts (baseline) | None |
| XML Tag Structure | Multi-section prompts, Claude-targeted | Low |
| Few-Shot Examples | Format-sensitive, classification, structured output | Medium |
| Chain of Thought (CoT) | Reasoning, math, logic, analysis | Low |
| Structured CoT | Complex analysis needing thinking/output separation | Medium |
| Tree of Thoughts | Problems requiring exploration of multiple paths | High |
| Self-Consistency | High-stakes accuracy (sample multiple + vote) | High (cost) |
| Reflexion | Iterative improvement, code generation | High |
| ReAct | Tasks needing tool use or fact-checking | High |
| Prompt Chaining | Multi-step workflows, content pipelines | Medium |
| Prefill Response | Format control, JSON output, character voice | Low |
| Self-Correction | High-stakes final output, review loops | Medium |
| Long Context Tips | 200K+ token inputs | Low |

---

## Technique Details

### 1. Role / Persona Definition

**When to use**: Almost always. Especially for domain-specific tasks.

**How**: Define in the system prompt. Be specific — "data scientist specializing in customer insight analysis for Fortune 500 companies" outperforms "data scientist."

**Impact**: Improves accuracy, domain vocabulary, depth of analysis, appropriate tone.

**Skip when**: Very simple, generic tasks with no domain context.

---

### 2. Be Clear and Direct

**When to use**: ALWAYS. This is the foundation.

**Rules**:
- Provide context: what the results are for, who the audience is
- Be specific: "output only code" vs "give me some code"
- Use numbered steps for multi-step instructions
- Think of Claude as "a brilliant but very new employee who needs explicit instructions"
- State both what TO do and what NOT to do

---

### 3. XML Tag Structuring

**When to use**: Any prompt with multiple sections, data inputs, or complex structure. Essential for Claude.

**Common tags**:
- `<instructions>` — main task instructions
- `<context>` — background information
- `<examples>` / `<example>` — few-shot demonstrations
- `<input>` / `<document>` — user-provided data
- `<output_format>` — desired output structure
- `<thinking>` — chain-of-thought workspace
- `<constraints>` — rules and limitations
- `<ideal_output>` — in examples, the target output

**Rules**:
- Be consistent with tag names
- Nest tags for hierarchy
- Reference tags by name in instructions: "Using the data in `<document>` tags..."
- No canonical "best" tags — use what makes semantic sense

---

### 4. Few-Shot Examples (Multishot Prompting)

**When to use**: Format-critical tasks, classification, when consistent output style matters.

**Rules**:
- Include 3-5 diverse, relevant examples
- Wrap in `<example>` tags with `<input>` and `<ideal_output>` subtags
- Make examples diverse: cover edge cases and different input types
- More examples = better for complex tasks
- Can have Claude generate additional examples from your seed set

**Skip when**: Simple tasks, creative tasks where variation is desired.

---

### 5. Chain of Thought (CoT)

**When to use**: Reasoning, math, logic, analysis, decision-making, complex questions.

**Variants**:

**Zero-Shot CoT**: Add "Think step by step" — simplest form. Improved math accuracy from 18% to 79%.

**Guided CoT**: Specify the thinking steps: "First, identify X. Then, analyze Y. Finally, determine Z."

**Structured CoT**: Use XML tags to separate thinking from answer:
```
Think through your approach in <thinking> tags, then provide your final answer in <answer> tags.
```

**Key insight**: "Without outputting its thought process, no thinking occurs!" Always have the model output its reasoning.

---

### 6. Tree of Thoughts (ToT)

**When to use**: Problems requiring exploration of multiple solution paths before committing.

**Simplified prompt version** (Hulbert 2023):
```
Imagine three different experts are answering this question. All experts write down one step of their thinking, then share it with the group. Then all experts go on to the next step. If any expert realizes they're wrong at any point then they leave. Continue until a solution is found.
```

**Full version**: Maintain k candidates (k=5), evaluate each branch, use BFS/DFS with backtracking.

**Skip when**: Simple tasks, time-sensitive outputs, tasks with clear solution paths.

---

### 7. Self-Consistency

**When to use**: High-stakes accuracy where cost is acceptable.

**How**: Generate 5-10 responses with temperature > 0, take the majority answer.

**Impact**: 1-24% improvement across benchmarks.

**Skip when**: Cost-sensitive, latency-sensitive, creative tasks.

---

### 8. Reflexion (Self-Reflection)

**When to use**: Iterative improvement tasks, code generation, complex analysis.

**Pattern**:
1. Generate initial output
2. Evaluate output against criteria
3. Generate verbal self-feedback
4. Regenerate with feedback incorporated
5. Repeat until satisfactory

**Skip when**: Simple tasks, tasks without clear evaluation criteria.

---

### 9. ReAct (Reasoning + Acting)

**When to use**: Tasks requiring external tool use, fact-checking, dynamic information retrieval.

**Pattern**: Interleave Thought → Action → Observation loops.

**Skip when**: Self-contained tasks, tasks with all information provided.

---

### 10. Prompt Chaining

**When to use**: Multi-step workflows, content pipelines, complex tasks with distinct phases.

**Patterns**:
- Content creation: Research → Outline → Draft → Edit → Format
- Data processing: Extract → Transform → Analyze → Visualize
- Decision-making: Gather info → List options → Analyze each → Recommend
- Verification: Generate → Review → Refine → Re-review

**Rules**:
- Each link gets full attention (better than cramming into one prompt)
- Use XML tags for handoffs between links
- Run independent subtasks in parallel
- Each subtask should have a single, clear objective

---

### 11. Prefill Response

**When to use**: Force specific output format, maintain character voice, start structured output.

**Examples**:
- Prefill `{` to force JSON output
- Prefill `[CHARACTER_NAME]:` for roleplay consistency
- Prefill `## Analysis\n` to start with a specific header

**Limitations**: NOT available with extended thinking mode. Cannot end with trailing whitespace.

---

### 12. Self-Correction Chain

**When to use**: High-stakes outputs, legal/medical/financial content, production prompts.

**Pattern**:
1. Generate initial response
2. Review: score for accuracy, completeness, clarity (A-F)
3. Identify specific weaknesses
4. Revise addressing each weakness
5. Final review to confirm improvements

---

### 13. Extended Thinking (Claude-Specific)

**When to use**: Complex STEM, constraint optimization, long analysis, deep reasoning.

**Rules**:
- Start with high-level instructions, NOT step-by-step
- "Think about this thoroughly" often outperforms detailed prescriptions
- Start with minimum 1024 token budget, increase incrementally
- Use `<thinking>` or `<scratchpad>` in few-shot examples
- Do NOT pass thinking output back to the model
- Ask Claude to verify work with test cases before finalizing

---

### 14. Long Context Tips

**When to use**: Prompts with 200K+ tokens of context.

**Rules**:
- Put long documents at the TOP of the prompt
- Put queries/instructions at the END (improves quality up to 30%)
- Wrap documents in `<document>` tags with `<source>` subtags
- Ground responses in quotes: "First, find relevant quotes, then answer"
- Use prompt caching for repeated large documents

---

## Decision Flowchart

```
Is this a simple, single-step task?
├── YES → Clear instructions + Output format + (Optional: Role)
└── NO → Continue...

Does it require reasoning/analysis?
├── YES → Add Chain of Thought
│   ├── Multiple valid approaches? → Tree of Thoughts
│   └── High-stakes accuracy? → Self-Consistency or Self-Correction
└── NO → Continue...

Does it need specific output format?
├── YES → Add Few-Shot Examples + Output Format Spec
│   └── For Claude: Add XML structuring
└── NO → Continue...

Does it have multiple distinct steps?
├── YES → Prompt Chaining
└── NO → Continue...

Does it need external info/tools?
├── YES → ReAct pattern
└── NO → Continue...

Does it need iterative improvement?
├── YES → Reflexion pattern
└── NO → Standard prompt with selected techniques
```
