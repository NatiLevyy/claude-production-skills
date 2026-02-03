# Prompt Frameworks — Templates and When to Use Each

---

## Framework Selection Guide

| Framework | Best For | Complexity | Claude-Optimized |
|-----------|----------|------------|------------------|
| XML-First | Claude prompts, structured tasks, API usage | Medium | YES (native) |
| CO-STAR | Communication-focused tasks, content creation | Low | Adaptable |
| RISEN | Process-oriented tasks, step-by-step workflows | Low | Adaptable |
| Mega-Prompt | Complex production prompts, exhaustive coverage | High | Adaptable |
| Anthropic Meta-Prompt | Generating new prompts (meta-level) | Medium | YES (native) |

---

## 1. XML-First Framework (Claude-Native)

The gold standard for Claude prompts. Based on Anthropic's official best practices.

```xml
<system>
You are [ROLE] with expertise in [DOMAIN].

<instructions>
Your task is to [PRIMARY TASK].

Follow these steps:
1. [Step 1]
2. [Step 2]
3. [Step 3]
</instructions>

<rules>
- ALWAYS [required behavior]
- NEVER [prohibited behavior]
- [Additional constraints]
</rules>

<output_format>
Structure your response as:
[Format specification]
</output_format>

<examples>
<example>
<input>[Sample input]</input>
<ideal_output>[Sample output]</ideal_output>
</example>

<example>
<input>[Sample input 2]</input>
<ideal_output>[Sample output 2]</ideal_output>
</example>
</examples>
</system>

<context>
{{CONTEXT_DATA}}
</context>

Before responding, think through your approach inside <thinking> tags, then provide your final response.
```

**When to use**: Default for all Claude-targeted prompts. Especially for:
- API integrations
- System prompts
- Tasks with structured input/output
- Multi-section prompts with data

---

## 2. CO-STAR Framework

Best for communication-focused tasks where tone and audience matter.

```
# CONTEXT
[Background information relevant to the task. What situation is this for?]

# OBJECTIVE
[What the AI should do. Be specific about the goal and success criteria.]

# STYLE
[Writing style: formal, casual, technical, creative, journalistic, academic. Reference specific authors or publications if helpful.]

# TONE
[Emotional quality: professional, friendly, authoritative, empathetic, urgent, witty, serious.]

# AUDIENCE
[Who reads the output? Their expertise level, relationship, what they care about.]

# RESPONSE FORMAT
[Structure: bullet points, paragraphs, table, JSON, code, step-by-step. Include length constraints.]
```

**When to use**:
- Blog posts, emails, marketing copy
- Content where tone and audience are critical
- Client-facing communications
- Creative writing with specific voice

**Claude adaptation**: Wrap each section in XML tags for better parsing:
```xml
<context>[...]</context>
<objective>[...]</objective>
<style>[...]</style>
<tone>[...]</tone>
<audience>[...]</audience>
<response_format>[...]</response_format>
```

---

## 3. RISEN Framework

Best for process-oriented tasks with clear workflows.

```
# ROLE
[Who the AI should be. What expertise, experience, and perspective it brings.]

# INSTRUCTIONS
[Step-by-step directions. Number each step. Be explicit about actions.]

# STEPS
[Sequential breakdown of the process. First → Second → Third.]

# END GOAL
[The desired outcome. What does success look like? What's the final deliverable?]

# NARROWING (Constraints)
[Boundaries: what NOT to do. Limitations, rules, guardrails, scope restrictions.]
```

**When to use**:
- Data processing workflows
- Analysis tasks with clear steps
- Code generation with specific requirements
- Any task where the process matters as much as the output

---

## 4. Mega-Prompt Framework

Exhaustive coverage for complex production prompts.

```
# MISSION
You are [ROLE] with expertise in [DOMAIN]. Your mission is to [PRIMARY OBJECTIVE].

# CONTEXT
[Detailed background information]
[Relevant domain knowledge]
[Current situation or scenario]

# RULES
1. [Rule 1 — hard constraint]
2. [Rule 2 — hard constraint]
3. [Rule 3 — behavioral guideline]
4. NEVER [anti-pattern to avoid]
5. ALWAYS [required behavior]

# INSTRUCTIONS
Follow these steps precisely:
1. [Step 1]
2. [Step 2]
3. [Step 3]

# EXPECTED INPUT
You will receive: [description of what the user will provide]
Format: [expected input format]

# OUTPUT FORMAT
Structure your response as follows:
[Detailed output specification with section headers, length constraints, format requirements]

# EXAMPLES
<example>
Input: [sample input]
Output: [sample output]
</example>

<example>
Input: [sample input 2]
Output: [sample output 2]
</example>

# EDGE CASES
- If [condition], then [action]
- If [condition], then [action]
- If input is unclear, [fallback behavior]

# QUALITY CRITERIA
Your output will be evaluated on:
- [Criterion 1]
- [Criterion 2]
- [Criterion 3]
```

**When to use**:
- Production system prompts
- Complex multi-dimensional tasks
- Prompts that will be used thousands of times
- When you need exhaustive coverage and guardrails

---

## 5. Anthropic Meta-Prompt (For Generating Prompts)

Based on Anthropic's official prompt generator from the Claude Console.

```
Today you will be writing instructions to an eager, helpful, but inexperienced and easily confused assistant.

<requirements>
{{TASK_DESCRIPTION}}
</requirements>

Based on the requirements, write instructions that this assistant can follow to successfully complete the task.

In your instructions, you should:

<tips>
- Be extremely clear and explicit in your instructions
- Assume the assistant has no prior context or knowledge about the task
- Break down complex tasks into simple, numbered steps
- If the task involves multiple steps, number them clearly
- Specify the role or persona the assistant should adopt
- Include edge cases and how to handle them
- Avoid ambiguity — be precise about what "good" looks like
- If the task requires the assistant to use provided information, wrap that information in descriptive XML tags like <document>, <data>, or <source_material>
- Always include {{VARIABLE}} placeholders for dynamic content
</tips>

Write a well-structured prompt for this task. The prompt should be comprehensive, clear, and optimized for Claude. Use XML tags for structure. Include examples if helpful. Output the prompt inside <prompt> tags.
```

**When to use**: When building prompts programmatically or needing a baseline starting point.

---

## 6. Phased Reasoning Framework

For complex analytical tasks requiring systematic thinking.

```
You are tasked with [TASK].

Before providing your response, you MUST complete these reasoning phases:

<phase1_understanding>
Restate the task in your own words. Identify key requirements, constraints, and success criteria. Note any ambiguities.
</phase1_understanding>

<phase2_planning>
Outline your approach. What steps will you take? What knowledge domains are relevant? What are potential pitfalls?
</phase2_planning>

<phase3_execution>
Execute your plan step by step, showing your work.
</phase3_execution>

<phase4_verification>
Review your output against the original requirements. Check for errors, omissions, or misalignments. Make corrections.
</phase4_verification>

<final_output>
Present your polished final answer here.
</final_output>
```

**When to use**: Complex analysis, research synthesis, strategic planning, any task where systematic reasoning improves quality.

---

## Combining Frameworks

For the best results, combine elements from multiple frameworks:

**Simple task**: XML-First structure + Clear instructions + Output format
**Content creation**: CO-STAR (audience/tone) + XML tags + Examples
**Complex workflow**: RISEN (process) + Mega-Prompt (guardrails) + CoT
**Production system**: Mega-Prompt (exhaustive) + XML-First (Claude-native) + Self-Correction
**Analysis task**: Phased Reasoning + Role definition + XML structuring
