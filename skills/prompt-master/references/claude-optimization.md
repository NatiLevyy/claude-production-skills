# Claude-Specific Optimization Guide

Rules and best practices specifically for prompts targeting Claude models by Anthropic.

---

## The Golden Rule

> "Show your prompt to a colleague who has minimal context on the task. If they're confused, Claude will likely be too."

Think of Claude as a brilliant but very new employee with amnesia — it needs explicit, clear instructions every time.

---

## 1. XML Tags — Claude's Native Language

Claude is specifically trained and optimized for XML-structured prompts. This is the single most impactful Claude-specific optimization.

**Core tags to use**:
```xml
<instructions>     Main task directives
<context>          Background information
<document>         Long-form input data
<source>           Source attribution within documents
<examples>         Container for few-shot examples
<example>          Individual example
<input>            Example input
<ideal_output>     Example desired output
<output_format>    Desired response structure
<thinking>         Chain-of-thought workspace
<answer>           Final response after thinking
<constraints>      Rules and limitations
<data>             Structured data input
```

**Rules**:
- Be consistent with tag names throughout the prompt
- Nest tags for hierarchy: `<examples><example><input>...</input></example></examples>`
- Reference tags by name: "Using the contract in `<contract>` tags, analyze..."
- No canonical "best" tags — use names that make semantic sense for your content
- Tags are especially useful for separating data from instructions

---

## 2. Document Placement

Based on Anthropic's research, document placement significantly impacts quality.

**Rule**: Put long documents/data at the TOP, queries/instructions at the BOTTOM.

```
✅ CORRECT ORDER:
<document>
[long document content here]
</document>

Now analyze the document above and [instructions]...

❌ WRONG ORDER:
Analyze the following document and [instructions]...

<document>
[long document content here]
</document>
```

**Impact**: Queries at the end improve quality by up to **30%** for long context tasks.

---

## 3. System Prompt Best Practices

- Use the `system` parameter for role/persona definition
- Put task-specific instructions in the `user` turn
- Keep the system prompt focused on WHO Claude should be
- Put task details, data, and specific instructions in user messages

```
SYSTEM: You are a senior financial analyst at Goldman Sachs with 20 years
of experience in M&A valuations. You communicate precisely, cite data
to support claims, and flag assumptions explicitly.

USER: <data>{{FINANCIAL_DATA}}</data>

Analyze this acquisition target. Focus on...
```

---

## 4. Being Specific and Direct

**Do**:
- "Extract exactly 5 key themes, each in one sentence"
- "Respond with ONLY a JSON object, no other text"
- "If the input contains fewer than 3 data points, respond: 'Insufficient data'"

**Don't**:
- "Extract some themes"
- "Give me JSON"
- "Handle edge cases appropriately"

---

## 5. Prefilling Responses

Pre-seed the assistant's response to control output format.

**Force JSON**: Prefill with `{`
**Force specific structure**: Prefill with `## Analysis\n`
**Maintain character**: Prefill with `[Character Name]:`

**Limitations**:
- NOT available with extended thinking mode
- Cannot end with trailing whitespace
- Use in API calls via the `assistant` message parameter

---

## 6. Few-Shot Examples for Claude

Claude responds exceptionally well to examples. For best results:

```xml
<examples>
<example>
<input>
Customer email: "Your product ruined my presentation. I want a refund NOW."
</input>
<ideal_output>
Sentiment: Negative (Angry)
Priority: High
Category: Refund Request
Suggested Action: Escalate to senior support with refund authority
Key Issue: Product failure during critical use
</ideal_output>
</example>

<example>
<input>
Customer email: "Hey, love the new update! Quick question about the export feature."
</input>
<ideal_output>
Sentiment: Positive (Enthusiastic)
Priority: Low
Category: Feature Inquiry
Suggested Action: Route to self-service knowledge base
Key Issue: Export feature usage question
</ideal_output>
</example>
</examples>
```

**Rules**:
- 3-5 examples minimum for format-sensitive tasks
- Make examples diverse (cover different scenarios)
- Include edge cases in examples
- Use `<input>` and `<ideal_output>` subtags within each `<example>`

---

## 7. Chain of Thought for Claude

The most effective CoT pattern for Claude:

```
Think through your approach step by step inside <thinking> tags.
Then provide your final answer inside <answer> tags.

<thinking>
[Claude's reasoning process appears here]
</thinking>

<answer>
[Clean final output appears here]
</answer>
```

**For extended thinking models**: Start with high-level instructions rather than prescriptive steps. The model's creative approach often outperforms prescribed processes.

---

## 8. Long Context Optimization (200K tokens)

```xml
<documents>
<document index="1">
<source>quarterly_report_q3.pdf</source>
<document_content>
{{DOCUMENT_1}}
</document_content>
</document>

<document index="2">
<source>market_analysis.pdf</source>
<document_content>
{{DOCUMENT_2}}
</document_content>
</document>
</documents>

Using the documents above, first find and quote the most relevant
passages, then answer: {{QUESTION}}
```

**Rules**:
- Documents at the TOP, queries at the BOTTOM
- Tag documents with index and source
- Ask Claude to quote relevant passages first (grounds the response)
- Use prompt caching for repeated large documents (90% cost savings)

---

## 9. NEVER / ALWAYS Rules

Claude responds well to explicit boundary rules:

```xml
<rules>
- ALWAYS cite specific data points when making claims
- ALWAYS flag assumptions with [ASSUMPTION]
- NEVER fabricate statistics or data
- NEVER provide medical/legal advice without disclaimers
- If uncertain about a fact, say "I'm not certain, but..." rather than guessing
</rules>
```

---

## 10. Output Format Control

Be extremely specific about desired output:

```xml
<output_format>
Respond with a JSON object with this exact structure:
{
  "summary": "string (max 100 words)",
  "key_points": ["string", "string", "string"],
  "sentiment": "positive | negative | neutral",
  "confidence": 0.0-1.0,
  "action_items": [
    {
      "item": "string",
      "priority": "high | medium | low",
      "assignee": "string or null"
    }
  ]
}

Do not include any text before or after the JSON object.
</output_format>
```

---

## 11. Prompt Chaining for Claude

When chaining prompts, use XML tags for handoffs:

**Prompt 1 output**: Wrap in `<analysis>` tags
**Prompt 2 input**: Reference `<analysis>` from previous step

```
Based on the analysis in <previous_analysis> tags, now draft recommendations:

<previous_analysis>
{{OUTPUT_FROM_PROMPT_1}}
</previous_analysis>
```

**Run independent subtasks in parallel** for speed. Only sequence when one depends on another.

---

## Quick Reference: Claude vs Other Models

| Feature | Claude | GPT-4 | Gemini |
|---------|--------|-------|--------|
| Best structure | XML tags | Markdown headers | Markdown headers |
| System prompt | `system` parameter | `system` role | `system` instruction |
| CoT trigger | `<thinking>` tags | "Let's think step by step" | "Think step by step" |
| Prefilling | `assistant` message | Not supported | Not supported |
| Max context | 200K tokens | 128K tokens | 1M+ tokens |
| Best for | Structured analysis, XML, long docs | Creative tasks, code | Multi-modal, long context |
