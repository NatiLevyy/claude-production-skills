"""
Research Agent System - Main Orchestrator
Built with agent-architect skill
"""

import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional

# Claude SDK imports
try:
    from anthropic import Anthropic
except ImportError:
    print("Please install: pip install anthropic")
    exit(1)


def load_prompt(name: str) -> str:
    """Load system prompt from file."""
    prompt_path = Path(__file__).parent / "prompts" / f"{name}_system.md"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8")
    return f"You are a {name} agent."


class ResearchOrchestrator:
    """Main orchestrator that coordinates research agents."""

    def __init__(self):
        self.client = Anthropic()
        self.system_prompt = load_prompt("orchestrator")

    def research(self, query: str) -> str:
        """Execute a research query through the agent system."""
        print(f"\n📚 Starting research: {query}\n")

        # Step 1: Analyze and plan
        print("🔍 Analyzing query...")
        topics = self._identify_topics(query)

        # Step 2: Research each topic
        print(f"📖 Researching {len(topics)} topics...")
        findings = []
        for topic in topics:
            print(f"  - Researching: {topic}")
            finding = self._research_topic(topic)
            findings.append(finding)

        # Step 3: Synthesize
        print("✍️ Synthesizing findings...")
        report = self._synthesize(query, findings)

        # Step 4: Save output
        output_path = self._save_report(query, report)
        print(f"\n✅ Report saved to: {output_path}\n")

        return report

    def _identify_topics(self, query: str) -> list:
        """Break query into research topics."""
        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            system="You are a research planner. Break the query into 2-4 specific research topics. Return only the topics, one per line.",
            messages=[{"role": "user", "content": f"Query: {query}"}]
        )
        topics = response.content[0].text.strip().split("\n")
        return [t.strip("- ").strip() for t in topics if t.strip()]

    def _research_topic(self, topic: str) -> dict:
        """Research a single topic using the researcher agent."""
        researcher_prompt = load_prompt("researcher")

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            system=researcher_prompt,
            messages=[{"role": "user", "content": f"Research this topic and find relevant information: {topic}"}]
        )

        return {
            "topic": topic,
            "findings": response.content[0].text
        }

    def _synthesize(self, query: str, findings: list) -> str:
        """Synthesize findings into a coherent report."""
        writer_prompt = load_prompt("writer")

        findings_text = "\n\n".join([
            f"## {f['topic']}\n{f['findings']}"
            for f in findings
        ])

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=3000,
            system=writer_prompt,
            messages=[{
                "role": "user",
                "content": f"Original Query: {query}\n\nResearch Findings:\n{findings_text}\n\nPlease synthesize into a comprehensive report."
            }]
        )

        return response.content[0].text

    def _save_report(self, query: str, report: str) -> Path:
        """Save the report to a file."""
        output_dir = Path(__file__).parent / "output"
        output_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = "".join(c if c.isalnum() else "_" for c in query[:30])
        filename = f"research_{safe_query}_{timestamp}.md"

        output_path = output_dir / filename
        output_path.write_text(report, encoding="utf-8")

        return output_path


def main():
    """Main entry point."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python main.py \"Your research query\"")
        print("Example: python main.py \"What are the latest advances in quantum computing?\"")
        return

    query = " ".join(sys.argv[1:])

    orchestrator = ResearchOrchestrator()
    report = orchestrator.research(query)

    print("\n" + "="*60)
    print("RESEARCH REPORT")
    print("="*60)
    print(report)


if __name__ == "__main__":
    main()
