# Ralph Command Center Bridge — Integration Template

Python module for connecting Claude Agent SDK pipelines to the Ralph Command Center dashboard.
This bridge registers agents, tracks tasks, and streams events in real-time.

## Table of Contents

- [Overview](#overview)
- [ralph_bridge.py — Full Module](#ralph_bridgepy--full-module)
- [Wiring Into Pipeline](#wiring-into-pipeline)
- [Environment Variables](#environment-variables)
- [Event Type Mapping](#event-type-mapping)
- [Setup Instructions](#setup-instructions)

---

## Overview

The bridge connects Claude Agent SDK pipelines to Ralph Command Center via HTTP:

```
Agent Pipeline (Python)
  ├── Agent 1 starts   → POST /agents/register + POST /events (PostToolUse)
  ├── Agent 1 step     → POST /events (PostToolUse)
  ├── Agent 1 complete → POST /events (AgentComplete)
  ├── Agent 2 starts   → POST /events (PostToolUse)
  └── Pipeline finish  → POST /events (Stop) + POST /agents/status
                                  ↓
                      Ralph Command Center Dashboard
                      (http://localhost:5174)
```

---

## ralph_bridge.py — Full Module

Place this file at `<project>/ralph_bridge.py`:

```python
"""
Ralph Command Center Bridge for Claude Agent SDK
Sends real-time events, agent registrations, and task tracking
to the Ralph Command Center dashboard.
"""

import os
import uuid
import threading
from datetime import datetime
from typing import Optional, Dict, Any, List

import requests


class RalphBridge:
    """Bridge between Claude Agent SDK and Ralph Command Center dashboard."""

    def __init__(
        self,
        project_name: str,
        api_key: Optional[str] = None,
        base_url: str = "http://localhost:3001",
    ):
        self.project_name = project_name
        self.api_key = api_key or os.getenv("RALPH_API_KEY", "")
        self.base_url = base_url
        self.session_id = uuid.uuid4().hex[:16]
        self._task_map: Dict[str, int] = {}
        self._agent_ids: Dict[str, str] = {}
        self._enabled = bool(self.api_key)

        if not self._enabled:
            print("[RalphBridge] No RALPH_API_KEY found — dashboard disabled.")
        else:
            print(f"[RalphBridge] Connected | session={self.session_id}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "X-API-Key": self.api_key,
        }

    def _sanitize_id(self, text: str) -> str:
        """Create a valid ID from text (alphanumeric + hyphens only)."""
        return "".join(c if c.isalnum() or c == "-" else "-" for c in text.lower())[:50]

    def _post(self, path: str, data: Dict[str, Any]) -> Optional[Dict]:
        """Non-blocking HTTP POST to Ralph Command Center."""
        if not self._enabled:
            return None

        def _send():
            try:
                resp = requests.post(
                    f"{self.base_url}{path}",
                    json=data,
                    headers=self._headers(),
                    timeout=5,
                )
                if not resp.ok:
                    print(f"[RalphBridge] {path} failed: {resp.status_code}")
            except requests.exceptions.ConnectionError:
                pass  # Dashboard not running — silent
            except Exception as e:
                print(f"[RalphBridge] Error: {e}")

        thread = threading.Thread(target=_send, daemon=True)
        thread.start()

    # ------------------------------------------------------------------
    # Agent Registration
    # ------------------------------------------------------------------

    def register_agent(self, name: str, goal: str = "", agent_type: str = "worker") -> str:
        """Register an agent with the dashboard. Returns agent_id."""
        agent_id = self._sanitize_id(name)
        self._agent_ids[name] = agent_id

        self._post("/agents/register", {
            "agent_id": agent_id,
            "name": name,
            "type": agent_type,
            "project": self.project_name,
            "status": "idle",
            "capabilities": {"goal": goal},
        })
        return agent_id

    def register_agents(self, agent_definitions: Dict[str, Dict]) -> None:
        """Register all agents from a definitions dictionary."""
        for name, config in agent_definitions.items():
            goal = config.get("goal", "")
            agent_type = config.get("type", "worker")
            self.register_agent(name, goal, agent_type)

    # ------------------------------------------------------------------
    # Task Tracking
    # ------------------------------------------------------------------

    def create_task(
        self,
        title: str,
        agent_name: str,
        description: str = "",
        priority: str = "medium",
    ) -> Optional[int]:
        """Create a task in Ralph Command Center. Returns task_id."""
        agent_id = self._agent_ids.get(agent_name, self._sanitize_id(agent_name))

        if not self._enabled:
            return None

        try:
            resp = requests.post(
                f"{self.base_url}/tasks",
                json={
                    "title": title[:200],
                    "description": description[:1000],
                    "agent_id": agent_id,
                    "task_type": "agent_sdk_task",
                    "priority": priority,
                    "session_id": self.session_id,
                    "context": {"project": self.project_name},
                },
                headers=self._headers(),
                timeout=5,
            )
            if resp.ok:
                task_id = resp.json().get("taskId")
                if task_id:
                    self._task_map[title[:200]] = task_id
                return task_id
        except Exception:
            pass
        return None

    def start_task(self, title: str) -> None:
        """Mark a task as started in the dashboard."""
        task_id = self._task_map.get(title[:200])
        if task_id:
            self._post(f"/tasks/{task_id}/start", {
                "sessionId": self.session_id,
            })

    def complete_task(self, title: str, result: str = "") -> None:
        """Mark a task as completed in the dashboard."""
        task_id = self._task_map.get(title[:200])
        if task_id:
            self._post(f"/tasks/{task_id}/complete", {
                "result": {"output": result[:1000]},
            })

    # ------------------------------------------------------------------
    # Event Sending
    # ------------------------------------------------------------------

    def send_event(
        self,
        event_type: str,
        summary: str = "",
        payload: Optional[Dict] = None,
    ) -> None:
        """Send an event to the Ralph Command Center dashboard."""
        self._post("/events", {
            "app": self._sanitize_id(self.project_name),
            "session_id": self.session_id,
            "event_type": event_type,
            "payload": payload or {},
            "summary": summary[:500] if summary else "",
            "timestamp": datetime.utcnow().isoformat() + "Z",
        })

    def agent_started(self, name: str, task_desc: str = "") -> None:
        """Notify dashboard that an agent started working."""
        agent_id = self._agent_ids.get(name, self._sanitize_id(name))

        self._post("/agents/status", {
            "agent_id": agent_id,
            "status": "active",
        })

        self.send_event(
            "PostToolUse",
            summary=f"{name} started: {task_desc[:100]}",
            payload={"agent": name, "action": "task_start", "task": task_desc[:200]},
        )

    def agent_completed(self, name: str, task_desc: str = "", output: str = "") -> None:
        """Notify dashboard that an agent completed a task."""
        agent_id = self._agent_ids.get(name, self._sanitize_id(name))

        self._post("/agents/status", {
            "agent_id": agent_id,
            "status": "idle",
        })

        self.send_event(
            "AgentComplete",
            summary=f"{name} completed: {task_desc[:80]}",
            payload={
                "agent": name,
                "action": "task_complete",
                "output_preview": output[:300],
            },
        )

    def pipeline_started(self) -> None:
        """Notify dashboard that a pipeline run has started."""
        self.send_event(
            "UserPromptSubmit",
            summary=f"Pipeline '{self.project_name}' started",
            payload={"pipeline": self.project_name, "agents": list(self._agent_ids.keys())},
        )

    def pipeline_completed(self, final_output: str = "") -> None:
        """Notify dashboard that the pipeline run is complete."""
        self.send_event(
            "Stop",
            summary=f"Pipeline '{self.project_name}' completed",
            payload={"pipeline": self.project_name, "output_preview": final_output[:300]},
        )

        # Mark all agents idle
        for name, agent_id in self._agent_ids.items():
            self._post("/agents/status", {
                "agent_id": agent_id,
                "status": "idle",
            })

    def send_metrics(self, metrics_type: str, data: Dict[str, Any]) -> None:
        """Send metrics to the dashboard (token usage, timing, etc.)."""
        self._post("/metrics", {
            "type": metrics_type,
            "data": data,
            "project": self.project_name,
            "session_id": self.session_id,
        })
```

---

## Wiring Into Pipeline

### Sequential pipeline with bridge:

```python
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions
from ralph_bridge import RalphBridge

# Agent definitions
AGENTS = {
    "researcher": {
        "system_prompt": "You are a Senior Market Researcher...",
        "task_template": "Research this topic: {topic}",
        "tools": ["WebSearch", "WebFetch"],
        "goal": "Gather comprehensive data",
    },
    "writer": {
        "system_prompt": "You are a Professional Content Writer...",
        "task_template": "Write content based on:\n\n{researcher_output}",
        "tools": ["Read", "Write"],
        "goal": "Create compelling content",
    },
}

async def run_pipeline(topic: str):
    # Initialize bridge
    bridge = RalphBridge(project_name="my-agent-system")
    bridge.register_agents(AGENTS)
    bridge.pipeline_started()

    state = {"topic": topic}

    for agent_name, config in AGENTS.items():
        bridge.agent_started(agent_name, config["task_template"][:100])

        prompt = config["task_template"].format(**state)
        async for msg in query(
            prompt=prompt,
            options=ClaudeAgentOptions(
                system_prompt=config["system_prompt"],
                allowed_tools=config.get("tools", [])
            )
        ):
            if hasattr(msg, "result"):
                state[f"{agent_name}_output"] = msg.result
                bridge.agent_completed(agent_name, config["task_template"][:100], msg.result[:300])

    bridge.pipeline_completed(state.get("writer_output", "")[:500])
    return state

asyncio.run(run_pipeline("AI Agents"))
```

---

## Environment Variables

Add to `.env`:

```bash
# Ralph Command Center Integration
RALPH_API_KEY=your-ralph-api-key
RALPH_URL=http://localhost:3001

# How to get RALPH_API_KEY:
# 1. Open Ralph Command Center: http://localhost:5174
# 2. Go to Setup tab
# 3. Generate an API key
# 4. Copy it here
```

---

## Event Type Mapping

How pipeline events map to Ralph Command Center event types:

| Pipeline Event | Ralph Event Type | When |
|---------------|-----------------|------|
| Pipeline starts | `UserPromptSubmit` | `pipeline_started()` called |
| Agent starts task | `PostToolUse` | Agent begins query() |
| Agent reasoning step | `PostToolUse` | Mid-execution update |
| Agent completes task | `AgentComplete` | Agent query() finished |
| Pipeline finishes | `Stop` | All agents done |
| Error occurs | `Notification` | Exception caught |

---

## Setup Instructions

### Prerequisites

1. Ralph Command Center running (`npm start` in `dashboard/apps/server`)
2. Dashboard open at `http://localhost:5174`
3. API key generated from the Setup tab

### Step-by-step

```bash
# 1. Install requests (if not already)
pip install requests

# 2. Copy ralph_bridge.py to your project
cp ralph_bridge.py my_agent/ralph_bridge.py

# 3. Add RALPH_API_KEY to .env
echo "RALPH_API_KEY=your-key-here" >> .env

# 4. Wire bridge into your pipeline (see examples above)

# 5. Run the pipeline — events appear in dashboard automatically
python main.py
```

### What You'll See in the Dashboard

- **Dashboard tab**: Real-time event stream showing agent activities
- **Tasks tab**: Kanban board with each task's status
- **Agents tab**: Registered agents with active/idle status
- **Analytics tab**: Charts showing timing, success rates
