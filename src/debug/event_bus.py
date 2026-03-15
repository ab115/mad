"""
event_bus.py — In-memory pub/sub event bus for the MAD Swarm Debug Console.

All graph nodes publish structured events here. The WebSocket endpoint
in gateway.py fans them out to connected browser clients in real time.
"""
import asyncio
import json
from datetime import datetime, timezone
from typing import Any


# Global in-memory queue — one per websocket connection subscriber
_subscribers: list[asyncio.Queue] = []


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def publish(event_type: str, data: dict[str, Any]) -> None:
    """
    Publish a structured event to all connected WebSocket clients.
    Safe to call from synchronous graph node code.

    Args:
        event_type: e.g. 'agent_start', 'tool_call', 'artifact_updated', 'interrupted'
        data: arbitrary dict with event-specific payload
    """
    event = {
        "type": event_type,
        "timestamp": now_iso(),
        **data,
    }
    payload = json.dumps(event)
    for q in list(_subscribers):
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass  # Drop to oldest subscriber if full — debug-only tool


async def subscribe() -> asyncio.Queue:
    """Register a new WebSocket subscriber and return its queue."""
    q: asyncio.Queue = asyncio.Queue(maxsize=500)
    _subscribers.append(q)
    return q


def unsubscribe(q: asyncio.Queue) -> None:
    """Remove a WebSocket subscriber when the connection closes."""
    try:
        _subscribers.remove(q)
    except ValueError:
        pass


def subscriber_count() -> int:
    return len(_subscribers)
