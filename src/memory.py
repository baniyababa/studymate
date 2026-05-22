"""
memory.py — Short-term and long-term memory management.
Short-term: full conversation history passed with each API call.
Long-term: conversation saved to memory.json, loaded on startup.
"""

import json
import os

MEMORY_FILE = "memory.json"


def load_memory() -> list:
    """Load conversation history from disk. Returns empty list if no file."""
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, IOError):
            pass
    return []


def save_memory(messages: list):
    """Save conversation history to disk. Filters out system messages."""
    # only save user and assistant messages, not system prompts
    saveable = [m for m in messages if m.get("role") in ("user", "assistant")]
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(saveable, f, indent=2, ensure_ascii=False)


def clear_memory() -> list:
    """Wipe memory file and return empty history."""
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)
    return []
