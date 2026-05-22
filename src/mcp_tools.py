"""
mcp_tools.py — Tool definitions for the MCP server.
These are the functions that get exposed as MCP tools.
"""

from src.llm import get_client, chat
from src.memory import load_memory, save_memory
from src.rag import KnowledgeBase

# global references set by the server on startup
_kb: KnowledgeBase = None
_client = None
_system_prompt = ""


def init_mcp_tools(client, kb: KnowledgeBase, system_prompt: str):
    """Initialize module-level references so tools can access them."""
    global _kb, _client, _system_prompt
    _client = client
    _kb = kb
    _system_prompt = system_prompt


def ask_studymate(question: str) -> str:
    """Send a question to StudyMate and return the answer."""
    if not _client:
        return "Error: StudyMate not initialized."

    messages = [{"role": "system", "content": _system_prompt}]

    # if we have a knowledge base, add context
    if _kb and _kb.ready:
        chunks = _kb.retrieve(question, top_k=3)
        if chunks:
            context = _kb.format_context(chunks)
            messages.append({
                "role": "system",
                "content": f"Relevant notes for this question:\n\n{context}",
            })

    messages.append({"role": "user", "content": question})
    response = chat(_client, messages)
    if response and response.content:
        return response.content
    return "Sorry, I couldn't generate a response."


def add_to_knowledge_base(text: str, source: str = "user_added") -> str:
    """Add a new text chunk to the RAG knowledge base."""
    if not _kb or not _kb.ready:
        return "Knowledge base not available."
    success = _kb.add_chunk(text, source)
    if success:
        return f"Added new chunk from '{source}' to the knowledge base."
    return "Failed to add chunk."


def get_session_summary() -> str:
    """Return a summary of the current session memory."""
    history = load_memory()
    if not history:
        return "No conversation history yet."

    user_msgs = [m["content"] for m in history if m.get("role") == "user"]
    assistant_msgs = [m["content"] for m in history if m.get("role") == "assistant"]

    summary = f"Session has {len(user_msgs)} user messages and {len(assistant_msgs)} assistant responses.\n"
    summary += f"\nTopics discussed (based on user messages):\n"
    for i, msg in enumerate(user_msgs[-5:], 1):
        preview = msg[:80] + "..." if len(msg) > 80 else msg
        summary += f"  {i}. {preview}\n"

    return summary
