"""
mcp_server.py — MCP Server for StudyMate
Exposes StudyMate functionality as MCP tools that any MCP client can connect to.

Run with: python mcp_server.py
"""

import asyncio
import sys
import os

# add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from src.llm import get_client, chat
from src.memory import load_memory, save_memory
from src.rag import load_documents, chunk_documents, KnowledgeBase

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are StudyMate, a focused AI study assistant. Answer questions clearly, use step-by-step reasoning for complex topics, and cite sources from study notes when available."""

# initialize components
client = get_client()
kb = KnowledgeBase()

# try to load docs from a notes/ directory if it exists
if os.path.exists("notes"):
    docs = load_documents("notes")
    if docs:
        chunks = chunk_documents(docs)
        kb.build(chunks)

# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

app = Server("studymate-mcp")


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available MCP tools."""
    return [
        Tool(
            name="ask_studymate",
            description="Ask StudyMate a study question and get an answer. If study notes are loaded, the answer will be grounded in those notes.",
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The study question to ask",
                    }
                },
                "required": ["question"],
            },
        ),
        Tool(
            name="add_to_knowledge_base",
            description="Add new text to StudyMate's knowledge base so it can reference it in future answers.",
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text content to add",
                    },
                    "source": {
                        "type": "string",
                        "description": "A label for where this text came from",
                    },
                },
                "required": ["text", "source"],
            },
        ),
        Tool(
            name="get_session_summary",
            description="Get a summary of the current StudyMate conversation history.",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Execute an MCP tool call."""

    if name == "ask_studymate":
        question = arguments.get("question", "")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # RAG context
        if kb.ready:
            chunks = kb.retrieve(question, top_k=3)
            if chunks:
                context = kb.format_context(chunks)
                messages.append({
                    "role": "system",
                    "content": f"Relevant notes:\n\n{context}",
                })

        messages.append({"role": "user", "content": question})
        response = chat(client, messages)
        answer = response.content if response and response.content else "Could not generate a response."
        return [TextContent(type="text", text=answer)]

    elif name == "add_to_knowledge_base":
        text = arguments.get("text", "")
        source = arguments.get("source", "mcp_client")
        if not kb.ready:
            return [TextContent(type="text", text="Knowledge base not initialized. Start StudyMate with --docs first.")]
        success = kb.add_chunk(text, source)
        msg = f"Added to knowledge base from '{source}'." if success else "Failed to add."
        return [TextContent(type="text", text=msg)]

    elif name == "get_session_summary":
        history = load_memory()
        if not history:
            return [TextContent(type="text", text="No conversation history.")]
        user_msgs = [m["content"] for m in history if m.get("role") == "user"]
        summary = f"Session: {len(user_msgs)} questions asked.\n"
        for i, msg in enumerate(user_msgs[-5:], 1):
            preview = msg[:80] + "..." if len(msg) > 80 else msg
            summary += f"  {i}. {preview}\n"
        return [TextContent(type="text", text=summary)]

    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def run():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream)


if __name__ == "__main__":
    print("🔌  StudyMate MCP Server starting...")
    asyncio.run(run())
