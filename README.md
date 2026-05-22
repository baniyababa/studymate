# StudyMate — Personal AI Study Assistant

A command-line AI study assistant that helps you learn and revise. It answers questions using your study notes (RAG), remembers past conversations, searches the web, does math, and can be connected to other tools via MCP.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Get a free Groq API key

Go to [console.groq.com](https://console.groq.com), sign in with Google, and create an API key. It's completely free.

### 3. Set the API key

**Mac/Linux:**
```bash
export GROQ_API_KEY="your-key-here"
```

**Windows (PowerShell):**
```powershell
$env:GROQ_API_KEY="your-key-here"
```

### 4. Run StudyMate

Basic chat (no notes):
```bash
python main.py
```

With study notes:
```bash
python main.py --docs notes/
python main.py --docs ml_basics.txt
```

The `--docs` flag accepts a single file or a directory of `.txt` and `.pdf` files.

## Commands

| Command  | What it does                         |
|----------|--------------------------------------|
| `/clear` | Wipe conversation memory, fresh start |
| `/help`  | Show available commands               |
| `/quit`  | Save memory and exit                  |

## Features

- **Chat with an LLM** — Groq's Llama 3.3 70B, fast and free
- **Study-focused prompting** — chain-of-thought reasoning, few-shot examples, stays on topic
- **Memory** — remembers conversations across sessions (saved to `memory.json`)
- **Tool calling** — calculator (safe math, no `eval()`), web search (DuckDuckGo), date/time
- **RAG** — loads your notes, chunks them, embeds them, retrieves relevant context per question
- **MCP Server** — expose StudyMate as tools for any MCP client

## MCP Server

StudyMate can run as an MCP (Model Context Protocol) server, exposing its functionality as tools that any MCP-compatible client can use.

### Running the server

```bash
python mcp_server.py
```

The server communicates over stdio (standard input/output) using the MCP protocol.

### Connecting a client

To connect from an MCP client (like Claude Desktop), add this to your MCP config:

```json
{
  "mcpServers": {
    "studymate": {
      "command": "python",
      "args": ["path/to/studymate/mcp_server.py"],
      "env": {
        "GROQ_API_KEY": "your-key-here"
      }
    }
  }
}
```

### Exposed tools

| Tool                     | Description                                      |
|--------------------------|--------------------------------------------------|
| `ask_studymate(question)` | Ask a study question, optionally grounded in notes |
| `add_to_knowledge_base(text, source)` | Add new content to the RAG knowledge base |
| `get_session_summary()`  | Get a summary of conversation history             |

If you have study notes in a `notes/` directory, the server will automatically load them into the knowledge base on startup.

## Project Structure

```
studymate/
├── main.py              # Entry point / chat loop
├── mcp_server.py        # MCP server (Milestone 6)
├── memory.json          # Auto-generated conversation history
├── PROMPTS.md           # Prompt design writeup (Milestone 2)
├── README.md            # This file
├── requirements.txt     # Dependencies
└── src/
    ├── __init__.py
    ├── llm.py           # LLM API wrapper
    ├── memory.py        # Memory load/save logic
    ├── tools.py         # Tool definitions + executor
    ├── rag.py           # Chunking, embedding, retrieval
    └── mcp_tools.py     # MCP tool definitions
```
