"""
tools.py — Tool definitions and executor for StudyMate.
Three tools: get_current_datetime, calculator, web_search.
"""

import json
import ast
import operator
import datetime

# try importing duckduckgo search
try:
    from duckduckgo_search import DDGS
    HAS_DDGS = True
except ImportError:
    HAS_DDGS = False

# ---------------------------------------------------------------------------
# Tool definitions (OpenAI function-calling format, works with Groq)
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Returns the current date and time. Use when the user asks what day or time it is.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluates a mathematical expression safely. Supports +, -, *, /, **, %, parentheses, and common math. Use for any calculation the user asks about.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression to evaluate, e.g. '2 ** 10 + 5' or '(3.14 * 4**2)'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Searches the web and returns top results for a query. Use when the user asks about current events, facts you're unsure about, or anything that needs up-to-date information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Safe math evaluator (NO eval() — uses AST parsing)
# ---------------------------------------------------------------------------

# allowed operations
SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_node(node):
    """Recursively evaluate an AST node with only safe math operations."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    elif isinstance(node, ast.Constant):  # numbers
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value}")
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        return SAFE_OPS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        val = _safe_eval_node(node.operand)
        return SAFE_OPS[op_type](val)
    else:
        raise ValueError(f"Unsupported expression type: {type(node).__name__}")


def safe_calculate(expression: str) -> str:
    """Parse and evaluate a math expression safely using AST. No eval()."""
    try:
        # clean up common patterns the LLM might use
        expr = expression.strip()
        expr = expr.replace("^", "**")  # caret to power
        tree = ast.parse(expr, mode="eval")
        result = _safe_eval_node(tree)
        # format nicely
        if isinstance(result, float) and result == int(result):
            result = int(result)
        return str(result)
    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Error: Could not evaluate '{expression}' — {e}"


# ---------------------------------------------------------------------------
# Web search via DuckDuckGo
# ---------------------------------------------------------------------------

def search_web(query: str, max_results: int = 3) -> str:
    """Search DuckDuckGo and return top results as formatted text."""
    if not HAS_DDGS:
        return "Web search unavailable — install duckduckgo-search package."

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        if not results:
            return f"No results found for '{query}'."

        output = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            body = r.get("body", "No description")
            url = r.get("href", "")
            output.append(f"{i}. {title}\n   {body}\n   {url}")

        return "\n\n".join(output)

    except Exception as e:
        return f"Search error: {e}"


# ---------------------------------------------------------------------------
# Tool executor — routes tool calls to the right function
# ---------------------------------------------------------------------------

def execute_tool(name: str, arguments: dict) -> str:
    """Execute a tool by name and return the result string."""
    if name == "get_current_datetime":
        now = datetime.datetime.now()
        return now.strftime("%A, %B %d, %Y at %I:%M %p")

    elif name == "calculator":
        expr = arguments.get("expression", "")
        return safe_calculate(expr)

    elif name == "web_search":
        query = arguments.get("query", "")
        return search_web(query)

    else:
        return f"Unknown tool: {name}"
