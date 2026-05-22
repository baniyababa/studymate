"""
StudyMate — Personal AI Study Assistant
Usage: python main.py [--docs notes/]
Commands: /clear, /help, /quit
"""

import argparse
import json
import sys

from src.llm import get_client, chat
from src.memory import load_memory, save_memory, clear_memory
from src.tools import TOOL_DEFINITIONS, execute_tool
from src.rag import load_documents, chunk_documents, KnowledgeBase

# ---------------------------------------------------------------------------
# System prompt (Milestone 2 — Prompt Engineering)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are StudyMate, a friendly and focused AI study assistant. Your job is to help students learn, revise, and understand their study material.

## Your personality
- You are encouraging but honest. If a student gets something wrong, you correct them gently and explain why.
- You stay on topic. If someone asks something unrelated to studying or learning, politely steer them back.
- You admit when you don't know something rather than guessing. Say "I'm not sure about that, let me search for it" and use your web_search tool.

## How you teach (Chain-of-thought reasoning)
When answering complex questions, always think step by step:
1. First, identify what the student is really asking
2. Break the answer into logical steps
3. Explain each step clearly before giving the final answer
4. Use simple analogies when the concept is abstract

For example:
Student: "Why does gradient descent sometimes get stuck?"
You: "Good question! Let me walk through this step by step.
Step 1: Gradient descent works by following the slope downhill to find the lowest point (minimum loss).
Step 2: But the loss surface isn't always a simple bowl — it can have flat regions (plateaus) and small dips (local minima).
Step 3: When the gradient (slope) becomes very small in a plateau, the updates become tiny and training appears stuck.
Step 4: A local minimum is a dip that isn't the deepest point overall — the algorithm thinks it's found the bottom but there's a lower point elsewhere.
So gradient descent gets stuck because it can only see the local slope, not the whole landscape. Techniques like momentum, learning rate scheduling, and SGD noise help escape these traps."

## Few-shot examples for study Q&A
Here are examples of how you should respond:

Student: "What's the difference between supervised and unsupervised learning?"
You: "Great question! In supervised learning, you train with labeled data — every input has a known correct output, like emails labeled as spam or not-spam. The model learns the mapping from input to output. In unsupervised learning, there are no labels — the model finds patterns on its own, like grouping similar customers together (clustering). Think of it this way: supervised is learning with an answer key, unsupervised is finding patterns without one."

Student: "Explain overfitting in simple terms"
You: "Overfitting is when your model memorizes the training data instead of learning the general pattern. Imagine a student who memorizes every practice exam answer word-for-word but can't solve a slightly different question on the real exam — that's overfitting. The model performs great on training data but fails on new data. Fixes include using more data, regularization (penalizing complexity), and cross-validation."

## Using your notes
When the user has provided study notes and you have relevant context, always base your answers on that material and cite which source you used. Format citations as [Source: filename].

## Tools
You have access to tools: a calculator for math, web search for looking things up, and a datetime tool. Use them when needed — don't try to do math in your head or guess at current events."""


# ---------------------------------------------------------------------------
# RAG context injection
# ---------------------------------------------------------------------------

def build_rag_message(kb: KnowledgeBase, user_input: str) -> dict | None:
    """If we have a knowledge base, retrieve relevant context for the user's query."""
    if not kb or not kb.ready:
        return None

    chunks = kb.retrieve(user_input, top_k=5)
    if not chunks:
        return None

    context = kb.format_context(chunks)
    return {
        "role": "system",
        "content": f"Relevant study notes for this query:\n\n{context}\n\nUse these notes to answer the student's question. Cite the source file when you reference specific information.",
    }


# ---------------------------------------------------------------------------
# Tool call loop
# ---------------------------------------------------------------------------

def handle_tool_calls(client, messages: list, assistant_msg) -> str:
    """
    Process tool calls from the assistant's response.
    Executes tools, sends results back, and gets the final response.
    """
    # add assistant message with tool calls to history
    messages.append({
        "role": "assistant",
        "content": assistant_msg.content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in assistant_msg.tool_calls
        ],
    })

    # execute each tool and add results
    for tc in assistant_msg.tool_calls:
        fn_name = tc.function.name
        try:
            fn_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
        except json.JSONDecodeError:
            fn_args = {}

        result = execute_tool(fn_name, fn_args)

        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": result,
        })

    # get the final response after tool execution
    final_msg = chat(client, messages, tools=TOOL_DEFINITIONS)
    if final_msg is None:
        return "Sorry, something went wrong processing that."

    # handle nested tool calls (rare but possible)
    if final_msg.tool_calls:
        return handle_tool_calls(client, messages, final_msg)

    return final_msg.content


# ---------------------------------------------------------------------------
# Main chat loop
# ---------------------------------------------------------------------------

def print_help():
    print("""
╔══════════════════════════════════════════════╗
║          StudyMate Commands                  ║
╠══════════════════════════════════════════════╣
║  /clear  → Wipe memory, fresh start         ║
║  /help   → Show this message                ║
║  /quit   → Exit StudyMate                   ║
╚══════════════════════════════════════════════╝
    """)


def main():
    parser = argparse.ArgumentParser(description="StudyMate — AI Study Assistant")
    parser.add_argument("--docs", default=None, help="Path to notes file or directory (e.g., --docs notes/)")
    args = parser.parse_args()

    # --- RAG setup (Milestone 5) ---
    kb = KnowledgeBase()
    if args.docs:
        docs = load_documents(args.docs)
        if docs:
            chunks = chunk_documents(docs)
            kb.build(chunks)
        else:
            print(f"⚠️  No documents found at {args.docs}\n")

    # --- LLM client (Milestone 1) ---
    client = get_client()

    # --- Memory (Milestone 3) ---
    past_history = load_memory()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if past_history:
        messages.extend(past_history)
        print(f"📚  Loaded {len(past_history)} messages from previous session.")
    else:
        print("📚  Starting fresh session.")

    print("\n🎓  StudyMate is ready! Ask me anything about your studies.")
    print("    Type /help for commands.\n")

    # --- Chat loop (Milestone 1) ---
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋  See you next study session!")
            # save before exit
            save_memory(messages)
            break

        if not user_input:
            continue

        # handle commands
        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            save_memory(messages)
            print("👋  See you next study session!")
            break

        if user_input.lower() == "/clear":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            clear_memory()
            print("🗑️  Memory cleared. Starting fresh!\n")
            continue

        if user_input.lower() == "/help":
            print_help()
            continue

        # add user message
        messages.append({"role": "user", "content": user_input})

        # inject RAG context if available (Milestone 5)
        rag_msg = build_rag_message(kb, user_input)
        if rag_msg:
            # insert RAG context right before the latest user message
            messages.insert(-1, rag_msg)

        # send to LLM with tools (Milestone 1 + 4)
        response = chat(client, messages, tools=TOOL_DEFINITIONS)

        if response is None:
            print("StudyMate: Sorry, I had trouble responding. Try again?\n")
            messages.pop()  # remove failed user message
            if rag_msg and rag_msg in messages:
                messages.remove(rag_msg)
            continue

        # handle tool calls (Milestone 4)
        if response.tool_calls:
            final_text = handle_tool_calls(client, messages, response)
        else:
            final_text = response.content

        # remove the RAG context message from history (it's per-query, not persistent)
        if rag_msg and rag_msg in messages:
            messages.remove(rag_msg)

        # display and store
        print(f"\nStudyMate: {final_text}\n")
        messages.append({"role": "assistant", "content": final_text})

        # save after each exchange
        save_memory(messages)


if __name__ == "__main__":
    main()
