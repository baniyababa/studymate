"""
llm.py — LLM API wrapper using Groq (Llama 3.3 70B)
Handles connection, error handling, and message sending.
"""

import os
import sys
import time
from openai import OpenAI

MODEL_NAME = "llama-3.3-70b-versatile"


def get_client() -> OpenAI:
    """Return a Groq client via OpenAI-compatible SDK."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("❌  Set your API key first:")
        print('    $env:GROQ_API_KEY="your-key-here"')
        print("  Get a free key at: https://console.groq.com")
        sys.exit(1)
    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


def chat(client: OpenAI, messages: list, tools: list = None, max_retries: int = 3) -> dict:
    """
    Send messages to the LLM and return the response message.
    Handles rate limits, timeouts, and invalid key errors gracefully.
    """
    kwargs = {
        "model": MODEL_NAME,
        "max_tokens": 2048,
        "messages": messages,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message

        except Exception as e:
            error_str = str(e).lower()

            # invalid API key
            if "401" in str(e) or "authentication" in error_str or "invalid" in error_str:
                print("\n❌  Invalid API key. Please check your GROQ_API_KEY.")
                print("   Get a free key at: https://console.groq.com")
                sys.exit(1)

            # rate limit
            if "429" in str(e) or "rate" in error_str:
                wait = 2 ** attempt * 5
                print(f"\n⏳  Rate limited. Waiting {wait}s before retrying...")
                time.sleep(wait)
                continue

            # timeout
            if "timeout" in error_str or "timed out" in error_str:
                print(f"\n⏳  Request timed out. Retrying ({attempt + 1}/{max_retries})...")
                time.sleep(3)
                continue

            # anything else
            if attempt < max_retries - 1:
                print(f"\n⚠️  Error: {e}. Retrying ({attempt + 1}/{max_retries})...")
                time.sleep(2)
                continue
            else:
                print(f"\n❌  Failed after {max_retries} attempts: {e}")
                return None

    return None
