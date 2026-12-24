"""Shared setup for the examples: one OpenAI client for LIMINAL, one for a normal LLM (OpenRouter here)."""
import json, os

from openai import OpenAI

liminal = OpenAI(base_url=os.environ.get("LIMINAL_BASE_URL", "http://127.0.0.1:8088/v1"),
                 api_key=os.environ.get("LIMINAL_API_KEY", "local-test-key"))
llm = OpenAI(base_url=os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
             api_key=os.environ.get("OPENROUTER_API_KEY", ""))
CHEAP = os.environ.get("CHEAP_MODEL", "deepseek/deepseek-v4.1-flash")
FRONTIER = os.environ.get("FRONTIER_MODEL", "anthropic/claude-sonnet-5.5")


def decide(request: dict) -> dict:
    """Send claims (and optional checks) to liminal/decide; return the structured result."""
    r = liminal.chat.completions.create(model="liminal/decide",
                                        messages=[{"role": "user", "content": json.dumps(request)}])
    return r.model_extra["liminal"]  # same data as json.loads(r.choices[0].message.content)
