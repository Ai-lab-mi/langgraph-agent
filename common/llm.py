"""Pick the chat model for the steps.

Without ``LLM_API_KEY`` every step uses the offline ``ScriptedChatModel``.
With it, the steps talk to any OpenAI-compatible chat API:

    export LLM_API_KEY=...          # your key, never commit it
    export LLM_MODEL=...            # the model name your provider expects
    export LLM_BASE_URL=...         # optional, for providers other than the default

The real client needs the optional dependency: ``pip install -r requirements-real.txt``.
"""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

from common.fake_model import ScriptedChatModel


def get_model(offline: bool | None = None) -> BaseChatModel:
    """Return a real chat model when a key is set, otherwise the offline one."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if offline or (offline is None and not api_key):
        return ScriptedChatModel()
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set.")
    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        raise RuntimeError("Set LLM_MODEL to the model name your provider expects.")
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("Install the real client first: pip install -r requirements-real.txt") from exc
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL") or None,
        temperature=0,
    )
