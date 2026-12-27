"""An offline, rule-based chat model.

``ScriptedChatModel`` behaves like a (very small) real chat model so every
step runs and every test passes without an API key or network access:

* it reads the conversation and answers with plain text,
* when tools are bound it emits tool calls for requests it recognises,
* after tool results come back it writes a final answer from them,
* it streams its answer word by word.

It only understands a handful of phrasings (see ``_tool_calls_for``), which is
enough to show how each LangGraph feature works. Point the steps at a real
model with the ``LLM_API_KEY`` environment variable (see ``common/llm.py``).
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
ARITHMETIC = re.compile(r"^[\d\s+\-*/().%^]+$")


class ScriptedChatModel(BaseChatModel):
    """A deterministic stand-in for a real chat model."""

    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-offline"

    # ------------------------------------------------------------------ tools
    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.model_copy(update={"tool_names": names})

    # ------------------------------------------------------------- generation
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._respond(messages))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        reply = self._respond(messages)
        if reply.tool_calls:
            chunk = AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": call["name"],
                        "args": json.dumps(call["args"]),
                        "id": call["id"],
                        "index": i,
                    }
                    for i, call in enumerate(reply.tool_calls)
                ],
            )
            yield ChatGenerationChunk(message=chunk)
            return
        words = re.findall(r"\S+\s*|\s+", str(reply.content))
        for word in words:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=word))
            if run_manager:
                run_manager.on_llm_new_token(word, chunk=chunk)
            yield chunk

    # ------------------------------------------------------------------ logic
    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        last_human_index = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1
        )
        text = str(messages[last_human_index].content) if last_human_index >= 0 else ""
        since_human = messages[last_human_index + 1 :]

        if "Classify the user's message" in system:
            return AIMessage(content=classify(text))
        if "Extract a to-do item" in system:
            return AIMessage(content=json.dumps(extract_todo(text)))

        if self.tool_names:
            rounds_done = sum(
                1 for m in since_human if isinstance(m, AIMessage) and m.tool_calls
            )
            steps = [s for s in re.split(r"\bthen\b", text, flags=re.I) if s.strip(" ,.")]
            if rounds_done < len(steps):
                calls = self._tool_calls_for(steps[rounds_done])
                if calls:
                    return AIMessage(content="", tool_calls=calls)

        results = [str(m.content) for m in since_human if isinstance(m, ToolMessage)]
        if results:
            return AIMessage(content=summarise(results))

        return AIMessage(content=chat_reply(text, messages[: last_human_index]))

    def _tool_calls_for(self, step: str) -> list[dict[str, Any]]:
        """Turn one step of a request into tool calls ("a and b" runs both)."""
        step = step.strip(" ,.?!")
        pieces = [p.strip(" ,.?!") for p in re.split(r"\band\b", step, flags=re.I)]
        if len(pieces) > 1:
            calls = [self._single_call(p) for p in pieces]
            if all(calls):
                return calls  # type: ignore[return-value]
        call = self._single_call(step)
        return [call] if call else []

    def _single_call(self, piece: str) -> dict[str, Any] | None:
        patterns: list[tuple[str, str, Any]] = [
            ("get_weather", r"weather (?:in|for|at) ([A-Za-z .'-]+)", lambda m: {"city": m.group(1).strip().title()}),
            ("delete_note", r"(?:delete|remove) note #?(\d+)", lambda m: {"note_id": int(m.group(1))}),
            ("add_note", r"(?:add a note|add note|save a note|note down)[:\s]+(.+)", lambda m: {"text": m.group(1).strip()}),
            ("list_notes", r"(?:show|list|read).*\bnotes\b", lambda m: {}),
            ("complete_todo", r"(?:complete|finish|tick off) (?:todo|task|to-do) #?(\d+)", lambda m: {"todo_id": int(m.group(1))}),
            ("add_todo", r"(?:add a todo|add todo|add a to-do|add a task|add task)[:\s]+(.+)", lambda m: {"title": m.group(1).strip()}),
            ("list_todos", r"(?:show|list|read).*\b(?:todos|to-dos|tasks|to-do list)\b", lambda m: {}),
            ("calculator", r"(?:what is|what's|calculate|compute|how much is)\s+([\d\s+\-*/().%^]+)$", lambda m: {"expression": m.group(1).strip()}),
        ]
        for name, pattern, make_args in patterns:
            if name not in self.tool_names:
                continue
            match = re.search(pattern, piece, flags=re.I)
            if match:
                return {"name": name, "args": make_args(match), "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}
        if "calculator" in self.tool_names and ARITHMETIC.match(piece) and re.search(r"\d", piece):
            return {"name": "calculator", "args": {"expression": piece}, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}
        return None


# ---------------------------------------------------------------- helpers
def summarise(results: list[str]) -> str:
    if len(results) == 1:
        return f"Done. {results[0]}"
    return "Here you go:\n" + "\n".join(f"- {r}" for r in results)


def classify(text: str) -> str:
    lowered = text.lower()
    if "weather" in lowered or "temperature" in lowered or "rain" in lowered:
        return "weather"
    if re.search(r"\d\s*[-+*/^%]\s*\d", lowered) or re.search(r"\b(calculate|compute|sum of)\b", lowered):
        return "math"
    return "chat"


def extract_todo(sentence: str) -> dict[str, Any]:
    sentence = sentence.split("Sentence:", 1)[-1].strip()
    lowered = sentence.lower()
    priority = "medium"
    if re.search(r"\b(urgent|asap|important)\b", lowered):
        priority = "high"
    elif re.search(r"\b(someday|whenever|no rush)\b", lowered):
        priority = "low"
    due = None
    match = re.search(r"\b(today|tomorrow|" + "|".join(WEEKDAYS) + r")\b", lowered)
    if match:
        due = match.group(1)
    title = re.sub(r"\b(remind me to|i need to|please)\b", "", sentence, flags=re.I)
    title = re.sub(r"\b(by|on|before)?\s*(today|tomorrow|" + "|".join(WEEKDAYS) + r")\b", "", title, flags=re.I)
    title = re.sub(r"\b(it'?s )?(urgent|asap|important|someday|whenever|no rush)\b", "", title, flags=re.I)
    title = re.sub(r"\s+", " ", title).strip(" ,.!-")
    title = title[:1].upper() + title[1:]
    return {"title": title or "Untitled", "due": due, "priority": priority}


def chat_reply(text: str, history: list[BaseMessage]) -> str:
    lowered = text.lower().strip()
    name = re.search(r"\bmy name is ([A-Za-z][A-Za-z'-]*)", text, flags=re.I)
    if name:
        return f"Nice to meet you, {name.group(1).title()}!"
    if re.search(r"what(?: is|'s) my name", lowered):
        for message in reversed(history):
            if isinstance(message, HumanMessage):
                found = re.search(r"\bmy name is ([A-Za-z][A-Za-z'-]*)", str(message.content), flags=re.I)
                if found:
                    return f"Your name is {found.group(1).title()}."
        return "I don't know your name yet. Tell me with 'my name is ...'."
    explain = re.match(r"explain (.+?)(?: in .*)?$", text.strip(), flags=re.I)
    if explain:
        topic = explain.group(1).strip(" .?")
        return (
            f"{topic[:1].upper() + topic[1:]} in one line: this is an offline placeholder answer. "
            "Set LLM_API_KEY and LLM_MODEL to get a real explanation."
        )
    if re.match(r"^(hi|hello|hey)\b", lowered):
        return "Hello! I can do math, look up the (mock) weather, and keep notes and to-dos for you."
    return f'I am running offline with a scripted model, so I only know a few requests. You said: "{text.strip()}"'
