"""Step 10: a full assistant in the terminal.

Everything from the earlier steps together: prompt + model (1), tools (3), a
graph with an agent loop (4 to 6), memory per thread (7), approval before
deleting (8) and streamed answers (9). Notes and to-dos can be saved to a
JSON file so they survive restarts.

    python -m step10_full_agent                # offline scripted model
    python -m step10_full_agent --data notes.json --thread work
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command

from common import get_model
from step10_full_agent.graph import build_agent
from step10_full_agent.tools import Store, build_tools

HELP = """Commands:
  /help            show this help
  /thread NAME     switch to another conversation
  /history         show this conversation so far
  /quit            leave
Try: "what is 18 * 3", "weather in Paris", "add a note call the bank",
"add todo buy milk then list todos", "delete note 1", "my name is Sam"."""


class Assistant:
    def __init__(self, model=None, store: Store | None = None, thread: str = "main", stream: bool = True):
        self.store = store or Store()
        self.graph = build_agent(model or get_model(), build_tools(self.store))
        self.thread = thread
        self.stream = stream

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": self.thread}}

    def pending(self) -> dict | None:
        for task in self.graph.get_state(self.config).tasks:
            if task.interrupts:
                return task.interrupts[0].value
        return None

    def _run(self, graph_input: Any, write: Callable[[str], None]) -> None:
        if not self.stream:
            result = self.graph.invoke(graph_input, self.config)
            last = result["messages"][-1]
            if isinstance(last, AIMessage) and not last.tool_calls:
                write(f"assistant: {last.content}\n")
            return
        started = False
        for mode, data in self.graph.stream(graph_input, self.config, stream_mode=["updates", "messages"]):
            if mode == "messages":
                chunk, meta = data
                if isinstance(chunk, AIMessageChunk) and meta.get("langgraph_node") == "agent" and chunk.content:
                    if not started:
                        write("assistant: ")
                        started = True
                    write(str(chunk.content))
            else:
                for message in (data.get("tools") or {}).get("messages", []):
                    if isinstance(message, ToolMessage):
                        write(f"  · {message.name}: {message.content}\n")
                agent_update = data.get("agent") or {}
                if started and any(
                    isinstance(m, AIMessage) and not m.tool_calls for m in agent_update.get("messages", [])
                ):
                    write("\n")
                    started = False

    def send(self, text: str, approve: Callable[[dict], str], write: Callable[[str], None]) -> None:
        """One user turn, including any approval questions."""
        self._run({"messages": [HumanMessage(text)]}, write)
        while (payload := self.pending()) is not None:
            self._run(Command(resume=approve(payload)), write)

    def history(self) -> list[str]:
        messages = self.graph.get_state(self.config).values.get("messages", [])
        lines = []
        for m in messages:
            if isinstance(m, HumanMessage):
                lines.append(f"you: {m.content}")
            elif isinstance(m, AIMessage) and m.content:
                lines.append(f"assistant: {m.content}")
        return lines


def repl(
    assistant: Assistant,
    read: Callable[[str], str] | None = None,
    write: Callable[[str], None] | None = None,
) -> int:
    read = read or input
    write = write or (lambda s: print(s, end="", flush=True))
    write("Personal assistant. Type /help for commands.\n")

    def approve(payload: dict) -> str:
        return read(f"  ! {payload['question']} ")

    while True:
        try:
            text = read(f"[{assistant.thread}] you: ").strip()
        except (EOFError, KeyboardInterrupt):
            write("\n")
            return 0
        if not text:
            continue
        if text in {"/quit", "/exit"}:
            return 0
        if text == "/help":
            write(HELP + "\n")
        elif text.startswith("/thread"):
            name = text.removeprefix("/thread").strip()
            if name:
                assistant.thread = name
            write(f"Now on thread '{assistant.thread}'.\n")
        elif text == "/history":
            write("\n".join(assistant.history()) + "\n")
        else:
            assistant.send(text, approve, write)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A personal assistant built with LangGraph.")
    parser.add_argument("--thread", default="main", help="conversation name (default: main)")
    parser.add_argument("--data", help="JSON file to keep notes and to-dos between runs")
    parser.add_argument("--offline", action="store_true", help="use the scripted model even if LLM_API_KEY is set")
    parser.add_argument("--no-stream", action="store_true", help="print whole answers instead of streaming")
    args = parser.parse_args(argv)
    assistant = Assistant(
        model=get_model(offline=True if args.offline else None),
        store=Store.load(args.data),
        thread=args.thread,
        stream=not args.no_stream,
    )
    return repl(assistant)
