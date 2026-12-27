"""Step 9: streaming.

``invoke`` waits for the whole run. ``stream`` hands you pieces as they
happen, which is what makes an agent feel responsive. Two modes are shown:

* ``stream_mode="updates"``: one item per finished node, e.g. "the agent
  asked for a tool", "the tool returned".
* ``stream_mode="messages"``: the model's answer token by token, with
  metadata saying which node produced it.

Both modes can be requested at once; each item then comes as (mode, data).
"""

from __future__ import annotations

from collections.abc import Iterator

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage


def describe_update(node: str, update: dict) -> str:
    """A one-line, human readable summary of a node's update."""
    lines = []
    for message in update.get("messages", []):
        if isinstance(message, AIMessage) and message.tool_calls:
            calls = ", ".join(f"{c['name']}({c['args']})" for c in message.tool_calls)
            lines.append(f"{node}: wants to call {calls}")
        elif isinstance(message, ToolMessage):
            lines.append(f"{node}: {message.name} returned {message.content!r}")
        else:
            lines.append(f"{node}: answered")
    return "\n".join(lines) or f"{node}: done"


def stream_updates(graph, question: str) -> Iterator[str]:
    for chunk in graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"):
        for node, update in chunk.items():
            yield describe_update(node, update)


def stream_tokens(graph, question: str) -> Iterator[str]:
    """Only the text tokens of the agent's answer."""
    for message, metadata in graph.stream({"messages": [HumanMessage(question)]}, stream_mode="messages"):
        if isinstance(message, AIMessageChunk) and metadata.get("langgraph_node") == "agent" and message.content:
            yield str(message.content)


def stream_both(graph, question: str) -> Iterator[tuple[str, str]]:
    """Progress lines and answer tokens from one run: ("update", text) or ("token", text)."""
    for mode, data in graph.stream(
        {"messages": [HumanMessage(question)]}, stream_mode=["updates", "messages"]
    ):
        if mode == "updates":
            for node, update in data.items():
                yield "update", describe_update(node, update)
        else:
            message, metadata = data
            if isinstance(message, AIMessageChunk) and metadata.get("langgraph_node") == "agent" and message.content:
                yield "token", str(message.content)
