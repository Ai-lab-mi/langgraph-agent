"""Step 7: memory with a checkpointer.

Without memory every ``invoke`` starts from an empty conversation. A
checkpointer saves the graph's state after every step, keyed by a
``thread_id``. Calling again with the same thread id continues that
conversation; a new thread id starts a fresh one.

``InMemorySaver`` keeps checkpoints in a dict (lost when the process exits).
LangGraph has SQLite and Postgres savers with the same interface for real apps.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver

from step06_agent_loop.app import build_graph


def build_memory_graph(model: BaseChatModel, tools: list[BaseTool]):
    """The step 6 agent, compiled with a checkpointer."""
    return build_graph(model, tools, checkpointer=InMemorySaver())


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def chat(graph, thread_id: str, text: str) -> str:
    """Send one message on a thread. Only the new message is passed in:
    the checkpointer supplies the earlier ones."""
    result = graph.invoke({"messages": [HumanMessage(text)]}, config_for(thread_id))
    return str(result["messages"][-1].content)


def history(graph, thread_id: str) -> list[str]:
    """The saved conversation for a thread, as 'type: text' lines."""
    state = graph.get_state(config_for(thread_id))
    return [f"{m.type}: {m.content}" for m in state.values.get("messages", [])]
