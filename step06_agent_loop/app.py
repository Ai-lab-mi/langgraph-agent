"""Step 6: the agent loop.

Step 3 ran tools once, by hand. An agent keeps going: the model calls tools,
sees the results, and may call more tools, until it answers in plain text.

    START -> agent --(tool calls?)--> tools --> agent ... --(no)--> END

* ``MessagesState`` keeps the whole conversation in ``state["messages"]``
  and appends new messages instead of replacing them.
* ``ToolNode`` runs every tool call in the last AI message.
* ``tools_condition`` routes to "tools" when there are tool calls, else to END.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

SYSTEM = (
    "You are a helpful personal assistant. You can calculate, look up the (mock) weather, "
    "and manage the user's notes and to-do list. Use tools when they help, then answer briefly."
)


def build_graph(model: BaseChatModel, tools: list[BaseTool], checkpointer=None):
    llm = model.bind_tools(tools)

    def agent(state: MessagesState) -> dict:
        reply = llm.invoke([SystemMessage(SYSTEM), *state["messages"]])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer)


def ask(graph, question: str, recursion_limit: int = 10) -> str:
    """Run one question through the loop and return the final answer."""
    result = graph.invoke(
        {"messages": [HumanMessage(question)]}, {"recursion_limit": recursion_limit}
    )
    return str(result["messages"][-1].content)
