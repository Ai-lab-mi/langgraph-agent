"""The full agent graph: tool loop (step 6) + memory (step 7) + approval (step 8)."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.types import interrupt

from step10_full_agent.tools import RISKY_TOOLS

SYSTEM = (
    "You are a helpful personal assistant. You can calculate, look up the (mock) weather, "
    "and manage the user's notes and to-do list. Use tools when they help, ask nothing you "
    "can work out yourself, and answer briefly. Deleting a note needs the user's approval, "
    "which the app asks for."
)
YES = {"y", "yes", "approve", "approved", "ok"}


def build_agent(model: BaseChatModel, tools: list[BaseTool], checkpointer=None):
    llm = model.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    def agent(state: MessagesState) -> dict:
        return {"messages": [llm.invoke([SystemMessage(SYSTEM), *state["messages"]])]}

    def tools_node(state: MessagesState) -> dict:
        calls = state["messages"][-1].tool_calls
        approved = {
            call["id"]: str(
                interrupt(
                    {
                        "tool": call["name"],
                        "args": call["args"],
                        "question": f"Allow {call['name']} with {call['args']}? (yes/no)",
                    }
                )
            ).strip().lower()
            in YES
            for call in calls
            if call["name"] in RISKY_TOOLS
        }
        messages = []
        for call in calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                output = f"Unknown tool {call['name']}."
            elif not approved.get(call["id"], True):
                output = f"Cancelled: the user did not allow {call['name']}."
            else:
                try:
                    output = tool.invoke(call["args"])
                except Exception as exc:  # a bad argument should not crash the chat
                    output = f"Tool {call['name']} failed: {exc}"
            messages.append(ToolMessage(str(output), tool_call_id=call["id"], name=call["name"]))
        return {"messages": messages}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer or InMemorySaver())
