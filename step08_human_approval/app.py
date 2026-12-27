"""Step 8: ask a human before a risky tool runs.

Deleting a note can't be undone, so the agent must ask first. Inside a node,
``interrupt(payload)`` pauses the whole graph and saves its state (this needs
a checkpointer). The caller shows the payload to the user, then resumes with
``Command(resume=answer)``; ``interrupt`` returns that answer and the node
carries on.

This step also replaces the prebuilt ``ToolNode`` with our own tools node, so
you can see what it does: run each tool call and return a ToolMessage. Our
version first collects every approval it needs, then runs the tools, so no
tool runs twice when the node restarts after a resume.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.types import Command, interrupt

from step03_tools.tools import Store, build_tools
from step06_agent_loop.app import SYSTEM

RISKY_TOOLS = {"delete_note"}
YES = {"y", "yes", "approve", "approved", "ok"}


def make_delete_note_tool(store: Store) -> BaseTool:
    @tool
    def delete_note(note_id: int) -> str:
        """Delete a saved note by its number. This cannot be undone."""
        text = store.notes.pop(note_id, None)
        if text is None:
            return f"There is no note #{note_id}."
        return f"Deleted note #{note_id}: {text}"

    return delete_note


def build_tools_with_delete(store: Store) -> list[BaseTool]:
    return [*build_tools(store), make_delete_note_tool(store)]


def build_graph(model: BaseChatModel, tools: list[BaseTool], checkpointer=None):
    llm = model.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    def agent(state: MessagesState) -> dict:
        return {"messages": [llm.invoke([SystemMessage(SYSTEM), *state["messages"]])]}

    def tools_node(state: MessagesState) -> dict:
        calls = state["messages"][-1].tool_calls
        approved: dict[str, bool] = {}
        for call in calls:
            if call["name"] in RISKY_TOOLS:
                answer = interrupt(
                    {
                        "tool": call["name"],
                        "args": call["args"],
                        "question": f"Allow {call['name']} with {call['args']}? (yes/no)",
                    }
                )
                approved[call["id"]] = str(answer).strip().lower() in YES

        results = []
        for call in calls:
            if approved.get(call["id"], True):
                output = tools_by_name[call["name"]].invoke(call["args"])
            else:
                output = f"Cancelled: the user did not allow {call['name']}."
            results.append(ToolMessage(str(output), tool_call_id=call["id"], name=call["name"]))
        return {"messages": results}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def run_turn(graph, thread_id: str, text: str, approve) -> str:
    """Send a message; whenever the graph pauses, ask ``approve(payload)``
    for yes/no and resume, until the graph finishes."""
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [HumanMessage(text)]}, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=approve(payload)), config)
    return str(result["messages"][-1].content)


def pending_question(graph, thread_id: str) -> dict | None:
    """What the paused graph is waiting for, if anything."""
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    for task in state.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None
