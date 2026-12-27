"""Step 3: one round of tool calling, done by hand.

1. bind the tools to the model so it knows they exist
2. the model replies with tool calls (name + arguments)
3. we run each tool and send the results back as ToolMessages
4. the model writes the final answer

Step 6 lets LangGraph run this loop for us.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

SYSTEM = "You are a helpful personal assistant. Use the tools when they help."


def run_once(model: BaseChatModel, tools: list[BaseTool], question: str) -> tuple[str, list[BaseMessage]]:
    """Ask one question, run any tool calls once, return (answer, transcript)."""
    tools_by_name = {t.name: t for t in tools}
    messages: list[BaseMessage] = [SystemMessage(SYSTEM), HumanMessage(question)]

    llm = model.bind_tools(tools)
    reply = llm.invoke(messages)
    messages.append(reply)
    if not reply.tool_calls:
        return str(reply.content), messages

    for call in reply.tool_calls:
        result = tools_by_name[call["name"]].invoke(call["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"]))

    final = llm.invoke(messages)
    messages.append(final)
    return str(final.content), messages
