"""Step 5: branching with conditional edges.

A router node asks the model to label the message (math, weather or chat).
``add_conditional_edges`` reads that label from the state and sends the graph
down one of three paths. Each path ends the run.

    START -> route --math----> do_math ----> END
                   --weather-> do_weather -> END
                   --chat----> do_chat ----> END
"""

from __future__ import annotations

import re
from typing import Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from step03_tools.tools import Store, build_tools

Route = Literal["math", "weather", "chat"]

ROUTER_PROMPT = (
    "Classify the user's message into exactly one word: math, weather or chat. "
    "Reply with that word only."
)


class State(TypedDict, total=False):
    message: str
    route: Route
    answer: str


def parse_route(text: str) -> Route:
    """Be forgiving: real models sometimes add punctuation or extra words."""
    word = re.findall(r"math|weather|chat", text.lower())
    return word[0] if word else "chat"  # type: ignore[return-value]


def build_graph(model: BaseChatModel):
    tools = {t.name: t for t in build_tools(Store())}

    def route(state: State) -> State:
        reply = model.invoke([SystemMessage(ROUTER_PROMPT), HumanMessage(state["message"])])
        return {"route": parse_route(str(reply.content))}

    def do_math(state: State) -> State:
        expression = re.sub(r"[^\d+\-*/().%^ ]", "", state["message"]).strip()
        return {"answer": tools["calculator"].invoke({"expression": expression})}

    def do_weather(state: State) -> State:
        found = re.search(r"(?:in|for|at)\s+([A-Za-z .'-]+)", state["message"])
        city = found.group(1).strip(" ?.!") if found else "London"
        return {"answer": tools["get_weather"].invoke({"city": city})}

    def do_chat(state: State) -> State:
        reply = model.invoke([SystemMessage("Be brief and friendly."), HumanMessage(state["message"])])
        return {"answer": str(reply.content)}

    def pick_path(state: State) -> str:
        return state["route"]

    builder = StateGraph(State)
    builder.add_node("route", route)
    builder.add_node("do_math", do_math)
    builder.add_node("do_weather", do_weather)
    builder.add_node("do_chat", do_chat)
    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route", pick_path, {"math": "do_math", "weather": "do_weather", "chat": "do_chat"}
    )
    for node in ("do_math", "do_weather", "do_chat"):
        builder.add_edge(node, END)
    return builder.compile()
