"""Step 4: your first LangGraph graph.

A graph has three parts:

* **state**: a typed dict that every node can read
* **nodes**: plain functions that take the state and return the keys they change
* **edges**: which node runs next

Here the graph is a straight line: START -> clean -> answer -> END.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    question: str
    cleaned: str
    answer: str


def clean(state: State) -> State:
    """Tidy the user's text: trim it and collapse extra spaces."""
    return {"cleaned": " ".join(state["question"].split())}


def build_graph(model: BaseChatModel):
    def answer(state: State) -> State:
        reply = model.invoke(
            [SystemMessage("Answer in one or two sentences."), HumanMessage(state["cleaned"])]
        )
        return {"answer": str(reply.content)}

    builder = StateGraph(State)
    builder.add_node("clean", clean)
    builder.add_node("answer", answer)
    builder.add_edge(START, "clean")
    builder.add_edge("clean", "answer")
    builder.add_edge("answer", END)
    return builder.compile()
