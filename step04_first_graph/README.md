# Step 4: Your first LangGraph graph

**You learn:** state, nodes and edges.

```python
class State(TypedDict, total=False):
    question: str
    cleaned: str
    answer: str

builder = StateGraph(State)
builder.add_node("clean", clean)      # returns {"cleaned": ...}
builder.add_node("answer", answer)    # returns {"answer": ...}
builder.add_edge(START, "clean")
builder.add_edge("clean", "answer")
builder.add_edge("answer", END)
graph = builder.compile()
graph.invoke({"question": "  what is a graph? "})
```

- A node is a plain function: it gets the whole state and returns only the keys it changes.
- LangGraph merges each node's return value into the state.
- `graph.stream(..., stream_mode="updates")` shows each node as it finishes.
- `graph.get_graph().draw_mermaid()` draws the graph.

```bash
python -m step04_first_graph
pytest step04_first_graph
```

Next: [step 5](../step05_branching) adds a decision.
