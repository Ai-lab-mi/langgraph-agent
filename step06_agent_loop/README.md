# Step 6: The agent loop

**You learn:** `MessagesState`, `ToolNode`, `tools_condition`, and a loop that runs until the model stops calling tools.

```
START -> agent --(tool calls?)--> tools --> agent --> ... --(no)--> END
```

```python
builder = StateGraph(MessagesState)
builder.add_node("agent", agent)            # model with tools bound
builder.add_node("tools", ToolNode(tools))  # runs every tool call
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
```

- `MessagesState` appends new messages instead of replacing the list.
- The model can call several tools in one round, and come back for more after seeing results.
- `recursion_limit` stops a run that would loop forever (`GraphRecursionError`).

```bash
python -m step06_agent_loop "add todo buy milk and add todo call mum then list todos"
pytest step06_agent_loop
```

Next: [step 7](../step07_memory) makes it remember earlier turns.
