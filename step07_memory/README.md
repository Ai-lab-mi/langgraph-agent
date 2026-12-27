# Step 7: Memory with a checkpointer

**You learn:** saving state between calls with a checkpointer and `thread_id`.

```python
graph = build_graph(model, tools, checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "alice"}}
graph.invoke({"messages": [HumanMessage("My name is Alice")]}, config)
graph.invoke({"messages": [HumanMessage("What is my name?")]}, config)  # "Your name is Alice."
```

- You pass only the new message; the checkpointer adds the earlier ones.
- Another `thread_id` is a separate conversation.
- `graph.get_state(config)` reads the saved state; `get_state_history` lists every checkpoint.
- `InMemorySaver` forgets everything when the process ends. SQLite and Postgres savers keep the same interface.

```bash
python -m step07_memory
pytest step07_memory
```

Next: [step 8](../step08_human_approval) pauses for a human before a risky action.
