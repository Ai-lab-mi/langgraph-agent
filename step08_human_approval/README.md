# Step 8: Human approval before a risky tool

**You learn:** `interrupt()` and `Command(resume=...)`, and what `ToolNode` does inside.

A new tool, `delete_note`, can't be undone, so the graph pauses and asks first.

```python
answer = interrupt({"tool": "delete_note", "args": {"note_id": 1}, "question": "Allow ...? (yes/no)"})
```

```python
result = graph.invoke({"messages": [HumanMessage("delete note 1")]}, config)
result["__interrupt__"][0].value          # the question; nothing is deleted yet
graph.invoke(Command(resume="yes"), config)  # carries on and deletes
```

- Interrupts need a checkpointer: the paused state is saved until you resume.
- After a resume the node starts again from the top, and `interrupt` returns your answer. That is why our tools node asks for every approval first and only then runs tools: nothing runs twice.
- "no" turns into a `ToolMessage` saying it was cancelled, so the model can tell the user.

```bash
python -m step08_human_approval
pytest step08_human_approval
```

Next: [step 9](../step09_streaming) streams progress and tokens.
