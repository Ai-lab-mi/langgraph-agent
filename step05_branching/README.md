# Step 5: Branching

**You learn:** conditional edges, so the graph can take different paths.

```
START -> route --math----> do_math ----> END
               --weather-> do_weather -> END
               --chat----> do_chat ----> END
```

```python
builder.add_conditional_edges(
    "route",
    lambda state: state["route"],
    {"math": "do_math", "weather": "do_weather", "chat": "do_chat"},
)
```

- The `route` node asks the model for one word and stores it in the state.
- `parse_route` is forgiving, because real models sometimes answer "Weather." or "I think: chat".
- The routing function returns a key; the mapping turns it into the next node.

```bash
python -m step05_branching "What's the weather in Tokyo?"
pytest step05_branching
```

Next: [step 6](../step06_agent_loop) lets the model choose tools in a loop.
