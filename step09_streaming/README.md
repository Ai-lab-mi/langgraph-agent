# Step 9: Streaming

**You learn:** `stream_mode="updates"` for progress and `stream_mode="messages"` for tokens.

```python
for chunk in graph.stream(inputs, stream_mode="updates"):
    ...  # {"agent": {...}}, then {"tools": {...}}, ...

for token, meta in graph.stream(inputs, stream_mode="messages"):
    if meta["langgraph_node"] == "agent":
        print(token.content, end="")

for mode, data in graph.stream(inputs, stream_mode=["updates", "messages"]):
    ...  # both at once
```

Output of `python -m step09_streaming`:

```
agent: wants to call calculator({'expression': '15 * 4'}), get_weather({'city': 'Chennai'})
tools: calculator returned '15 * 4 = 60'
tools: get_weather returned 'Chennai: 31°C and sunny (mock data).'
agent: answered
```

```bash
python -m step09_streaming
pytest step09_streaming
```

Next: [step 10](../step10_full_agent) puts everything together.
