# Step 3: Tools

**You learn:** defining tools with `@tool`, binding them to a model, and running one round of tool calls by hand.

The tools used for the rest of the tutorial live in [`tools.py`](tools.py):

| Tool | What it does |
|---|---|
| `calculator(expression)` | Safe arithmetic (parsed with `ast`, never `eval`) |
| `get_weather(city)` | Mock weather for a few cities, no network |
| `add_note(text)`, `list_notes()` | A tiny notes store |
| `add_todo(title)`, `list_todos()`, `complete_todo(todo_id)` | A to-do list |

One round, as in [`app.py`](app.py):

1. `model.bind_tools(tools)` tells the model which tools exist (name, docstring, argument types).
2. The model answers with `tool_calls`: names and arguments, not results. The model never runs code.
3. Your code runs each tool and sends back a `ToolMessage` with the matching `tool_call_id`.
4. The model reads the results and writes the answer.

```bash
python -m step03_tools "what is 12 * 7 and what is the weather in Paris"
pytest step03_tools
```

Next: [step 4](../step04_first_graph) introduces LangGraph.
