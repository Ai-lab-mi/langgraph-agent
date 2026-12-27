# Step 10: The full assistant

Everything from steps 1 to 9 in one terminal app:

| Feature | From step |
|---|---|
| System prompt + chat model | 1 |
| Tools: calculator, weather, notes, to-dos | 3 |
| Agent loop as a graph | 4 to 6 |
| Memory per conversation (`/thread NAME`) | 7 |
| Approval before `delete_note` | 8 |
| Streamed answers with tool progress | 9 |
| Notes and to-dos saved to a JSON file (`--data`) | new |

```bash
python -m step10_full_agent
python -m step10_full_agent --data notes.json --thread work
python -m step10_full_agent --no-stream
pytest step10_full_agent
```

```
[main] you: add todo buy milk then list todos
  · add_todo: Added to-do #1: buy milk
  · list_todos: To-dos: #1 [ ] buy milk
assistant: Here you go:
- Added to-do #1: buy milk
- To-dos: #1 [ ] buy milk
[main] you: delete note 1
  ! Allow delete_note with {'note_id': 1}? (yes/no) no
  · delete_note: Cancelled: the user did not allow delete_note.
assistant: Done. Cancelled: the user did not allow delete_note.
```

Files:

- [`tools.py`](tools.py): all tools and the JSON-backed store
- [`graph.py`](graph.py): agent loop, approval, checkpointer; tool errors become messages instead of crashes
- [`cli.py`](cli.py): the REPL, commands and streaming
