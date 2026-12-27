"""All of the assistant's tools in one place, with optional saving to a JSON file."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from step03_tools.tools import MOCK_WEATHER, format_number, safe_eval

RISKY_TOOLS = {"delete_note"}


@dataclass
class Store:
    notes: dict[int, str] = field(default_factory=dict)
    todos: dict[int, dict] = field(default_factory=dict)
    next_note_id: int = 1
    next_todo_id: int = 1
    path: Path | None = field(default=None, repr=False, compare=False)

    @classmethod
    def load(cls, path: str | Path | None) -> "Store":
        if path is None or not Path(path).exists():
            return cls(path=Path(path) if path else None)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            notes={int(k): v for k, v in data.get("notes", {}).items()},
            todos={int(k): v for k, v in data.get("todos", {}).items()},
            next_note_id=data.get("next_note_id", 1),
            next_todo_id=data.get("next_todo_id", 1),
            path=Path(path),
        )

    def save(self) -> None:
        if self.path is None:
            return
        data = asdict(self)
        data.pop("path")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_tools(store: Store) -> list[BaseTool]:
    @tool
    def calculator(expression: str) -> str:
        """Calculate an arithmetic expression such as '12 * (3 + 4)'."""
        try:
            return f"{expression} = {format_number(safe_eval(expression))}"
        except (ValueError, SyntaxError, ZeroDivisionError) as exc:
            return f"Could not calculate '{expression}': {exc}"

    @tool
    def get_weather(city: str) -> str:
        """Look up today's weather for a city (mock data, no real service)."""
        data = MOCK_WEATHER.get(city.strip().lower())
        if data is None:
            return f"No weather data for {city} (mock lookup only knows a few cities)."
        return f"{city.strip().title()}: {data[0]}°C and {data[1]} (mock data)."

    @tool
    def add_note(text: str) -> str:
        """Save a short note."""
        note_id = store.next_note_id
        store.notes[note_id] = text
        store.next_note_id += 1
        store.save()
        return f"Saved note #{note_id}: {text}"

    @tool
    def list_notes() -> str:
        """List all saved notes."""
        if not store.notes:
            return "You have no notes."
        return "Notes: " + "; ".join(f"#{i} {t}" for i, t in store.notes.items())

    @tool
    def delete_note(note_id: int) -> str:
        """Delete a saved note by its number. This cannot be undone."""
        text = store.notes.pop(note_id, None)
        if text is None:
            return f"There is no note #{note_id}."
        store.save()
        return f"Deleted note #{note_id}: {text}"

    @tool
    def add_todo(title: str) -> str:
        """Add an item to the to-do list."""
        todo_id = store.next_todo_id
        store.todos[todo_id] = {"title": title, "done": False}
        store.next_todo_id += 1
        store.save()
        return f"Added to-do #{todo_id}: {title}"

    @tool
    def list_todos() -> str:
        """List the to-do items and whether each is done."""
        if not store.todos:
            return "Your to-do list is empty."
        items = [f"#{i} [{'x' if t['done'] else ' '}] {t['title']}" for i, t in store.todos.items()]
        return "To-dos: " + "; ".join(items)

    @tool
    def complete_todo(todo_id: int) -> str:
        """Mark a to-do item as done by its number."""
        item = store.todos.get(todo_id)
        if item is None:
            return f"There is no to-do #{todo_id}."
        item["done"] = True
        store.save()
        return f"Marked to-do #{todo_id} as done: {item['title']}"

    return [calculator, get_weather, add_note, list_notes, delete_note, add_todo, list_todos, complete_todo]
