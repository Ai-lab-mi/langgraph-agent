"""Step 3: tools.

A tool is a normal Python function with a name, a docstring and typed
arguments. ``@tool`` turns it into something a model can ask to call: the
model never runs code itself, it only returns "please call X with these
arguments", and our code does the call.

These four everyday tools are reused by every later step:
calculator, mock weather, notes and a to-do list.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field

from langchain_core.tools import BaseTool, tool

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Mock data: the weather tool never calls a real service.
MOCK_WEATHER = {
    "london": (11, "cloudy"),
    "paris": (14, "light rain"),
    "chennai": (31, "sunny"),
    "tokyo": (9, "clear"),
    "new york": (4, "windy"),
}


def safe_eval(expression: str) -> float:
    """Evaluate + - * / % ** and brackets without using eval()."""

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](visit(node.operand))
        raise ValueError("only numbers and + - * / % ** ( ) are allowed")

    return visit(ast.parse(expression.replace("^", "**"), mode="eval"))


def format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.4g}"


@dataclass
class Store:
    """In-memory notes and to-dos. Each test or session gets its own."""

    notes: dict[int, str] = field(default_factory=dict)
    todos: dict[int, dict] = field(default_factory=dict)
    next_note_id: int = 1
    next_todo_id: int = 1

    def add_note(self, text: str) -> int:
        note_id = self.next_note_id
        self.notes[note_id] = text
        self.next_note_id += 1
        return note_id

    def add_todo(self, title: str) -> int:
        todo_id = self.next_todo_id
        self.todos[todo_id] = {"title": title, "done": False}
        self.next_todo_id += 1
        return todo_id


def build_tools(store: Store) -> list[BaseTool]:
    """Create the tools bound to one store."""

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
        temp, sky = data
        return f"{city.strip().title()}: {temp}°C and {sky} (mock data)."

    @tool
    def add_note(text: str) -> str:
        """Save a short note."""
        note_id = store.add_note(text)
        return f"Saved note #{note_id}: {text}"

    @tool
    def list_notes() -> str:
        """List all saved notes."""
        if not store.notes:
            return "You have no notes."
        return "Notes: " + "; ".join(f"#{i} {t}" for i, t in store.notes.items())

    @tool
    def add_todo(title: str) -> str:
        """Add an item to the to-do list."""
        todo_id = store.add_todo(title)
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
        return f"Marked to-do #{todo_id} as done: {item['title']}"

    return [calculator, get_weather, add_note, list_notes, add_todo, list_todos, complete_todo]
