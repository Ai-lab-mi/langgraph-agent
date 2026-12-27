import json

import pytest

from common.fake_model import ScriptedChatModel
from step10_full_agent.cli import Assistant, main, repl
from step10_full_agent.tools import Store, build_tools


class Console:
    """Feeds scripted input to the REPL and records what it prints."""

    def __init__(self, lines):
        self.lines = list(lines)
        self.prompts = []
        self.out = []

    def read(self, prompt):
        self.prompts.append(prompt)
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)

    def write(self, text):
        self.out.append(text)

    @property
    def text(self):
        return "".join(self.out)


def run(lines, store=None, stream=True):
    assistant = Assistant(model=ScriptedChatModel(), store=store or Store(), stream=stream)
    console = Console(lines)
    assert repl(assistant, console.read, console.write) == 0
    return console, assistant


def test_math_answer_is_streamed():
    console, _ = run(["what is 18 * 3"])
    assert "  · calculator: 18 * 3 = 54" in console.text
    assert "Done. 18 * 3 = 54\n" in console.text


def test_without_streaming():
    console, _ = run(["what is 2 + 2"], stream=False)
    assert "assistant: Done. 2 + 2 = 4\n" in console.text


def test_multi_step_request():
    console, assistant = run(["add todo buy milk then list todos"])
    assert "#1 [ ] buy milk" in console.text
    assert assistant.store.todos[1]["title"] == "buy milk"


def test_delete_asks_and_respects_no():
    store = Store()
    store.notes[1] = "keep this"
    console, _ = run(["delete note 1", "no"], store=store)
    assert any("Allow delete_note" in p for p in console.prompts)
    assert store.notes == {1: "keep this"}
    assert "Cancelled" in console.text


def test_delete_asks_and_respects_yes():
    store = Store()
    store.notes[1] = "old"
    console, _ = run(["delete note 1", "yes"], store=store)
    assert store.notes == {}
    assert "Deleted note #1: old" in console.text


def test_memory_and_threads():
    console, _ = run(["my name is Sam", "what is my name", "/thread other", "what is my name"])
    assert "Your name is Sam." in console.text
    assert "Now on thread 'other'." in console.text
    assert console.text.count("I don't know your name yet") == 1


def test_history_and_help():
    console, _ = run(["hello", "/history", "/help", "/quit", "never read"])
    assert "you: hello" in console.text
    assert "Commands:" in console.text
    assert console.prompts[-1].endswith("you: ")  # stopped at /quit


def test_store_saves_and_loads(tmp_path):
    path = tmp_path / "data.json"
    store = Store.load(path)
    tools = {t.name: t for t in build_tools(store)}
    tools["add_note"].invoke({"text": "remember the umbrella"})
    tools["add_todo"].invoke({"title": "book tickets"})
    tools["complete_todo"].invoke({"todo_id": 1})
    saved = json.loads(path.read_text())
    assert saved["notes"] == {"1": "remember the umbrella"}
    again = Store.load(path)
    assert again.notes == {1: "remember the umbrella"}
    assert again.todos[1] == {"title": "book tickets", "done": True}
    assert again.next_note_id == 2


def test_bad_tool_arguments_do_not_crash():
    assistant = Assistant(model=ScriptedChatModel())
    tool = {t.name: t for t in build_tools(assistant.store)}["complete_todo"]
    with pytest.raises(Exception):
        tool.invoke({"todo_id": "not a number"})
    # Through the graph the error becomes a message instead.
    from langchain_core.messages import AIMessage, HumanMessage

    graph = assistant.graph
    config = {"configurable": {"thread_id": "x"}}
    graph.update_state(
        config,
        {"messages": [HumanMessage("x"), AIMessage("", tool_calls=[{"name": "complete_todo", "args": {"todo_id": "abc"}, "id": "c1"}])]},
        as_node="agent",
    )
    result = graph.invoke(None, config)
    tool_message = result["messages"][2]
    assert tool_message.content.startswith("Tool complete_todo failed")


def test_main_parses_arguments(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(EOFError))
    assert main(["--offline", "--thread", "work", "--data", str(tmp_path / "d.json")]) == 0
    assert "Personal assistant" in capsys.readouterr().out
