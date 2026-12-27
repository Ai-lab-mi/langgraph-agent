import pytest
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from common.fake_model import ScriptedChatModel
from step03_tools.tools import Store
from step08_human_approval.__main__ import main
from step08_human_approval.app import build_graph, build_tools_with_delete, pending_question, run_turn

CONFIG = {"configurable": {"thread_id": "t"}}


@pytest.fixture
def store():
    store = Store()
    store.add_note("old note")
    store.add_note("keep me")
    return store


@pytest.fixture
def graph(store):
    return build_graph(ScriptedChatModel(), build_tools_with_delete(store))


def test_graph_pauses_before_deleting(graph, store):
    result = graph.invoke({"messages": [HumanMessage("delete note 1")]}, CONFIG)
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["tool"] == "delete_note" and payload["args"] == {"note_id": 1}
    assert 1 in store.notes  # nothing deleted yet
    assert pending_question(graph, "t")["tool"] == "delete_note"


def test_approve_deletes(graph, store):
    graph.invoke({"messages": [HumanMessage("delete note 1")]}, CONFIG)
    result = graph.invoke(Command(resume="yes"), CONFIG)
    assert result["messages"][-1].content == "Done. Deleted note #1: old note"
    assert 1 not in store.notes
    assert pending_question(graph, "t") is None


def test_reject_keeps_the_note(graph, store):
    answer = run_turn(graph, "t", "delete note 1", approve=lambda payload: "no")
    assert "Cancelled" in answer
    assert store.notes[1] == "old note"


def test_safe_tools_need_no_approval(graph):
    asked = []
    answer = run_turn(graph, "t", "list notes", approve=lambda p: asked.append(p) or "yes")
    assert asked == []
    assert "#1 old note" in answer


def test_other_tools_run_once_after_resume(graph, store):
    run_turn(graph, "t", "add a note new one and delete note 2", approve=lambda p: "yes")
    assert list(store.notes.values()) == ["old note", "new one"]  # added once, not twice


def test_cli_with_scripted_answers(capsys):
    assert main(approve=lambda payload: "yes") == 0
    out = capsys.readouterr().out
    assert "Deleted note #1" in out
    assert "Notes: #2 dentist on monday" in out
