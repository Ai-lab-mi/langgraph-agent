import pytest

from common.fake_model import ScriptedChatModel
from step03_tools.tools import Store, build_tools
from step06_agent_loop.app import build_graph
from step07_memory.__main__ import main
from step07_memory.app import build_memory_graph, chat, config_for, history


@pytest.fixture
def graph():
    return build_memory_graph(ScriptedChatModel(), build_tools(Store()))


def test_same_thread_remembers(graph):
    chat(graph, "t1", "My name is Alice")
    assert chat(graph, "t1", "What is my name?") == "Your name is Alice."


def test_other_threads_do_not_see_it(graph):
    chat(graph, "t1", "My name is Alice")
    assert chat(graph, "t2", "What is my name?").startswith("I don't know your name")


def test_without_a_checkpointer_nothing_is_remembered():
    from langchain_core.messages import HumanMessage

    graph = build_graph(ScriptedChatModel(), build_tools(Store()))
    graph.invoke({"messages": [HumanMessage("My name is Alice")]})
    result = graph.invoke({"messages": [HumanMessage("What is my name?")]})
    assert result["messages"][-1].content.startswith("I don't know")


def test_history_grows_with_each_turn(graph):
    chat(graph, "t1", "hello")
    assert len(history(graph, "t1")) == 2
    chat(graph, "t1", "what is 3 * 3")
    lines = history(graph, "t1")
    assert len(lines) == 6  # + human, ai(tool call), tool, ai
    assert lines[-1] == "ai: Done. 3 * 3 = 9"


def test_checkpoints_are_kept_per_step(graph):
    chat(graph, "t1", "what is 3 * 3")
    snapshots = list(graph.get_state_history(config_for("t1")))
    assert len(snapshots) >= 4  # input, agent, tools, agent


def test_cli(capsys):
    assert main() == 0
    out = capsys.readouterr().out
    assert "[alice] assistant: Your name is Alice." in out
    assert "[bob] assistant: I don't know your name yet" in out
