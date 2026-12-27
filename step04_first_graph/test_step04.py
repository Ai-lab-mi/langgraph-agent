from langchain_core.language_models.fake_chat_models import FakeListChatModel

from common.fake_model import ScriptedChatModel
from step04_first_graph.__main__ import main
from step04_first_graph.app import build_graph, clean


def test_clean_node_is_a_plain_function():
    assert clean({"question": "  hello    world "}) == {"cleaned": "hello world"}


def test_graph_runs_both_nodes_in_order():
    graph = build_graph(FakeListChatModel(responses=["Graphs are nodes joined by edges."]))
    result = graph.invoke({"question": "  what   is a graph? "})
    assert result == {
        "question": "  what   is a graph? ",
        "cleaned": "what is a graph?",
        "answer": "Graphs are nodes joined by edges.",
    }


def test_graph_shape():
    graph = build_graph(ScriptedChatModel())
    drawing = graph.get_graph()
    assert set(drawing.nodes) == {"__start__", "clean", "answer", "__end__"}
    edges = {(e.source, e.target) for e in drawing.edges}
    assert edges == {("__start__", "clean"), ("clean", "answer"), ("answer", "__end__")}


def test_stream_shows_each_node():
    graph = build_graph(ScriptedChatModel())
    updates = [list(chunk) for chunk in graph.stream({"question": "hi"}, stream_mode="updates")]
    assert updates == [["clean"], ["answer"]]


def test_cli(capsys):
    assert main(["hello", "there"]) == 0
    assert "cleaned: 'hello there'" in capsys.readouterr().out
