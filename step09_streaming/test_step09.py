import pytest
from langchain_core.messages import HumanMessage

from common.fake_model import ScriptedChatModel
from step03_tools.tools import Store, build_tools
from step06_agent_loop.app import build_graph
from step09_streaming.__main__ import main
from step09_streaming.app import stream_both, stream_tokens, stream_updates


@pytest.fixture
def graph():
    return build_graph(ScriptedChatModel(), build_tools(Store()))


def test_updates_describe_each_node(graph):
    lines = list(stream_updates(graph, "what is 15 * 4"))
    assert lines == [
        "agent: wants to call calculator({'expression': '15 * 4'})",
        "tools: calculator returned '15 * 4 = 60'",
        "agent: answered",
    ]


def test_tokens_arrive_in_pieces(graph):
    tokens = list(stream_tokens(graph, "what is 15 * 4"))
    assert len(tokens) > 1
    assert "".join(tokens) == "Done. 15 * 4 = 60"


def test_streamed_text_matches_invoke(graph):
    question = "what is 2 + 2 and what is the weather in Chennai"
    final = graph.invoke({"messages": [HumanMessage(question)]})["messages"][-1].content
    assert "".join(stream_tokens(graph, question)) == final


def test_both_modes_in_one_run(graph):
    items = list(stream_both(graph, "hello"))
    kinds = {kind for kind, _ in items}
    assert kinds == {"update", "token"}
    assert "".join(text for kind, text in items if kind == "token").startswith("Hello!")


def test_cli(capsys):
    assert main([], delay=0) == 0
    out = capsys.readouterr().out
    assert "tools: get_weather returned" in out
    assert "15 * 4 = 60" in out
