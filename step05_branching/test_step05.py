import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from common.fake_model import ScriptedChatModel
from step05_branching.__main__ import main
from step05_branching.app import build_graph, parse_route


@pytest.mark.parametrize(
    ("text", "route"),
    [("math", "math"), ("Weather.", "weather"), ("I think: chat", "chat"), ("no idea", "chat")],
)
def test_parse_route(text, route):
    assert parse_route(text) == route


def visited(graph, message):
    return [next(iter(chunk)) for chunk in graph.stream({"message": message}, stream_mode="updates")]


def test_math_path():
    graph = build_graph(ScriptedChatModel())
    result = graph.invoke({"message": "What is (2 + 3) * 4?"})
    assert result["route"] == "math"
    assert result["answer"] == "(2 + 3) * 4 = 20"
    assert visited(graph, "What is 1 + 1?") == ["route", "do_math"]


def test_weather_path():
    graph = build_graph(ScriptedChatModel())
    result = graph.invoke({"message": "What's the weather in Tokyo?"})
    assert result["route"] == "weather"
    assert result["answer"].startswith("Tokyo: 9°C")


def test_chat_path():
    graph = build_graph(ScriptedChatModel())
    assert visited(graph, "hello there") == ["route", "do_chat"]


def test_route_comes_from_the_model():
    # The model, not keywords in our code, picks the path.
    graph = build_graph(FakeListChatModel(responses=["weather"]))
    assert graph.invoke({"message": "anything at all"})["route"] == "weather"


def test_cli_runs_examples(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert out.count("route:") == 3
