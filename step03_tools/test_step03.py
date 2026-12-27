import pytest
from langchain_core.messages import AIMessage, ToolMessage

from common.fake_model import ScriptedChatModel
from step03_tools.__main__ import main
from step03_tools.app import run_once
from step03_tools.tools import Store, build_tools, safe_eval


@pytest.fixture
def tools():
    return {t.name: t for t in build_tools(Store())}


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2 + 3", 5), ("12 * (3 + 4)", 84), ("-4 + 10", 6), ("2 ^ 10", 1024), ("7 / 2", 3.5)],
)
def test_safe_eval(expression, expected):
    assert safe_eval(expression) == expected


@pytest.mark.parametrize("bad", ["__import__('os')", "open('x')", "2 ** 1000", "a + 1"])
def test_safe_eval_rejects_code(bad):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(bad)


def test_calculator_tool(tools):
    assert tools["calculator"].invoke({"expression": "6 * 7"}) == "6 * 7 = 42"
    assert "Could not calculate" in tools["calculator"].invoke({"expression": "1 / 0"})


def test_weather_tool_uses_mock_data(tools):
    assert tools["get_weather"].invoke({"city": "paris"}) == "Paris: 14°C and light rain (mock data)."
    assert "No weather data" in tools["get_weather"].invoke({"city": "Atlantis"})


def test_notes_and_todos(tools):
    assert tools["list_notes"].invoke({}) == "You have no notes."
    tools["add_note"].invoke({"text": "gate code is in the email"})
    assert tools["list_notes"].invoke({}) == "Notes: #1 gate code is in the email"
    tools["add_todo"].invoke({"title": "buy milk"})
    assert tools["complete_todo"].invoke({"todo_id": 1}) == "Marked to-do #1 as done: buy milk"
    assert tools["list_todos"].invoke({}) == "To-dos: #1 [x] buy milk"
    assert tools["complete_todo"].invoke({"todo_id": 9}) == "There is no to-do #9."


def test_tools_describe_themselves(tools):
    schema = tools["add_todo"].args
    assert "title" in schema
    assert tools["get_weather"].description.startswith("Look up")


def test_one_round_of_tool_calls():
    answer, transcript = run_once(
        ScriptedChatModel(), build_tools(Store()), "What is 12 * 7 and what is the weather in Paris?"
    )
    ai_with_calls = transcript[2]
    assert isinstance(ai_with_calls, AIMessage)
    assert [c["name"] for c in ai_with_calls.tool_calls] == ["calculator", "get_weather"]
    assert sum(isinstance(m, ToolMessage) for m in transcript) == 2
    assert "12 * 7 = 84" in answer and "Paris" in answer


def test_no_tool_needed():
    answer, transcript = run_once(ScriptedChatModel(), build_tools(Store()), "hello")
    assert answer.startswith("Hello")
    assert len(transcript) == 3


def test_cli(capsys):
    assert main(["add a note call the plumber"]) == 0
    assert "Saved note #1: call the plumber" in capsys.readouterr().out
