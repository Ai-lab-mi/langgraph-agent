import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from common.fake_model import ScriptedChatModel
from step02_structured_output.__main__ import main
from step02_structured_output.app import PROMPT, TodoItem, extract_todo


def test_prompt_contains_format_instructions():
    system = PROMPT.format_messages(sentence="x")[0].content
    assert "Extract a to-do item" in system
    assert '"title"' in system  # the JSON schema is embedded


def test_parses_model_json_into_pydantic():
    model = FakeListChatModel(responses=['{"title": "Buy milk", "due": "monday", "priority": "low"}'])
    item = extract_todo(model, "buy milk on monday")
    assert item == TodoItem(title="Buy milk", due="monday", priority="low")


def test_json_inside_code_fence_still_parses():
    model = FakeListChatModel(responses=['```json\n{"title": "Call the bank"}\n```'])
    item = extract_todo(model, "call the bank")
    assert item.title == "Call the bank"
    assert item.priority == "medium"
    assert item.due is None


def test_invalid_priority_is_rejected():
    model = FakeListChatModel(responses=['{"title": "Walk", "priority": "extreme"}'])
    with pytest.raises(OutputParserException):
        extract_todo(model, "walk")


def test_offline_model_extracts_fields():
    item = extract_todo(ScriptedChatModel(), "Remind me to send the report by friday, it's urgent")
    assert item.title == "Send the report"
    assert item.due == "friday"
    assert item.priority == "high"


def test_offline_model_low_priority():
    item = extract_todo(ScriptedChatModel(), "clean the garage someday")
    assert item.priority == "low"
    assert item.due is None


def test_cli_prints_json(capsys):
    assert main(["water the plants tomorrow"]) == 0
    out = capsys.readouterr().out
    assert '"due": "tomorrow"' in out
