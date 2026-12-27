from langchain_core.language_models.fake_chat_models import FakeListChatModel

from common.fake_model import ScriptedChatModel
from step01_first_call.__main__ import main
from step01_first_call.app import PROMPT, build_chain, explain


def test_prompt_fills_in_the_topic():
    messages = PROMPT.format_messages(topic="recursion")
    assert [m.type for m in messages] == ["system", "human"]
    assert messages[1].content == "Explain recursion in simple words."


def test_chain_returns_plain_text():
    model = FakeListChatModel(responses=["A function that calls itself."])
    assert explain(model, "recursion") == "A function that calls itself."


def test_offline_model_mentions_the_topic():
    answer = explain(ScriptedChatModel(), "recursion")
    assert answer.startswith("Recursion")
    assert isinstance(answer, str)


def test_chain_is_three_pieces():
    chain = build_chain(ScriptedChatModel())
    assert len(chain.steps) == 3


def test_cli_prints_prompt_and_answer(capsys):
    assert main(["closures"]) == 0
    out = capsys.readouterr().out
    assert "Explain closures in simple words." in out
    assert "Answer:" in out
