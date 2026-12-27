import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from common.fake_model import ScriptedChatModel
from step03_tools.tools import Store, build_tools
from step06_agent_loop.__main__ import main
from step06_agent_loop.app import ask, build_graph


@pytest.fixture
def store():
    return Store()


@pytest.fixture
def graph(store):
    return build_graph(ScriptedChatModel(), build_tools(store))


def node_order(graph, question):
    return [next(iter(c)) for c in graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates")]


def test_plain_answer_skips_tools(graph):
    assert node_order(graph, "hello") == ["agent"]


def test_single_tool_call(graph):
    assert ask(graph, "what is 6 * 7") == "Done. 6 * 7 = 42"
    assert node_order(graph, "what is 1 + 1") == ["agent", "tools", "agent"]


def test_parallel_tool_calls_in_one_round(graph):
    answer = ask(graph, "what is 2 + 2 and what is the weather in London")
    assert "2 + 2 = 4" in answer and "London: 11°C" in answer


def test_loop_runs_several_rounds(graph, store):
    # "then" makes the offline model wait for the first results before acting again.
    order = node_order(graph, "add todo buy milk then list todos")
    assert order == ["agent", "tools", "agent", "tools", "agent"]
    assert store.todos[1]["title"] == "buy milk"


def test_messages_are_appended(graph):
    result = graph.invoke({"messages": [HumanMessage("add a note pick up the parcel")]})
    kinds = [type(m) for m in result["messages"]]
    assert kinds == [HumanMessage, AIMessage, ToolMessage, AIMessage]


def test_recursion_limit_stops_runaway_loops(store):
    graph = build_graph(ScriptedChatModel(), build_tools(store))
    with pytest.raises(GraphRecursionError):
        ask(graph, "add todo a then add todo b then add todo c then list todos", recursion_limit=4)


def test_cli(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "#1 [ ] buy milk; #2 [ ] call mum" in out
