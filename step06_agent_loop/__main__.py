import sys

from langchain_core.messages import HumanMessage

from common import get_model
from step03_tools.tools import Store, build_tools
from step06_agent_loop.app import build_graph


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    question = " ".join(args) or "add todo buy milk and add todo call mum then list todos"
    graph = build_graph(get_model(), build_tools(Store()))
    result = graph.invoke({"messages": [HumanMessage(question)]})
    for message in result["messages"]:
        calls = getattr(message, "tool_calls", None)
        detail = f" -> calls {[c['name'] for c in calls]}" if calls else ""
        print(f"[{message.type:>5}] {message.content}{detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
