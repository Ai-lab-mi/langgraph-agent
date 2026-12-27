import sys
import time

from common import get_model
from step03_tools.tools import Store, build_tools
from step06_agent_loop.app import build_graph
from step09_streaming.app import stream_tokens, stream_updates


def main(argv: list[str] | None = None, delay: float = 0.03) -> int:
    args = sys.argv[1:] if argv is None else argv
    question = " ".join(args) or "what is 15 * 4 and what is the weather in Chennai"
    graph = build_graph(get_model(), build_tools(Store()))

    print("== updates: one line per node ==")
    for line in stream_updates(graph, question):
        print(line)

    print("\n== messages: the answer, token by token ==")
    for token in stream_tokens(graph, question):
        print(token, end="", flush=True)
        time.sleep(delay)  # slow it down so you can watch it arrive
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
