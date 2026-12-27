import sys

from common import get_model
from step05_branching.app import build_graph

EXAMPLES = ["What is (2 + 3) * 4?", "What's the weather in Tokyo?", "hello there"]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    messages = [" ".join(args)] if args else EXAMPLES
    graph = build_graph(get_model())
    for message in messages:
        result = graph.invoke({"message": message})
        print(f"{message!r}\n  route:  {result['route']}\n  answer: {result['answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
