import sys

from common import get_model
from step04_first_graph.app import build_graph


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    question = " ".join(args) or "   what   is a graph?  "
    graph = build_graph(get_model())
    print("Graph (Mermaid, paste into any Mermaid viewer):")
    print(graph.get_graph().draw_mermaid())
    result = graph.invoke({"question": question})
    for key, value in result.items():
        print(f"{key:>8}: {value!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
