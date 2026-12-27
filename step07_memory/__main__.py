from common import get_model
from step03_tools.tools import Store, build_tools
from step07_memory.app import build_memory_graph, chat, history


def main(argv: list[str] | None = None) -> int:
    graph = build_memory_graph(get_model(), build_tools(Store()))
    script = [
        ("alice", "My name is Alice"),
        ("alice", "add a note buy flowers"),
        ("alice", "What is my name?"),
        ("bob", "What is my name?"),
    ]
    for thread, text in script:
        print(f"[{thread}] you: {text}")
        print(f"[{thread}] assistant: {chat(graph, thread, text)}")
    print("\nSaved history for thread 'alice':")
    for line in history(graph, "alice"):
        print("  " + line.replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
