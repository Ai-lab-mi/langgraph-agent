from common import get_model
from step03_tools.tools import Store
from step08_human_approval.app import build_graph, build_tools_with_delete, run_turn


def ask_on_terminal(payload: dict) -> str:
    return input(f"  ! {payload['question']} ")


def main(argv: list[str] | None = None, approve=ask_on_terminal) -> int:
    store = Store()
    graph = build_graph(get_model(), build_tools_with_delete(store))
    for text in ["add a note old wifi password hint", "add a note dentist on monday", "delete note 1", "list notes"]:
        print(f"you: {text}")
        print(f"assistant: {run_turn(graph, 'demo', text, approve)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
