import sys

from common import get_model
from step03_tools.app import run_once
from step03_tools.tools import Store, build_tools


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    question = " ".join(args) or "What is 12 * 7 and what is the weather in Paris?"
    answer, transcript = run_once(get_model(), build_tools(Store()), question)
    for message in transcript[1:]:
        calls = getattr(message, "tool_calls", None)
        detail = f" tool_calls={[(c['name'], c['args']) for c in calls]}" if calls else ""
        print(f"[{message.type}] {message.content}{detail}")
    print(f"\nAnswer: {answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
