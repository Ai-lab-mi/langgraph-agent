import sys

from common import get_model
from step01_first_call.app import PROMPT, explain


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    topic = " ".join(args) or "recursion"
    print("Prompt sent to the model:")
    for message in PROMPT.format_messages(topic=topic):
        print(f"  [{message.type}] {message.content}")
    print("\nAnswer:")
    print(explain(get_model(), topic))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
