import sys

from common import get_model
from step02_structured_output.app import extract_todo


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    sentence = " ".join(args) or "Remind me to send the report by friday, it's urgent"
    item = extract_todo(get_model(), sentence)
    print(f"Sentence: {sentence}")
    print(f"Parsed:   {item!r}")
    print(item.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
