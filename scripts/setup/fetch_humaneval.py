from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


DEFAULT_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
DEFAULT_OUTPUT = Path("data/humaneval/HumanEval.jsonl.gz")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the HumanEval problem file used by VeRIA.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(args.url, output_path)
    print(output_path)


if __name__ == "__main__":
    main()
