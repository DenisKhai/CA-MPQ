"""Command-line entry point for W3/W4/W5 quantization experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("run", "Evaluate uniform and mixed-precision weights"),
        ("prepare", "Tokenize data without running the model"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--config", required=True, type=Path, help="JSON configuration")
        command.add_argument("--output", required=True, type=Path, help="Destination directory")

    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.command == "run":
        from .experiment import run_experiment

        run_experiment(config, args.output)
        return

    from transformers import AutoTokenizer

    from .data import prepare_data

    model = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        model["name"],
        revision=model.get("revision", "main"),
        cache_dir=model.get("cache_dir"),
        local_files_only=model.get("local_files_only", False),
    )
    prepare_data(config, tokenizer, args.output)


if __name__ == "__main__":
    main()
