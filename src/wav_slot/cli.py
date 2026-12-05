"""Command line for replacing a fixed-length interval in a PCM WAV."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict
from decimal import Decimal
from importlib.resources import files
from pathlib import Path

from . import __version__
from .patching import patch, verify_outside
from .riff import inspect, open_wave

_LANGUAGES = tuple("en ru uk es pt de fr it pl nl sv tr hi fil id".split())
_DECIMAL_SECONDS = re.compile(r"[0-9]{1,14}(?:\.[0-9]{1,12})?")


def _decimal(value: str) -> Decimal:
    if not _DECIMAL_SECONDS.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "expected non-negative decimal seconds such as 0.125"
        )
    return Decimal(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wav-slot",
        description="Replace a PCM WAV interval while preserving the original file outside it.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("patch", "verify"):
        command = commands.add_parser(
            name,
            help="write a new WAV"
            if name == "patch"
            else "compare a result with its original",
        )
        command.add_argument("source", type=Path)
        axis = command.add_mutually_exclusive_group(required=True)
        axis.add_argument(
            "--frames",
            nargs=2,
            type=int,
            metavar=("START", "END"),
            help="zero-based audio frame limits",
        )
        axis.add_argument(
            "--seconds",
            nargs=2,
            type=_decimal,
            metavar=("START", "END"),
            help="time limits rounded to audio frames",
        )
        if name == "patch":
            command.add_argument("replacement", type=Path)
            command.add_argument("-o", "--output", type=Path, required=True)
            command.add_argument(
                "--fit", choices=("exact", "pad", "trim"), default="exact"
            )
            command.add_argument(
                "--fade-frames",
                type=int,
                default=0,
                help="blend this many frames at each section edge",
            )
            command.add_argument(
                "--force", action="store_true", help="replace an existing output file"
            )
        else:
            command.add_argument("output", type=Path)
    info = commands.add_parser(
        "info", help="print the frame count and RIFF audio layout"
    )
    info.add_argument("source", type=Path)
    guide = commands.add_parser("guide", help="read a localized quick start")
    guide.add_argument("language", choices=_LANGUAGES)
    return parser


def _stdout(text: str) -> None:
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None and not sys.stdout.isatty():
        sys.stdout.flush()
        buffer.write(text.encode("utf-8"))
        buffer.flush()
    else:
        sys.stdout.write(text)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "guide":
            guide = files("wav_slot.guides").joinpath(f"{args.language}.txt")
            _stdout(guide.read_text(encoding="utf-8"))
            return 0
        if args.command == "info":
            with open_wave(args.source) as source:
                report = asdict(inspect(source))
        else:
            start, end = args.frames if args.frames is not None else args.seconds
            if args.command == "patch":
                report = patch(
                    args.source,
                    args.replacement,
                    args.output,
                    start,
                    end,
                    fit=args.fit,
                    fade_frames=args.fade_frames,
                    force=args.force,
                )
            else:
                report = verify_outside(args.source, args.output, start, end)
        _stdout(json.dumps(report, indent=2) + "\n")
        return 1 if args.command == "verify" and not report["ok"] else 0
    except FileExistsError:
        message = "wav-slot: output already exists"
        if not getattr(args, "force", False):
            message += ". Use --force to replace it"
        print(message, file=sys.stderr)
        return 2
    except (OSError, ValueError, OverflowError) as exc:
        error = str(exc).encode("ascii", errors="backslashreplace").decode("ascii")
        print(f"wav-slot: {error}", file=sys.stderr)
        return 2
