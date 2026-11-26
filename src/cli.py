"""Command-line interface for the Huffman file compressor.

Usage:
    python src/cli.py compress   <input> [-o OUTPUT]     (default output: <input>.huf)
    python src/cli.py decompress <input> [-o OUTPUT]     (default output: <input>.orig)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compress import compress_file, decompress_file  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Huffman file compressor")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, suffix in (("compress", ".huf"), ("decompress", ".orig")):
        p = sub.add_parser(name, help=f"{name} a file (default output suffix {suffix})")
        p.add_argument("input")
        p.add_argument("-o", "--output", help="output path")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.input):
        print(f"error: no such file: {args.input}", file=sys.stderr)
        return 1
    start = time.time()
    if args.command == "compress":
        out = args.output or args.input + ".huf"
        compress_file(args.input, out)
        ratio = 100 * os.path.getsize(out) / max(1, os.path.getsize(args.input))
        print(f"Compressed {args.input} -> {out} ({ratio:.1f}% of original) in {time.time() - start:.2f}s")
    else:
        out = args.output or args.input + ".orig"
        decompress_file(args.input, out)
        print(f"Decompressed {args.input} -> {out} in {time.time() - start:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
