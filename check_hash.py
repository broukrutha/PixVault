"""
check_hash.py: verify an image against its SHA-256 seal.

    python check_hash.py --image protected.png
    python check_hash.py --image protected.png --hash protected.png.sha256
    python check_hash.py --image protected.png --raw-hash 3f1a...
    python check_hash.py --image protected.png --print-hash

Exit codes: 0 unchanged, 1 modified (or invalid signature), 2 no reference.
This is a thin wrapper around ``python -m pixvault verify``.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pixvault.cli import main as pixvault_main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check whether an image still matches its SHA-256 seal.")
    parser.add_argument("--image", required=True, help="image to verify")
    parser.add_argument("--hash", default=None, help="seal file (.sha256); default <image>.sha256")
    parser.add_argument("--raw-hash", default=None, help="expected 64-hex-digit pixel hash")
    parser.add_argument("--print-hash", action="store_true", help="only print the image's pixel hash")
    parser.add_argument("--key-env", default=None, help="env var holding the seal signing key")
    args = parser.parse_args(argv)

    if not os.path.exists(args.image):
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 2
    if args.print_hash:
        return pixvault_main(["hash", args.image])
    forwarded = ["verify", args.image]
    if args.raw_hash:
        forwarded += ["--hash", args.raw_hash]
    elif args.hash:
        forwarded += ["--seal", args.hash]
    if args.key_env:
        forwarded += ["--key-env", args.key_env]
    return pixvault_main(forwarded)


if __name__ == "__main__":
    sys.exit(main())
