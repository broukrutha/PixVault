"""Check a photo against its seal: python check_hash.py --image photo.png

Kept for scripts written for version 1. New scripts should use `python -m pixvault check`.
Exit codes: 0 same photo, 1 changed, 2 cannot tell.
"""

import argparse
import sys

from pixvault.__main__ import _load, main
from pixvault.seal import pixel_hash

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--hash", help="path to a .seal.json or .sha256 file")
    p.add_argument("--raw-hash", help="a 64-character SHA-256 pixel hash")
    p.add_argument("--print-hash", action="store_true")
    a = p.parse_args()
    if a.print_hash:
        print(pixel_hash(_load(a.image)[0]))
        sys.exit(0)
    extra = ["--hash", a.raw_hash] if a.raw_hash else ["--seal", a.hash] if a.hash else []
    sys.exit(main(["check", a.image, *extra]))
