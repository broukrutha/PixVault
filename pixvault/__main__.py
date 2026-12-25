"""Command line: python -m pixvault {serve,protect,check}"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from threading import Timer

from . import __version__, config


def _load(path: str):
    from . import imaging

    try:
        return imaging.decode(Path(path).read_bytes())
    except (OSError, imaging.ImageError) as exc:
        sys.exit(f"{path}: {exc}")


def serve(open_browser: bool = False, port: int | None = None) -> None:
    import uvicorn

    from .api import create_app

    port = port or config.PORT
    shown = "localhost" if config.HOST in ("127.0.0.1", "0.0.0.0", "::1") else config.HOST
    print(f"PixVault {__version__} is running at http://{shown}:{port}")
    if config.HOST not in ("127.0.0.1", "::1", "localhost"):
        print("Warning: anyone on your network can reach this. It has no login.")
    if open_browser:
        Timer(1.0, webbrowser.open, [f"http://localhost:{port}"]).start()
    uvicorn.run(create_app(), host=config.HOST, port=port, log_level="warning")


def protect(args: argparse.Namespace) -> int:
    from . import audit, engine, imaging, models, seal

    img, meta = _load(args.image)
    out = Path(args.output) if args.output else Path(args.image).with_name(Path(args.image).stem + "_protected.png")
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        sys.exit("The output must end in .png or .jpg.")
    try:
        for name in models.missing_weights():
            models.fetch(name, print)
        result, found = engine.cloak(img, args.method, args.strength, progress=lambda p, s: print(f"\r{s}: {p:4.0%}", end="", flush=True))
    except (engine.NoFaceError, models.ModelError) as exc:
        sys.exit(f"\n{exc}")
    print()
    checks = audit.audit(img, result, found)
    out.write_bytes(imaging.encode(result, "PNG" if out.suffix.lower() == ".png" else "JPEG"))
    saved, _ = _load(str(out))
    record = seal.create(saved, {"method": args.method, "strength": args.strength}, [list(f.box) for f in found])
    sidecar = Path(str(out) + ".seal.json")
    sidecar.write_text(json.dumps(record, indent=1), encoding="utf-8")
    for i, person in enumerate(checks["faces"], 1):
        print(f"Face {i}: {person['verdict']} protection")
        for c in person["checks"]:
            print(f"  {c['name']:<22} {c['outcome']:<9} similarity {c['score']:.2f}, {c['score_after_upload']:.2f} after upload (same person at {c['threshold']:.2f})")
    if meta.found:
        print("Removed from the file: " + ", ".join(meta.found))
    print(f"Saved {out} and {sidecar.name}")
    return 0 if checks["verdict"] != "weak" else 3


def check(args: argparse.Namespace) -> int:
    """Exit codes: 0 same photo, 1 changed, 2 cannot tell."""
    from . import faces, report, seal

    img, _ = _load(args.image)
    try:
        if args.original:
            original, _ = _load(args.original)
            result = seal.check_against_photo(img, original, faces.detect(original))
        else:
            source = args.seal
            if not source and not args.hash:
                source = next((s for s in (args.image + ".seal.json", args.image + ".sha256") if Path(s).exists()), None)
            if not source and not args.hash:
                print("No seal was found next to this image. Pass --seal or --original.")
                return 2
            record = seal.read(args.hash.encode() if args.hash else Path(source).read_bytes())
            result = seal.check(img, record)
    except (seal.SealError, OSError) as exc:
        print(exc)
        return 2
    for line in report.findings(result.as_dict()):
        print(line)
    return {"exact": 0, "resaved": 0, "edited": 1, "different": 1}.get(result.verdict, 2)


def main(argv: list[str] | None = None) -> int:
    from .engine import METHODS, STRENGTHS

    p = argparse.ArgumentParser(prog="pixvault", description="Cloak faces, seal photos, and check copies. Everything runs on this computer.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command")
    s = sub.add_parser("serve", help="open the web app (default)")
    s.add_argument("--port", type=int)
    s.add_argument("--open", action="store_true", help="open a browser window")
    s = sub.add_parser("protect", help="cloak the faces in a photo")
    s.add_argument("image")
    s.add_argument("-o", "--output")
    s.add_argument("--method", choices=list(METHODS), default="combined")
    s.add_argument("--strength", choices=list(STRENGTHS), default="medium")
    s = sub.add_parser("check", help="compare a copy with a seal or the original")
    s.add_argument("image")
    s.add_argument("--seal")
    s.add_argument("--original")
    s.add_argument("--hash", help="a SHA-256 pixel hash")
    args = p.parse_args(argv)
    if args.command == "protect":
        return protect(args)
    if args.command == "check":
        return check(args)
    serve(getattr(args, "open", False), getattr(args, "port", None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
