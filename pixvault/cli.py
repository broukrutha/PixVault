"""
cli.py
------
Command-line interface::

    python -m pixvault protect  photo.jpg -o protected.png --method lowkey --strength medium --seal
    python -m pixvault verify   protected.png [--seal protected.png.sha256 | --hash HEX]
    python -m pixvault hash     image.png
    python -m pixvault evaluate --original photo.jpg --protected protected.png [--held-out casia-webface]
    python -m pixvault benchmark images/*.jpeg --methods fawkes lowkey --strength medium --json out.json

Exit codes for ``verify``: 0 unchanged, 1 modified (or invalid signature), 2 no reference.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

from pixvault.config import seal_key_from_env


def _key(args: argparse.Namespace) -> bytes | None:
    return seal_key_from_env(args.key_env) if getattr(args, "key_env", None) else None


def _json_default(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _dump_json(data: Any, path: str) -> None:
    text = json.dumps(data, indent=2, default=_json_default, allow_nan=False)
    if path == "-":
        print(text)
    else:
        Path(path).write_text(text, encoding="utf-8")


def _extractors(device: str, held_out: list[str]) -> tuple[Any, list[Any]]:
    from pixvault.face import FaceExtractor, get_default_extractor

    main = get_default_extractor(device)
    others = [FaceExtractor(device=device, detector=main.detector, pretrained=name) for name in held_out]
    return main, others


def cmd_protect(args: argparse.Namespace) -> int:
    from pixvault.hashing import save_with_hash
    from pixvault.imaging import encode_png, load_image_file
    from pixvault.service import protect_image

    image = load_image_file(args.input)
    result = protect_image(image, args.method, args.strength, device=args.device, seed=args.seed)
    out = Path(args.output)
    if out.suffix.lower() != ".png":
        out = out.with_suffix(".png")
        print(f"Note: writing lossless PNG to {out}")
    if args.seal:
        info = save_with_hash(result.image, out, method=result.method, key=_key(args))
        print(f"Seal written to {info['hash_file']}")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(encode_png(result.image))
    print(result.report_text)
    print(f"Protected image written to {out}")
    if args.json:
        _dump_json(result.report, args.json)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from pixvault.hashing import format_verification_result, verify_image

    expected = args.hash
    if args.seal:
        expected = Path(args.seal).read_text(encoding="utf-8")
    sidecar = None if expected else Path(args.image + ".sha256")
    result = verify_image(args.image, expected=expected, key=_key(args), sidecar_path=sidecar)
    print(format_verification_result(result))
    if result["match"] is None:
        return 2
    return 0 if result["verified"] else 1


def cmd_hash(args: argparse.Namespace) -> int:
    from pixvault.hashing import compute_image_hash
    from pixvault.imaging import load_image_file

    print(compute_image_hash(load_image_file(args.image)))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from pixvault.evaluation import evaluate_pair, format_evaluation
    from pixvault.imaging import load_image_file

    main, others = _extractors(args.device, args.held_out)
    result = evaluate_pair(
        load_image_file(args.original),
        load_image_file(args.protected),
        [main, *others],
        threshold=args.threshold,
        white_box=[main.name],
    )
    print(format_evaluation(result))
    if args.json:
        _dump_json(result, args.json)
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Protect each input with each method and aggregate the evaluation."""
    import numpy as np

    from pixvault.evaluation import evaluate_pair
    from pixvault.imaging import load_image_file
    from pixvault.service import protect_image

    main, others = _extractors(args.device, args.held_out)
    models = [main, *others]
    runs: list[dict[str, Any]] = []
    for path in args.inputs:
        image = load_image_file(path)
        if not main.detect_faces(image):
            print(f"skip {Path(path).name}: no face detected")
            continue
        for method in args.methods:
            result = protect_image(
                image, method, args.strength, device=args.device, extractor=main, seed=args.seed
            )
            ev = evaluate_pair(image, result.image, models, threshold=args.threshold, white_box=[main.name])
            runs.append(
                {
                    "image": Path(path).name,
                    "method": method,
                    "seconds": result.report.get("elapsed_seconds"),
                    "evaluation": ev,
                }
            )
            print(f"{Path(path).name:<20} {method:<9} done in {result.report.get('elapsed_seconds')} s")

    summary: dict[str, Any] = {}
    for method in args.methods:
        rows = [r for r in runs if r["method"] == method]
        if not rows:
            continue
        entry: dict[str, Any] = {
            "images": len(rows),
            "psnr_face_db": round(float(np.mean([r["evaluation"]["face_quality"]["psnr_db"] for r in rows])), 2),
            "ssim_face": round(float(np.mean([r["evaluation"]["face_quality"]["ssim"] for r in rows])), 4),
            "linf_max": int(max(r["evaluation"]["quality"]["linf"] for r in rows)),
            "seconds": round(float(np.mean([r["seconds"] for r in rows])), 1),
        }
        for model in models:
            by_transform: dict[str, list[float]] = {}
            below: dict[str, list[bool]] = {}
            for r in rows:
                for row in r["evaluation"]["models"].get(model.name, {}).get("rows", []):
                    if row["protected_cosine"] is not None:
                        by_transform.setdefault(row["transform"], []).append(row["protected_cosine"])
                    below.setdefault(row["transform"], []).append(row["below_threshold"])
            entry[model.name] = {
                t: {
                    "mean_cosine": round(float(np.mean(v)), 3),
                    "below_threshold": f"{sum(below[t])}/{len(below[t])}",
                }
                for t, v in by_transform.items()
            }
        summary[method] = entry

    print(json.dumps(summary, indent=2))
    if args.json:
        _dump_json(
            {
                "strength": args.strength,
                "threshold": args.threshold,
                "white_box_model": main.name,
                "held_out_models": [m.name for m in others],
                "summary": summary,
                "runs": runs,
            },
            args.json,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    from pixvault.metrics import DEFAULT_MATCH_THRESHOLD
    from pixvault.protectors import PROTECTORS
    from pixvault.service import STRENGTHS

    parser = argparse.ArgumentParser(
        prog="pixvault", description="PixVault: face-privacy protection, evaluation and integrity seals."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("protect", help="protect every face in an image")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True, help="output path (always written as PNG)")
    p.add_argument("--method", default="lowkey", choices=sorted(PROTECTORS))
    p.add_argument("--strength", default="medium", choices=list(STRENGTHS))
    p.add_argument("--seal", action="store_true", help="also write a SHA-256 seal (<output>.sha256)")
    p.add_argument("--key-env", default=None, help="env var holding the seal signing key")
    p.add_argument("--seed", type=int, default=None, help="fix randomness (reproducible output)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", default=None, help="write the full report as JSON ('-' for stdout)")
    p.set_defaults(func=cmd_protect)

    v = sub.add_parser("verify", help="check an image against its seal")
    v.add_argument("image")
    group = v.add_mutually_exclusive_group()
    group.add_argument("--seal", help="seal file (default: <image>.sha256)")
    group.add_argument("--hash", help="expected 64-hex-digit pixel hash")
    v.add_argument("--key-env", default=None, help="env var holding the seal signing key")
    v.set_defaults(func=cmd_verify)

    h = sub.add_parser("hash", help="print the pixel hash of an image")
    h.add_argument("image")
    h.set_defaults(func=cmd_hash)

    for name, func, helptext in (
        ("evaluate", cmd_evaluate, "measure quality and robustness of a protected image"),
        ("benchmark", cmd_benchmark, "protect + evaluate several images and methods"),
    ):
        e = sub.add_parser(name, help=helptext)
        if name == "evaluate":
            e.add_argument("--original", required=True)
            e.add_argument("--protected", required=True)
        else:
            e.add_argument("inputs", nargs="+")
            e.add_argument("--methods", nargs="+", default=["fawkes", "lowkey", "ulixes", "amt_gan", "combined"])
            e.add_argument("--strength", default="medium", choices=list(STRENGTHS))
            e.add_argument("--seed", type=int, default=0)
        e.add_argument("--held-out", nargs="*", default=["casia-webface"], help="extra facenet weights to test transfer")
        e.add_argument("--threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
        e.add_argument("--device", default="cpu")
        e.add_argument("--json", default=None, help="write results as JSON ('-' for stdout)")
        e.set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
