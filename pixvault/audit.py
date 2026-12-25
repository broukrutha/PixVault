"""Does the cloak work? Ask recognisers, including one the optimiser never saw.

The test is deliberately strict: the protected photo is compared with its own
original, the easiest possible match for a recogniser. Beating that says more than
beating a different photo of the same person would.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from . import engine
from .faces import Face
from .imaging import as_shared


@dataclass(frozen=True)
class Judge:
    model: str
    name: str
    detail: str
    threshold: float  # at or above this, the recogniser says "same person"
    independent: bool


JUDGES = (
    Judge("facenet-casia", "FaceNet, second model", "Trained on different faces. Never seen by the cloak.", 0.40, True),
    Judge("arcface-ir50", "ArcFace", "The encoder family used by common face-swap tools.", 0.30, False),
    Judge("facenet-vggface2", "FaceNet", "A widely used open-source recogniser.", 0.40, False),
)

NEAR = 0.20  # this close above the threshold counts as weakened, not matched
# Newer recognisers are harder to fool than the ones that ship with PixVault. On our benchmark
# portraits, InsightFace (never used here) only stopped matching once ArcFace fell this low.
CLEAR_MARGIN = -0.27


def _outcome(score: float, judge: Judge) -> str:
    if score < judge.threshold:
        return "hidden"
    return "weakened" if score < judge.threshold + NEAR else "matched"


def audit(before: Image.Image, after: Image.Image, found: list[Face]) -> dict:
    """Score every protected face as saved, and again after a simulated upload."""
    shared = as_shared(after)
    people = []
    for face in found:
        rows = []
        for judge in JUDGES:
            score = engine.similarity(before, after, face, judge.model)
            posted = engine.similarity(before, shared, face, judge.model)
            rows.append(
                {
                    "model": judge.model,
                    "name": judge.name,
                    "detail": judge.detail,
                    "independent": judge.independent,
                    "threshold": judge.threshold,
                    "score": round(score, 3),
                    "score_after_upload": round(posted, 3),
                    # Judge the worse of the two: the copy people see is the uploaded one.
                    "outcome": _outcome(max(score, posted), judge),
                }
            )
        people.append({"box": [round(v) for v in face.box], "checks": rows, "verdict": _verdict(rows)})
    order = ("weak", "partial", "good", "strong")
    return {"faces": people, "verdict": min((p["verdict"] for p in people), key=order.index, default="weak")}


def _verdict(rows: list[dict]) -> str:
    """Good needs every recogniser here to fail. Strong needs room to spare for ones we cannot ship."""
    outcomes = {r["model"]: r["outcome"] for r in rows}
    unseen = [outcomes[r["model"]] for r in rows if r["independent"]]
    if all(o == "hidden" for o in outcomes.values()):
        arcface = next(r for r in rows if r["model"] == "arcface-ir50")
        return "strong" if max(arcface["score"], arcface["score_after_upload"]) <= CLEAR_MARGIN else "good"
    if any(o == "matched" for o in unseen) or sum(o == "matched" for o in outcomes.values()) > 1:
        return "weak"
    return "partial"
