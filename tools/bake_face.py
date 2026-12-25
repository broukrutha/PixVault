"""Builds pixvault/web/face.bin, the engraved face on the home page.

    pip install trimesh scipy networkx opencv-python-headless
    python tools/bake_face.py canonical_face_model.obj

The input is MediaPipe's canonical face model (Apache 2.0), a generic face that belongs to nobody:
https://github.com/google-ai-edge/mediapipe/tree/master/mediapipe/modules/face_geometry/data

Layout, little endian: u16 width, height, points, edges; u16 heights; u8 tones; i16 xyz per point; u16 pairs per edge.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter

W, H = 200, 240
X, Y, Z = (-12.5, 12.5), (-15.5, 14.5), (-5.0, 8.0)  # the sheet the face rises out of

EYES = ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
        [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])
UPPER_LIDS = ([33, 246, 161, 160, 159, 158, 157, 173, 133], [263, 466, 388, 387, 386, 385, 384, 398, 362])
BROWS = ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276])
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]


def load(path):
    points, faces = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            points.append([float(v) for v in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(v.split("/")[0]) - 1 for v in line.split()[1:4]])
    return np.array(points), np.array(faces)


def to_px(p, scale=1):
    return np.stack([(p[:, 0] - X[0]) / (X[1] - X[0]) * (W * scale - 1), (Y[1] - p[:, 1]) / (Y[1] - Y[0]) * (H * scale - 1)], 1)


def height_map(points, faces):
    """Highest surface point under each cell, then a smooth slope down to the flat sheet."""
    v, f = points, faces
    for _ in range(3):
        v, f = trimesh.remesh.subdivide_loop(v, f, iterations=1)
    tri = v[f]
    rng = np.random.default_rng(0)
    a, b = rng.random((2, len(f), 24))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    samples = (tri[:, None, 0] + a[..., None] * (tri[:, None, 1] - tri[:, None, 0]) + b[..., None] * (tri[:, None, 2] - tri[:, None, 0])).reshape(-1, 3)
    px = np.rint(to_px(samples)).astype(int)
    z = np.full((H, W), -np.inf)
    np.maximum.at(z, (px[:, 1], px[:, 0]), samples[:, 2])
    inside = np.isfinite(z)
    dist, (iy, ix) = distance_transform_edt(~inside, return_indices=True)
    edge = z[iy, ix]
    fall = np.exp(-((dist / 17) ** 1.7))
    z = np.where(inside, z, Z[0] + (gaussian_filter(edge, 7) - Z[0]) * fall)
    # Melt the rim of the model into the sheet, and leave the features sharp.
    rim = np.clip(1 - np.where(inside, distance_transform_edt(inside), dist) / 11, 0, 1)
    return gaussian_filter(z, 0.9) * (1 - rim) + gaussian_filter(z, 4.5) * rim, inside


def tone_map(points):
    """How light each area is: brows, lashes, irises and lips are what make it read as a portrait."""
    s = 4
    p = to_px(points, s)
    def region(idx, blur, grow=0):
        m = np.zeros((H * s, W * s), np.float32)
        poly = np.rint(p[idx]).astype(np.int32)
        cv2.fillPoly(m, [poly], 1.0)
        if grow:
            cv2.polylines(m, [poly], True, 1.0, grow)
        return cv2.GaussianBlur(m, (0, 0), blur)
    def stroke(idx, width, blur):
        m = np.zeros((H * s, W * s), np.float32)
        cv2.polylines(m, [np.rint(p[idx]).astype(np.int32)], False, 1.0, width, cv2.LINE_AA)
        return cv2.GaussianBlur(m, (0, 0), blur)

    tone = np.full((H * s, W * s), 0.78, np.float32)
    for brow in BROWS:
        tone *= 1 - 0.72 * region(brow, 5)
    for eye, lid in zip(EYES, UPPER_LIDS, strict=True):
        white = region(eye, 1.6)
        tone = tone * (1 - white) + 1.0 * white
        centre = p[eye].mean(0)
        yy, xx = np.mgrid[0 : H * s, 0 : W * s]
        r = np.hypot(xx - centre[0], yy - centre[1] + 2)
        iris = np.clip((21 - r) / 3, 0, 1) * white
        glint = np.clip((5.5 - np.hypot(xx - centre[0] + 7, yy - centre[1] + 9)) / 2, 0, 1) * white
        tone = tone * (1 - 0.86 * iris) + glint
        tone *= 1 - 0.85 * np.clip(stroke(lid, 8, 1.5), 0, 1)
    tone *= 1 - 0.34 * region(LIPS, 3)
    tone *= 1 - 0.8 * np.clip(stroke(MOUTH, 6, 1.8), 0, 1)
    return cv2.resize(np.clip(tone, 0, 1), (W, H), interpolation=cv2.INTER_AREA)


points, faces = load(sys.argv[1])
z, _ = height_map(points, faces)
heights = np.rint((np.clip(z, *Z) - Z[0]) / (Z[1] - Z[0]) * 65535).astype("<u2")
edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0).astype("<u2")
out = Path(__file__).parent.parent / "pixvault/web/face.bin"
out.write_bytes(np.array([W, H, len(points), len(edges)], "<u2").tobytes() + heights.tobytes()
                + np.rint(tone_map(points) * 255).astype("u1").tobytes() + np.rint(points * 1000).astype("<i2").tobytes() + edges.tobytes())
print(out, out.stat().st_size, "bytes,", len(edges), "edges")
