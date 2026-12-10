"""Precompute rig inputs (depth, mask, detections) for images, for use by index.html.

Usage:
  HF_HOME=models/hf-cache .venv/bin/python tools/precompute.py test-avatars/*.png test-avatars/*.jpg

Writes rigs/<stem>/{depth.png, mask.png, detect.json} and rigs/index.json.
All coordinates in detect.json are normalised to 0..1 of the (EXIF-corrected) image.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('HF_HOME', str(ROOT / 'models/hf-cache'))

from imgutils.detect import detect_heads, detect_faces, detect_eyes, detect_with_booru_yolo  # noqa: E402
from imgutils.segment import get_isnetis_mask  # noqa: E402
from imgutils.pose import dwpose_estimate  # noqa: E402

PROC_MAX = 1600     # longest side used for detection
DEPTH_SIDE = 728    # Depth Anything input, multiple of 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

_so = ort.SessionOptions()
_so.log_severity_level = 3
LM = ort.InferenceSession(str(ROOT / 'models/anime-face_hrnetv2.onnx'), _so)
DEPTH = ort.InferenceSession(str(ROOT / 'models/depth-anything-v2-small/onnx/model.onnx'), _so)


def face_landmarks(rgb, box):
    """28-point anime face landmarks (hysts HRNetV2). Returns [[x, y, conf], ...] in pixels."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * 1.25
    src = np.float32([[cx - s / 2, cy - s / 2], [cx + s / 2, cy - s / 2], [cx - s / 2, cy + s / 2]])
    M = cv2.getAffineTransform(src, np.float32([[0, 0], [256, 0], [0, 256]]))
    crop = cv2.warpAffine(rgb, M, (256, 256), flags=cv2.INTER_LINEAR)
    x = ((crop.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    hm = LM.run(None, {'img': x})[0][0]
    pts = []
    for h in hm:
        py, px = divmod(int(h.argmax()), h.shape[1])
        pts.append([(px + 0.5) / h.shape[1] * s + cx - s / 2,
                    (py + 0.5) / h.shape[0] * s + cy - s / 2, float(h.max())])
    return pts


def depth_map(rgb):
    """Relative depth, 0 = far, 1 = near, at image resolution."""
    h, w = rgb.shape[:2]
    sc = DEPTH_SIDE / max(h, w)
    nh, nw = max(14, round(h * sc / 14) * 14), max(14, round(w * sc / 14) * 14)
    x = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    d = DEPTH.run(None, {'pixel_values': x})[0][0]
    lo, hi = np.percentile(d, 0.5), np.percentile(d, 99.5)
    d = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)
    return cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)


def clean_mask(mask, keep_box):
    """Keep only mask components that overlap the main character box."""
    hard = (mask > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hard, 8)
    if n <= 1:
        return mask
    keep = np.zeros_like(hard)
    x0, y0, x1, y1 = [int(v) for v in keep_box]
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    for i in range(1, n):
        if i == biggest or lab[y0:y1, x0:x1][lab[y0:y1, x0:x1] == i].size > 0.3 * stats[i, cv2.CC_STAT_AREA]:
            keep[lab == i] = 1
    keep = cv2.dilate(keep, np.ones((9, 9), np.uint8))
    return mask * keep


def best(dets, near=None):
    """Highest-scoring detection, preferring ones overlapping `near` box."""
    if not dets:
        return None
    def ov(b):
        if near is None:
            return 1
        ix = max(0, min(b[2], near[2]) - max(b[0], near[0]))
        iy = max(0, min(b[3], near[3]) - max(b[1], near[1]))
        return ix * iy / ((b[2] - b[0]) * (b[3] - b[1]) + 1e-6)
    def area(b):
        return (b[2] - b[0]) * (b[3] - b[1])
    return max(dets, key=lambda d: (ov(d[0]) > 0.5, d[2] * area(d[0]) ** 0.25))


def process(path: Path):
    img = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    W, H = img.size
    small = img.copy()
    small.thumbnail((PROC_MAX, PROC_MAX))
    sw, sh = small.size
    rgb = np.array(small)
    t = time.time()

    def nb(b):  # normalise box
        return [b[0] / sw, b[1] / sh, b[2] / sw, b[3] / sh]

    heads = detect_heads(small)
    head = best(heads)
    faces = detect_faces(small)
    face = best(faces, head[0] if head else None)
    eyes = detect_eyes(small)
    booru = detect_with_booru_yolo(small)
    lms = face_landmarks(rgb, face[0]) if face else None
    try:
        poses = dwpose_estimate(small)
    except Exception as e:  # noqa: BLE001
        print('  dwpose failed:', e)
        poses = []

    mask = get_isnetis_mask(small)
    if head or booru:
        boxes = [d[0] for d in ([head] if head else []) + booru]
        kb = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        mask = clean_mask(mask, kb)
    depth = depth_map(rgb)

    out = ROOT / 'rigs' / path.stem
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(depth, 0, 1) * 255).astype(np.uint8)).save(out / 'depth.png')
    Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8)).save(out / 'mask.png')

    pose = None
    if poses:
        kp = poses[0].all
        pose = [[float(x) / sw, float(y) / sh, float(c)] for x, y, c in kp]
    detect = {
        'image': str(path.relative_to(ROOT)),
        'width': W, 'height': H,
        'head': {'box': nb(head[0]), 'score': head[2]} if head else None,
        'face': {'box': nb(face[0]), 'score': face[2]} if face else None,
        'eyes': [{'box': nb(b), 'score': s} for b, _, s in eyes],
        'parts': [{'label': l, 'box': nb(b), 'score': s} for b, l, s in booru],
        'faceLandmarks': [[x / sw, y / sh, c] for x, y, c in lms] if lms else None,
        'pose': pose,
    }
    (out / 'detect.json').write_text(json.dumps(detect, indent=1))
    print(f'{path.name}: {time.time() - t:.1f}s  head={bool(head)} face={bool(face)} eyes={len(eyes)} '
          f'parts={[d[1] for d in booru]}')
    return {'name': path.stem, 'image': detect['image'], 'width': W, 'height': H}


def main():
    paths = [Path(p).resolve() for p in sys.argv[1:]]
    if not paths:
        print(__doc__)
        sys.exit(1)
    index_path = ROOT / 'rigs/index.json'
    index = {e['name']: e for e in (json.loads(index_path.read_text()) if index_path.exists() else [])}
    for p in paths:
        index[p.stem] = process(p)
    index_path.write_text(json.dumps(sorted(index.values(), key=lambda e: e['name']), indent=1))


if __name__ == '__main__':
    main()
