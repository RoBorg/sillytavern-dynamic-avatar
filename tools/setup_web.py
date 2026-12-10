"""Fetch everything the browser auto-rigger needs, for fully offline use afterwards.

Usage:
  .venv/bin/python tools/setup_web.py

Writes:
  vendor/onnxruntime-web/   onnxruntime-web runtime (JS + WASM)
  models/web/*.onnx         the detection models under short names (see MODELS)

Models already in models/hf-cache (from tools/precompute.py) are hard-linked rather than
downloaded again. Nothing here is needed at runtime except the two output folders.
"""
import io
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('HF_HOME', str(ROOT / 'models/hf-cache'))

from huggingface_hub import hf_hub_download  # noqa: E402

ORT_VERSION = '1.31.1'
ORT_FILES = [
    'ort.webgpu.min.mjs',
    'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm',
    'ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm',
    'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm',
]

# short name -> (huggingface repo, file) or a plain URL
MODELS = {
    'head.onnx': ('deepghs/anime_head_detection', 'head_detect_v2.0_s/model.onnx'),
    'face.onnx': ('deepghs/anime_face_detection', 'face_detect_v1.4_s/model.onnx'),
    'eye.onnx': ('deepghs/anime_eye_detection', 'eye_detect_v1.0_s/model.onnx'),
    'booru.onnx': ('deepghs/booru_yolo', 'yolov8s_aa11/model.onnx'),
    'isnetis.onnx': ('skytnt/anime-seg', 'isnetis.onnx'),
    'dwpose.onnx': ('yzd-v/DWPose', 'dw-ll_ucoco_384.onnx'),
    'depth.onnx': ('onnx-community/depth-anything-v2-small', 'onnx/model.onnx'),
    # ailia-models' ONNX export of hysts/anime-face-detector, re-hosted on Hugging Face for CORS.
    'landmarks.onnx': ('RoBorg/anime-face-hrnetv2-onnx', 'anime-face_hrnetv2.onnx'),
}


def link_or_copy(src: Path, dst: Path):
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def setup_ort():
    out = ROOT / 'vendor/onnxruntime-web'
    stamp = out / 'VERSION'
    if stamp.exists() and stamp.read_text().strip() == ORT_VERSION and all((out / f).exists() for f in ORT_FILES):
        print(f'onnxruntime-web {ORT_VERSION}: present')
        return
    url = f'https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz'
    print(f'downloading {url}')
    data = urllib.request.urlopen(url).read()
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        for name in ORT_FILES:
            member = tar.getmember(f'package/dist/{name}')
            (out / name).write_bytes(tar.extractfile(member).read())
    stamp.write_text(ORT_VERSION + '\n')
    print(f'onnxruntime-web {ORT_VERSION}: {len(ORT_FILES)} files')


def setup_models():
    out = ROOT / 'models/web'
    out.mkdir(parents=True, exist_ok=True)
    for name, src in MODELS.items():
        dst = out / name
        if dst.exists():
            print(f'{name}: present')
            continue
        if isinstance(src, str):
            legacy = ROOT / 'models' / Path(src).name   # where the spike put it
            if legacy.exists():
                link_or_copy(legacy, dst)
            else:
                print(f'downloading {src}')
                tmp = dst.with_suffix('.part')
                with urllib.request.urlopen(src) as r, open(tmp, 'wb') as f:
                    shutil.copyfileobj(r, f)
                tmp.rename(dst)
        else:
            repo, file = src
            legacy = ROOT / 'models/depth-anything-v2-small' / file
            path = legacy if 'depth-anything' in repo and legacy.exists() else Path(hf_hub_download(repo, file))
            link_or_copy(path.resolve(), dst)
        print(f'{name}: {dst.stat().st_size / 1e6:.0f} MB')


if __name__ == '__main__':
    setup_ort()
    setup_models()
