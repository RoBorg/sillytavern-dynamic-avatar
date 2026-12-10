# Dynamic Avatar — Plan

Goal: turn a single flat image (mostly anime/illustrated, some photos; headshot to full body)
into a pseudo-3D animated avatar: head/eyes follow the mouse, facial expressions, idle life,
and jiggle physics on soft regions. Standalone first, SillyTavern extension later.
Must work fully offline.

## Core approach: 2.5D mesh warping (Live2D-style)

- Image is rendered on a dense triangle grid in WebGL2. All motion = vertex displacement in the
  vertex shader + small depth-based parallax.
- **Rig stage** (one-off, per image): the user places a handful of points/shapes; we derive
  region weight maps and a proxy depth field. Saved as JSON (+ optional PNG maps), cached in
  IndexedDB, exportable.
- **Runtime stage** (per frame): springs/physics update a few dozen parameters, uploaded as
  uniforms; shader does the rest.

## Auto-rig first, editor for fixes

Test set (test-avatars/) is mostly anime and shows that we can't assume a normal frontal face:
- eyes hidden by bangs (3.png), eyes drawn closed (2.png, 4.png), mouth drawn open (4.png)
- head tilted down (2.png), low camera angles (4.png, 7.png), rear view with no face (7.png)
- hands resting on a jiggle region (3.png) — must move with it
- static UI overlay baked into the image (2.png "REC" frame) — must not deform

Photo-trained detectors (MediaPipe) do badly on anime, so we use anime-trained ONNX models,
run in the browser with onnxruntime-web (vendored, offline):

| Model | Source | Size (approx) | Gives us |
|---|---|---|---|
| Character mask | skytnt/anime-seg `isnetis.onnx` (ISNet) | 176 MB (fp16 ~88) | silhouette → what moves, background plate |
| Head boxes | deepghs/imgutils head_detect (YOLOv8) | 12–45 MB | head region, works on rear views |
| Face boxes | deepghs/anime_face_detection (YOLOv8) | 43 MB | is a face visible? crop for landmarks |
| Face landmarks | hysts anime-face-detector HRNetV2, 28 pts | 37 MB (ONNX from ailia-models) | jaw, brows, eyes, nose, mouth |
| Eyes | deepghs/anime_eye_detection (YOLOv8, 1 class) | 12–45 MB | eyes visible vs hidden |
| Body parts | deepghs/booru_yolo (YOLOv8; head, bust, shld, belly, butt, hip, NSFW variants…) | 12–45 MB | jiggle regions + parents directly |
| Depth | Depth Anything V2 Small | ~25–100 MB | real depth for head turn/parallax |
| Pose (optional) | DWPose / RTMW ONNX | ~130 MB + detector | shoulders, hips, hands — anime accuracy unverified |

Pipeline: drop image → run models (a few seconds, once) → build rig → cache it. The rig editor
stays, but only for correcting/adding things the detectors missed. Proxy-shape depth (ellipsoids
from the rig) is the fallback when ML depth is unavailable or poor.

Every feature is optional per rig: no face → no expressions; eyes drawn closed → no blink/open.

### Spike results (2026-12-10, all 7 test images, ~1 s/image CPU in Python)

- Head detector (head_detect_v2.0_s): found the head in all 7, including the rear view. Keep.
- Face detector (face_detect_v1.4_s): correct on 6/6 faces, none on rear view. Keep (crop for landmarks).
  Small false positives on background objects (1.png clock) → take the box overlapping the head box.
- hysts landmarks: ONNX already available from ailia-models (no export needed). Good on 1,2,4,5,6;
  on 3.png (eyes under bangs) it guesses, with lower confidence (0.63 vs ~0.88). Keep.
- Eye detector: finds closed eyes too, so it says "eyes visible", not "eyes open"; correctly none on 3.png.
  Keep for visibility; open/closed from landmark eye height/width ratio.
- booru_yolo (yolov8s_aa11): head/bust/belly/butt boxes correct everywhere. Boxes cover both
  sides, so L/R soft bodies are split using depth-map peaks inside the box. Keep.
- anime-seg (isnetis): clean silhouettes; occasional extra blobs (clock, sofa, desk) → keep the
  largest connected component touching the person box. Keep.
- Depth Anything V2 Small: excellent on all, shows breast/butt/face volumes clearly. Keep — this
  replaces proxy-ellipsoid depth as primary.
- DWPose (body+hands+face, no YOLOX; crop from person/mask box): surprisingly good on anime —
  shoulders, neck, hips, hands (e.g. hands on chest in 3.png). Rear view: shoulders only. Keep.
- Person detector (99 MB): redundant with the mask. Drop.

Model sizes fp32: isnetis 168, DWPose 129, depth 95, head/face/eye/booru 43 each, landmarks 37
≈ 600 MB. Plan: fp16 conversions and nano variants where quality holds → target ~300 MB.

Open: booru_yolo has no stated licence (fine for personal use). Model input sizes / pre- and
post-processing to be ported from imgutils to JS.

## Rig contents

| Element | Input | Used for |
|---|---|---|
| Head | ellipse (centre, size, tilt) + optional hair lasso | head turn region, depth sphere |
| Neck pivot | point | rotation pivot, falloff into body |
| Eyes L/R | ellipse each + iris point | eye tracking, blink, eye shape |
| Brows L/R | 3-point curve each | brow raise/lower |
| Mouth | corners + upper/lower lip points | smile/frown, open, talk |
| Torso | shoulder L/R, hip L/R points | body sway, breathing, physics anchor |
| Soft bodies | ellipses tagged breast/butt/thigh/belly/cheek/hair, with parent | jiggle |
| Hair strands | 2–4 point chains | secondary sway |
| Pin mask | brush / rect | never deform (UI overlays, frame edges) |

Each element gets a soft falloff so deformations blend smoothly.

## Runtime features

1. **Head look-around** — mouse → target yaw/pitch, clamped ~±15–20°. Head-region vertices
   rotate around the neck pivot using proxy depth (nose moves more than ears), fading through
   the neck; torso follows ~20%. Critically damped springs for smoothing.
2. **Eye tracking** — iris shifts within eye ellipse, independent of head (big perceived life).
   Skipped if eyes are closed/hidden.
3. **Idle** — breathing (chest/shoulder rise), blinks, small sway, micro-saccades.
4. **Expressions** — parameter set: browL/R up/down, eyeOpenL/R, eyeSmile, mouthSmile,
   mouthOpen, mouthWide, cheekRaise. Presets (neutral, happy, sad, angry, surprised, smug,
   embarrassed…) are weighted mixes, crossfaded.
   - Blink (anime-friendly): squash eye region + draw a procedural closed-eye lash curve over
     skin colour sampled below the eye.
   - Mouth open: procedural dark interior (teeth/tongue hint) under a mouth mask, lips warped apart.
5. **Jiggle physics** — each soft body is a 2D spring-damper (mass, stiffness, damping, max
   offset) anchored to its parent (torso/hips/head). Parent motion (sway, breathing, head turn,
   click-to-bounce test) drives it; offset applied as radial-falloff displacement with slight
   squash/stretch. Left/right bodies get slightly different params for natural asymmetry.
   Hair chains = 2–3 linked springs.

## Disocclusion

Head turns reveal pixels behind the head. Mitigations: angle clamp; draw over a background
plate filled with a push-pull (mip) fill under the head/hair region; slight edge extension.

## Offline / packaging

- Zero CDN. Renderer is plain WebGL2 + vanilla JS.
- ML: onnxruntime-web 1.31.1 committed in `vendor/` (~29 MB). The eight models (626 MB) are
  downloaded from Hugging Face on first use at pinned revisions, size- and SHA-256-checked,
  and kept in Cache Storage (persistent storage requested), so rigging is offline afterwards.
  A local `models/*.onnx` copy is used instead when present (offline installs, tests).
- Needs serving over http (module worker, fetch): any static server, or SillyTavern itself.
  `tools/serve.mjs` (Node, no dependencies) adds cross-origin isolation for threaded WASM.
- No Python anywhere.
- Viewer still works from `file://` with a previously saved rig, no models needed.
- Respect EXIF orientation when loading photos (createImageBitmap with imageOrientation: 'from-image').

## Build phases

0. **Detector spike** — run each model on the test images (Python + onnxruntime, scratch only),
   render overlays, decide which models earn their place.
1. **Viewer skeleton** ✅ — WebGL2 grid mesh, two layers (character over a filled background plate), mouse parallax from depth (originally precomputed in Python, now from the browser auto-rig), debug views + detection overlay.
2. **Auto-rig in browser** ✅ — `autorig-worker.js` runs all eight models with onnxruntime-web in a module worker (multi-threaded WASM when served cross-origin isolated by `tools/serve.mjs`: ~5–6 s per image, ~20 s single-threaded). Ports of the imgutils pre/post-processing matched the (since removed) Python precompute on all 7 test images (boxes within ~1 px, mask IoU ≥ 0.997, depth diff < 0.5 %, identical rigs). The DWPose person box comes from the mask's extent instead of a separate person detector. Results cached in IndexedDB by image SHA-256; a bare dropped image is shown at once and rigged in the background; "Download rig" saves detect.json/depth.png/mask.png. WebGPU is opt-in (experimental): it matched WASM in a software-GPU test except HRNet landmarks, which drift, so landmarks always run on WASM.
3. **Rig editor** — overlay of detected elements, drag to fix, add missing ones, pin brush.
4. **Head turn + eye tracking + idle** ✅ (rig derived in JS from precomputed detections) — head rotates around the neck pivot using depth, eyes shift the iris texture inside landmark eye ellipses (only if visible + open), torso lean/lift around hips, breathing, idle wander + saccades.
5. **Jiggle physics** ✅ — soft bodies placed at fixed fractions of booru_yolo boxes (depth-peak search was unreliable), skipped when centre-vs-rim depth bulge < 0.012 (flat chests); spring-damper driven by torso acceleration (gain 3), squash/stretch, bounce button + click-to-poke, per-body toggles.
6. **Expressions** ✅ — 15 channels (brows raise/tilt, blink, eye-smile lids, smile/frown per side, mouth open/wide, blush, gaze) blended smoothly; presets neutral/happy/sad/angry/surprised/smug/embarrassed; auto-blink with a painted closed eye for full closure; talk mouth flap. Mouth opening is disabled when the art already has an open mouth; eyes and brows only animate when detected (hidden or closed eyes are left alone).
7. **SillyTavern extension** (in progress) — repo root is the extension (`manifest.json`, `st-extension.js/.css`); it shows `index.html?embed=1` in a transparent iframe (own JS/CSS scope, postMessage API: load, pointer, talk, expression, settings, rerig). Shows the current character's avatar (group: last speaker), rigged in the browser (single-threaded there, ~25 s first time; SillyTavern doesn't send COEP) and cached. Gaze follows the mouse across the whole window; mouth flaps while a reply streams (or for a length-based time when not streamed); each new reply is classified with Character Expressions' `getExpressionLabel` (local classifier if that is set to None) and mapped to a preset. Draggable with MovingUI; size and toggles in the extension settings. Dev install: `node tools/install-sillytavern.mjs <extensions folder>`. Still to do: TTS-driven mouth, per-character settings.

## Files

- `index.html` — the app
- `autorig-worker.js` — in-browser detection (onnxruntime-web)
- `vendor/onnxruntime-web/` — the ONNX runtime (committed, MIT)
- `manifest.json`, `st-extension.js`, `st-extension.css` — the SillyTavern extension
- `tools/install-sillytavern.mjs` — copy the extension into a SillyTavern extensions folder
- `tools/serve.mjs` — local server with cross-origin isolation headers: `node tools/serve.mjs`
- `models/` — optional local copy of the models (gitignored)
- `test-avatars/`, `rigs/` — sample images and rigs saved for them by the old Python tool (gitignored; the
  test-image list reads `rigs/index.json` when present)
