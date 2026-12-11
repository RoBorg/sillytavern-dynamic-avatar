# Dynamic Avatar

Turns a character's flat avatar image into a pseudo-3D animated one. The head and eyes follow the mouse, the face
changes with the chat's mood, the mouth moves while the character talks, and the character reacts to clicks
(jiggle physics included). It is made mostly for anime art.

![Dynamic Avatar in SillyTavern](docs/demo.gif)

## Install into SillyTavern

1. Open **Extensions** (the blocks icon), then **Install extension**.
2. Paste `https://github.com/RoBorg/sillytavern-dynamic-avatar` and install.
3. Reload SillyTavern and open a chat. The avatar appears at the bottom left.

The first avatar downloads the detection models from Hugging Face (about 630 MB, once). Each new avatar then takes
about half a minute to rig, and the rig is cached. After that, everything runs offline in the browser.

Options are under **Extensions → Dynamic Avatar**: follow the mouse, expressions, talking, show background, size,
and re-rig. Drag its grip icon to move it.

Expressions use the **Character Expressions** extension's classifier setting. If that is set to None, a local
classifier is used.

### Development install

Copy the working tree into SillyTavern instead of cloning it:

```
node tools/install-sillytavern.mjs <SillyTavern>/public/scripts/extensions/third-party [--with-models]
```

`--with-models` also copies `models/*.onnx`, so nothing is downloaded. There is no build step.

## Standalone test page

```
node tools/serve.mjs 8765
```

Then open http://127.0.0.1:8765/ and drop in an image. The panel has every tuning control plus model download and
delete. The server sends the cross-origin isolation headers that let rigging use several threads (about 6 s per
image instead of about 20 s).

See [PLAN.md](PLAN.md) for how it works.
