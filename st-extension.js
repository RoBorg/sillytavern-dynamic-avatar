// SillyTavern extension: shows the current character's avatar as a live, pseudo-3D dynamic avatar.
//
// The renderer is index.html in embedded mode (?embed=1), loaded in an iframe so its code and CSS
// stay separate from SillyTavern's. This file only tells it what to do:
//   - which image to show: the current character's avatar (in groups, the last speaker's);
//   - where the mouse is, for gaze;
//   - when the character is "talking" (while a reply streams in);
//   - which expression to show, using Character Expressions' classifier on each new reply.
// The first time an avatar is shown it is rigged in the browser (models download once, ~626 MB),
// and the rig is cached by image hash.

const MODULE = 'dynamicAvatar';
const BASE = new URL('.', import.meta.url);
const FRAME_URL = new URL('index.html?embed=1', BASE).href;
const DEFAULTS = { enabled: true, followMouse: true, expressions: true, talk: true, background: false, size: 75 };

const ctx = () => SillyTavern.getContext();
let settings;
let frame = null, frameReady = false, currentUrl = null;
let expressionsModule = null;   // Character Expressions (for its classifier), if available

// ---------------------------------------------------------------------------
// Talking to the renderer
// ---------------------------------------------------------------------------
function send(msg) {
  if (frame && frameReady) frame.contentWindow.postMessage(msg, location.origin);
}

function sendSettings() {
  send({ type: 'settings', background: settings.background, followMouse: settings.followMouse });
}

// The image to show: the character's avatar, or in a group the last character who spoke.
function currentAvatarFile() {
  const c = ctx();
  if (c.groupId) {
    for (let i = c.chat.length - 1; i >= 0; i--) {
      const m = c.chat[i];
      if (!m.is_user && !m.is_system && m.original_avatar) return m.original_avatar;
    }
    const group = c.groups.find((g) => g.id === c.groupId);
    return group?.members?.[0] ?? null;
  }
  if (c.characterId === undefined || c.characterId === null) return null;
  return c.characters[c.characterId]?.avatar ?? null;
}

function characterName(file) {
  return ctx().characters.find((x) => x.avatar === file)?.name || file;
}

function updateAvatar({ force = false } = {}) {
  if (!settings.enabled) return;
  const file = currentAvatarFile();
  const holder = document.getElementById('dynamicAvatarHolder');
  holder.classList.toggle('dynamic-avatar-empty', !file);
  if (!file) { currentUrl = null; setStatus('No character selected.'); return; }
  const url = `/characters/${encodeURIComponent(file)}`;
  if (url === currentUrl && !force) return;
  currentUrl = url;
  send({ type: 'load', url, name: characterName(file) });
}

// ---------------------------------------------------------------------------
// SillyTavern events
// ---------------------------------------------------------------------------
let talkTimer = 0, streamedThisGeneration = false;

function talk(ms) {
  if (!settings.talk) return;
  send({ type: 'talk', on: true });
  clearTimeout(talkTimer);
  talkTimer = setTimeout(() => send({ type: 'talk', on: false }), ms);
}

function stopTalking() {
  clearTimeout(talkTimer);
  send({ type: 'talk', on: false });
}

async function classify(text) {
  if (!settings.expressions || !text) return;
  const es = ctx().extensionSettings;
  if (!es.expressions || !expressionsModule?.getExpressionLabel) return;   // Character Expressions never initialised
  // Use Character Expressions' classifier; if it is set to "None" (common without sprites), use
  // SillyTavern's built-in local classifier, which is free and runs on the SillyTavern server.
  const NONE = 99, LOCAL = 0;
  const api = es.expressions.api === NONE ? LOCAL : es.expressions.api;
  try {
    const label = await expressionsModule.getExpressionLabel(text, api);
    if (label) send({ type: 'expression', label });
  } catch (err) {
    console.warn('[Dynamic Avatar] expression classification failed', err);
  }
}

// A reply finished rendering: classify it, lip-flap if it was not streamed, and switch the
// avatar if a different group member spoke.
async function onCharacterMessage(messageId) {
  const msg = ctx().chat[messageId];
  if (!msg || msg.is_user || msg.is_system) return;
  updateAvatar();
  if (!streamedThisGeneration) talk(Math.min(8000, Math.max(1000, (msg.mes || '').length * 25)));
  streamedThisGeneration = false;
  await classify(msg.mes);
}

// Expressions set elsewhere (e.g. /expression-set, or Character Expressions classifying for its sprites).
let lastSeenExpression = '';
function pollExpressionsModule() {
  if (!settings.enabled || !settings.expressions || !expressionsModule?.lastExpression) return;
  const label = expressionsModule.lastExpression[ctx().name2];
  if (label && label !== lastSeenExpression) {
    lastSeenExpression = label;
    send({ type: 'expression', label });
  }
}

// Gaze follows the mouse anywhere in the window, in the frame's own coordinates.
let pointerPending = null;
function onPointerMove(e) {
  if (!settings.enabled || !settings.followMouse || !frame) return;
  const first = !pointerPending;
  pointerPending = { x: e.clientX, y: e.clientY };
  if (!first) return;
  requestAnimationFrame(() => {
    const r = frame.getBoundingClientRect();
    send({ type: 'pointer', x: pointerPending.x - r.left, y: pointerPending.y - r.top, inside: true });
    pointerPending = null;
  });
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------
function setStatus(text) {
  const el = document.getElementById('dynamic_avatar_status');
  if (el) el.textContent = text;
}

function applyLayout() {
  const holder = document.getElementById('dynamicAvatarHolder');
  holder.style.setProperty('--dynamic-avatar-size', `${settings.size}vh`);
  holder.hidden = !settings.enabled;
}

function createHolder() {
  const holder = document.createElement('div');
  holder.id = 'dynamicAvatarHolder';
  holder.className = 'dynamic-avatar-holder';
  holder.innerHTML = '<div id="dynamicAvatarHolderheader" class="fa-solid fa-grip drag-grabber"></div>';
  frame = document.createElement('iframe');
  frame.id = 'dynamicAvatarFrame';
  frame.title = 'Dynamic avatar';
  frame.src = FRAME_URL;
  holder.appendChild(frame);
  document.body.appendChild(holder);
}

function createSettings() {
  const html = `
  <div class="dynamic-avatar-settings">
    <div class="inline-drawer">
      <div class="inline-drawer-toggle inline-drawer-header">
        <b>Dynamic Avatar</b>
        <div class="inline-drawer-icon fa-solid fa-circle-chevron-down down"></div>
      </div>
      <div class="inline-drawer-content">
        <label class="checkbox_label"><input type="checkbox" data-key="enabled"> Show dynamic avatar</label>
        <label class="checkbox_label"><input type="checkbox" data-key="followMouse"> Follow the mouse</label>
        <label class="checkbox_label"><input type="checkbox" data-key="expressions"> Expressions (Character Expressions' classifier, or the local one if that is set to None)</label>
        <label class="checkbox_label"><input type="checkbox" data-key="talk"> Move mouth while replying</label>
        <label class="checkbox_label"><input type="checkbox" data-key="background"> Show the image background</label>
        <label for="dynamic_avatar_size">Size: <span id="dynamic_avatar_size_value"></span>% of screen height</label>
        <input type="range" id="dynamic_avatar_size" data-key="size" min="20" max="100" step="5">
        <div class="flex-container">
          <div id="dynamic_avatar_rerig" class="menu_button" title="Detect the face and body again for this avatar">Re-rig avatar</div>
        </div>
        <small id="dynamic_avatar_status"></small>
        <small class="dynamic-avatar-hint">The first rig downloads the detection models once (~626 MB) and takes up to half a minute; after that each avatar's rig is cached.</small>
      </div>
    </div>
  </div>`;
  const root = document.getElementById('extensions_settings2') || document.getElementById('extensions_settings');
  root.insertAdjacentHTML('beforeend', html);
  const box = root.querySelector('.dynamic-avatar-settings');
  for (const input of box.querySelectorAll('[data-key]')) {
    const key = input.dataset.key;
    if (input.type === 'checkbox') input.checked = !!settings[key];
    else input.value = settings[key];
    input.addEventListener('input', () => {
      settings[key] = input.type === 'checkbox' ? input.checked : Number(input.value);
      ctx().saveSettingsDebounced();
      onSettingChanged(key);
    });
  }
  document.getElementById('dynamic_avatar_size_value').textContent = settings.size;
  document.getElementById('dynamic_avatar_rerig').addEventListener('click', () => send({ type: 'rerig' }));
}

function onSettingChanged(key) {
  document.getElementById('dynamic_avatar_size_value').textContent = settings.size;
  applyLayout();
  sendSettings();
  if (key === 'enabled' && settings.enabled) { currentUrl = null; updateAvatar(); }
  if (key === 'talk' && !settings.talk) stopTalking();
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
async function init() {
  const es = ctx().extensionSettings;
  es[MODULE] = Object.assign({}, DEFAULTS, es[MODULE]);
  settings = es[MODULE];

  // Listen before the frame exists: it says 'ready' as soon as it has booted, which can be before
  // the imports below finish. The 'hello' on load covers a frame that booted before we listened.
  addEventListener('message', (e) => {
    if (e.source !== frame?.contentWindow || e.data?.source !== 'dynamic-avatar') return;
    if (e.data.type === 'ready') {
      if (frameReady) return;   // both the boot message and the answer to 'hello' arrived
      frameReady = true;
      sendSettings();
      currentUrl = null;
      updateAvatar();
    } else if (e.data.type === 'status') {
      setStatus(e.data.text);
    } else if (e.data.type === 'hover') {
      // Over the character: let the frame take clicks (poke / bounce). Elsewhere clicks pass through.
      frame.classList.toggle('dynamic-avatar-hover', !!e.data.over);
    }
  });
  createHolder();
  frame.addEventListener('load', () => frame.contentWindow.postMessage({ type: 'hello' }, location.origin));
  createSettings();
  applyLayout();

  try {
    const { dragElement } = await import('../../../RossAscends-mods.js');
    const { loadMovingUIState } = await import('../../../power-user.js');
    dragElement($('#dynamicAvatarHolder'));
    loadMovingUIState();
  } catch (err) {
    console.warn('[Dynamic Avatar] dragging unavailable', err);
  }
  try {
    expressionsModule = await import('../../expressions/index.js');
  } catch (err) {
    console.warn('[Dynamic Avatar] Character Expressions not available; expressions disabled', err);
  }

  document.addEventListener('pointermove', onPointerMove, { passive: true });
  document.addEventListener('pointerleave', () => send({ type: 'pointer', x: 0, y: 0, inside: false }));

  const { eventSource, eventTypes } = ctx();
  eventSource.on(eventTypes.CHAT_CHANGED, () => {
    lastSeenExpression = '';
    send({ type: 'expression', label: 'neutral' });
    stopTalking();
    updateAvatar();
  });
  eventSource.on(eventTypes.CHARACTER_EDITED, () => updateAvatar({ force: true }));
  eventSource.on(eventTypes.GENERATION_STARTED, () => { streamedThisGeneration = false; });
  eventSource.on(eventTypes.STREAM_TOKEN_RECEIVED, () => { streamedThisGeneration = true; talk(600); });
  eventSource.on(eventTypes.GENERATION_STOPPED, stopTalking);
  eventSource.on(eventTypes.CHARACTER_MESSAGE_RENDERED, onCharacterMessage);
  setInterval(pollExpressionsModule, 500);
}

jQuery(async () => {
  try {
    await init();
  } catch (err) {
    console.error('[Dynamic Avatar] failed to start', err);
  }
});
