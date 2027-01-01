// Document viewer: edit + save, and read-aloud through a playback-only
// browser satellite — the same single-speaker path the chat's replay button
// uses. The read-aloud names this tab's satellite in the /speak request, so
// audio reaches exactly this device and never broadcasts to every connected
// satellite.
import { createBrowserSatellite } from './browser-satellite.js';

const action = document.getElementById('document-action');
const speakBtn = document.getElementById('document-speak');
const editor = document.getElementById('document-editor');
const content = document.getElementById('document-content');
const error = document.getElementById('document-error');
const pen = '<path d="m16 3 5 5L8 21H3v-5ZM14 5l5 5"/>';
const save = '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h12l4 4v12a2 2 0 0 1-2 2Z"/><path d="M7 3v6h10V3M7 21v-8h10v8"/>';
const speaker = '<path d="M11 5 6 9H3v6h3l5 4V5Z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.6 5.4a9.5 9.5 0 0 1 0 13.2"/>';
const stopIcon = '<rect x="6.5" y="6.5" width="11" height="11" rx="1.5"/>';
let editing = false;
let speaking = false;
let speakWatch = 0;
let browserPlaying = false;

const satellite = createBrowserSatellite({
  tab: 'document',
  // Driven by scheduled audio, not the server's end marker: this fires when
  // every queued chunk has finished playing. `streamEnded` separates a real
  // finish from a mid-stream pause (synthesis briefly slower than playback) —
  // only the former ends the reading, so a slow chunk can't hang us up early.
  onPlaybackChange: (playing, streamEnded) => {
    browserPlaying = playing;
    if (playing || !speaking) return;
    if (streamEnded) finishSpeaking();
  },
});

const hangUp = () => {
  if (satellite.connected) satellite.disconnect();
};

const finishSpeaking = () => {
  if (!speaking) return;
  setSpeaking(false);
  hangUp();
};

const setEditing = (value) => {
  editing = value;
  editor.hidden = !value;
  content.hidden = value;
  const label = value ? 'Save document' : 'Edit document';
  action.setAttribute('aria-label', label);
  action.title = label;
  action.querySelector('svg').innerHTML = value ? save : pen;
  if (value) editor.focus();
};

action.addEventListener('click', async () => {
  error.hidden = true;
  if (!editing) {
    setEditing(true);
    return;
  }
  action.disabled = true;
  editor.readOnly = true;
  try {
    const response = await fetch(location.pathname, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: editor.value }),
    });
    if (!response.ok) throw new Error(response.status === 401
      ? 'Your session expired. Sign in to Fulloch in another tab, then try saving again.'
      : 'Could not save. Your edits are still here; please try again.');
    const result = await response.json();
    content.innerHTML = result.html;
    setEditing(false);
  } catch (e) {
    error.textContent = e.message || 'Could not save. Please try again.';
    error.hidden = false;
  } finally {
    action.disabled = false;
    editor.readOnly = false;
  }
});

const setSpeaking = (value) => {
  speaking = value;
  const label = value ? 'Stop reading aloud' : 'Read document aloud';
  speakBtn.setAttribute('aria-label', label);
  speakBtn.title = label;
  speakBtn.classList.toggle('speaking', value);
  speakBtn.querySelector('svg').innerHTML = value ? stopIcon : speaker;
  if (!value) clearInterval(speakWatch);
};

// Backstop for the playback callback: if the WebSocket dies mid-read, the
// icon must not stay on "stop" forever. /status is server truth: 'speaking'
// means synthesis/delivery is still running; once it goes quiet and nothing
// is left to play here, finish. 90s covers speak_proactive's 60s wait for a
// busy voice line before generation even begins. Normal completion is
// signalled by onPlaybackChange above.
const watchSpeech = () => {
  clearInterval(speakWatch);
  let heard = false;
  const started = Date.now();
  speakWatch = setInterval(async () => {
    try {
      const response = await fetch('/status');
      if (!response.ok) return;
      const state = (await response.json()).state;
      if (state === 'speaking') { heard = true; return; }
      if (!browserPlaying && (heard || Date.now() - started > 90000)) finishSpeaking();
    } catch { /* transient network hiccup */ }
  }, 1500);
};

// Optional chaining: a stale cached page without the button simply keeps
// its old edit-only behaviour.
speakBtn?.addEventListener('click', async () => {
  error.hidden = true;
  if (speaking) {
    // Stop server-side playback first, while the satellite is still
    // connected and named, then reset the icon and hang up.
    try {
      const response = await fetch('/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(satellite.id ? { satellite_id: satellite.id } : {}),
      });
      if (response.status === 409) {
        error.textContent = 'Another session is using the chat — stop playback there.';
        error.hidden = false;
      }
    } catch { /* the local toggle below always runs */ }
    finishSpeaking();
    return;
  }
  const text = (content.innerText || content.textContent || '').trim();
  if (!text) {
    error.textContent = 'This document has no readable text.';
    error.hidden = false;
    return;
  }
  speakBtn.disabled = true;
  try {
    // Connect the speaker inside the click gesture — iOS only keeps the
    // AudioContext unlocked when resume() happens in one — exactly like the
    // chat's replay button. Playback-only: no microphone is opened.
    if (!(await satellite.connect(true))) throw new Error('speaker connection failed');
    const response = await fetch('/speak', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, emit: false, satellite_id: satellite.id }),
    });
    if (!response.ok) throw new Error(response.status === 429
      ? 'Too many speech requests are pending — try again shortly.'
      : response.status === 401
        ? 'Your session expired. Sign in to Fulloch in another tab, then try again.'
        : 'Could not start reading aloud. Please try again.');
    setSpeaking(true);
    watchSpeech();
  } catch (e) {
    hangUp(); // nothing is playing — release the speaker connection
    error.textContent = e.message || 'Could not start reading aloud. Please try again.';
    error.hidden = false;
  } finally {
    speakBtn.disabled = false;
  }
});

// Leave no phantom satellite behind when the tab goes away.
window.addEventListener('pagehide', () => satellite.disconnect());
