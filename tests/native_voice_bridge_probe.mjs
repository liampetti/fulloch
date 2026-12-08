// Minimal DOM contract test for dashboard/native voice selection; no audio devices.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

class Element extends EventTarget {
  constructor() {
    super();
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  setAttribute() {}
}

const elements = new Map();
globalThis.document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  },
};
globalThis.localStorage = { getItem() { return null; }, setItem() {} };
const messages = [];
const bridge = { postMessage(message) { messages.push(JSON.parse(message)); } };
globalThis.window = {
  FullochNativeVoice: bridge, setTimeout, clearTimeout, setInterval, clearInterval,
};

const lifetime = await readFile(new URL('../server/static/js/browser-lifetime.js', import.meta.url), 'utf8');
const lifetimeUrl = `data:text/javascript;base64,${Buffer.from(lifetime).toString('base64')}`;
const source = (await readFile(new URL('../server/static/js/browser-satellite.js', import.meta.url), 'utf8'))
  .replace("'./browser-lifetime.js'", `'${lifetimeUrl}'`);
const { createBrowserSatellite } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
const playback = [];
const satellite = createBrowserSatellite({
  onPlaybackChange(value) { playback.push(value); },
});
assert.deepEqual(messages.pop(), { action: 'capabilities' });
elements.get('satellite-btn').dispatchEvent(new Event('click'));
assert.deepEqual(messages.pop(), { action: 'start', conversation: true, area: '', area_name: '' });
bridge.onmessage({ data: JSON.stringify({ state: 'connected:abcdef', conversation: true }) });
assert.equal(satellite.id, 'abcdef');
bridge.onmessage({ data: JSON.stringify({ state: 'speaking' }) });
assert.equal(playback.at(-1), true);
elements.get('satellite-btn').dispatchEvent(new Event('click'));
assert.deepEqual(messages.pop(), { action: 'stop' });
bridge.onmessage({ data: JSON.stringify({ state: 'stopped' }) });
assert.equal(satellite.id, null);
elements.get('satellite-btn').dispatchEvent(new Event('click'));
assert.deepEqual(messages.pop(), { action: 'start', conversation: true, area: '', area_name: '' });
satellite.destroy();
assert.deepEqual(messages.pop(), { action: 'stop' });
