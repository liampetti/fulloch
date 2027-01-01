import { $, postJSON, el } from './setup-common.js';
import { escapeHtml as esc } from './setup-models.js';

const summary = data => `${data.speakers.length} speaker${data.speakers.length === 1 ? '' : 's'}` +
  (data.playlists == null ? '' : ` · ${data.playlists} playlist${data.playlists === 1 ? '' : 's'}`);
const label = p => [p.name, p.room, !p.available && 'Unavailable'].filter(Boolean).join(' · ');
const help = 'Optional: add the Music Assistant integration in Home Assistant → Devices & services, then connect providers and speakers in Music Assistant.';

export function wizardMusic(state) {
  const root = $('wizard-music'), ha = state.sel.ha;
  const status = root.querySelector('[role=status]'), choices = root.querySelector('.music-choices');
  const check = root.querySelector('button');
  let generation = 0;
  function reset() {
    generation++;
    delete ha.player;
    choices.replaceChildren();
    check.disabled = !ha.url;
    status.textContent = 'Connect Home Assistant to discover music automatically. You can also continue without it.';
  }
  async function discover(event) {
    if (!ha.url || !(ha.token || state.schema.credentials?.ha_token)) {
      if (event) status.textContent = 'Enter a Home Assistant URL and token to check the connection.';
      return;
    }
    const seq = ++generation;
    check.disabled = true;
    status.textContent = 'Checking Home Assistant and looking for speakers…';
    try {
      const res = await postJSON('/setup/music/discover', { url: ha.url, token: ha.token });
      const data = await res.json();
      if (seq !== generation || !root.isConnected) return;
      if (!res.ok) throw new Error(data.detail);
      choices.replaceChildren();
      status.textContent = 'Home Assistant connected. ' + (data.speakers.length
        ? `Music Assistant detected · ${summary(data)}` : `No Music Assistant speakers found. ${help}`);
      if (!data.speakers.length) return;
      const select = el('<select id="wizard-speaker"><option value="">Automatic</option></select>');
      const saved = ha.player ?? state.schema.fields.find(f => f.path === 'home_assistant.music_entity')?.value;
      for (const p of data.speakers.filter(p => !p.restricted)) {
        const option = new Option(label(p), p.id);
        option.disabled = !p.available;
        select.add(option);
        if (saved === p.id || saved === p.name) select.value = p.id;
      }
      if (saved && !select.value) select.add(new Option('Keep existing setting', saved, true, true));
      select.addEventListener('change', () => { ha.player = select.value; });
      choices.append(el('<label for="wizard-speaker">Default speaker</label>'), select);
    } catch (error) {
      if (seq === generation) status.textContent = `${error.message} You can continue and retry in Settings.`;
    } finally { if (seq === generation) check.disabled = false; }
  }
  for (const input of [$('ha-url'), $('ha-token')]) input.addEventListener('input', reset);
  $('ha-token').addEventListener('change', discover);
  check.addEventListener('click', discover);
  check.disabled = !ha.url;
  discover();
}

export function speakerSettings(field) {
  const root = $('music-settings'), body = root.querySelector('.music-choices');
  const status = root.querySelector('[role=status]'), refresh = root.querySelector('button');
  const keys = ['music_entity', 'music_everywhere', 'music_explicit_only'];
  const read = () => Object.fromEntries(keys.map(k => [k, field(`home_assistant.${k}`) || '']));
  let draft = read(), data, version = 0;
  const restricted = () => draft.music_explicit_only.split(',').map(p => p.trim()).filter(Boolean);
  const canonical = id => data.aliases[id] || id;
  const name = id => data.speakers.find(p => p.id === id)?.name || 'No match';
  const saved = k => (draft[k] === field(`home_assistant.${k}`) && data.configured[k]) || draft[k];
  function table() {
    const rows = [{id: '', name: 'Automatic', available: true}, ...data.speakers];
    for (const k of keys.slice(0, 2)) {
      if (!rows.some(p => p.id === saved(k))) rows.push({id: saved(k), name: 'Saved speaker', available: false});
    }
    const table = el(`<table class="speaker-table"><thead><tr>
      <th>Speaker</th><th>Default</th><th>Everywhere</th><th>Only when named</th>
      </tr></thead><tbody></tbody></table>`);
    const controls = [];
    function sync() {
      const blocked = new Set(restricted().map(canonical));
      const selected = rows.filter(p => p.id && keys.slice(0, 2).some(k => saved(k) === p.id));
      for (const {control, p, check} of controls) {
        control.checked = check ? blocked.has(p.id) : saved(control.name) === p.id;
        control.disabled = check ? selected.some(s => s === p || s.members?.includes(p.id))
          : !p.available || blocked.has(p.id) || p.members?.some(id => blocked.has(id)) || false;
      }
    }
    for (const p of rows) {
      const row = table.tBodies[0].insertRow();
      const cell = row.insertCell();
      cell.textContent = p.name;
      cell.append(el(`<small>${esc([p.room, !p.available && 'Unavailable'].filter(Boolean).join(' · '))}</small>`));
      for (const [index, key] of keys.entries()) {
        const td = row.insertCell(), check = index === 2;
        if (check && !p.id) continue;
        const control = document.createElement('input');
        control.type = check ? 'checkbox' : 'radio';
        control.name = key;
        control.setAttribute('aria-label', `${table.rows[0].cells[index + 1].textContent}: ${p.name}`);
        control.addEventListener('change', () => {
          if (check) {
            const ids = restricted().filter(id => canonical(id) !== p.id);
            if (control.checked) ids.push(p.id);
            draft[key] = ids.join(', ');
          } else draft[key] = p.id;
          sync();
          body.querySelector('.music-test p').textContent = '';
        });
        td.append(control);
        controls.push({control, p, check});
      }
    }
    sync();
    return table;
  }
  function render() {
    const test = el(`<div class="music-test">
      <label for="music-destination">Test routing without playing audio</label>
      <div><input id="music-destination" type="text" placeholder="Optional speaker or room">
      <button type="button">Test routing</button></div><p role="status" class="help"></p></div>`);
    test.querySelector('button').onclick = async () => {
      const note = test.querySelector('p'), destination = test.querySelector('input').value.trim();
      note.textContent = 'Checking…';
      try {
        const r = await postJSON('/setup/music/test', { ...draft, destination });
        if (!r.ok) throw new Error();
        const routes = await r.json();
        note.textContent = `Default: ${name(routes.default)} · Everywhere: ${name(routes.everywhere)}` +
          (destination ? ` · ${destination}: ${name(routes.destination)}` : '');
      } catch { note.textContent = 'Could not check routing.'; }
    };
    const diagnostics = el(`<details class="advanced"><summary>Music diagnostics</summary>
      <p class="help">Last discovery: ${data.refreshed ? new Date(data.refreshed * 1000).toLocaleString() : 'Never'}<br>
      Saved routes: Default → ${esc(name(data.routes.default))} · Everywhere → ${esc(name(data.routes.everywhere))}<br>
      Supported actions: ${esc(data.actions.join(', ') || 'None')}</p></details>`);
    for (const p of data.speakers) diagnostics.append(el(`<div class="help">${esc(label(p))} · ${esc(p.state)}</div>`));
    body.replaceChildren();
    if (data.speakers.length) {
      body.append(table(), el('<p class="help">Everywhere uses one speaker or an existing synchronized group. Only when named excludes a speaker from automatic routing and groups. Save changes to apply immediately.</p>'), test);
    } else body.append(el(`<p class="help">${help}</p>`));
    for (const message of data.warnings) body.append(el(`<p class="help warning">${esc(message)}</p>`));
    body.append(diagnostics);
    if (data.url && /^https?:\/\//i.test(data.url)) {
      const link = el('<a target="_blank" rel="noopener noreferrer">Open Music Assistant ↗</a>');
      link.href = data.url;
      body.append(link);
    }
  }
  async function load(force = false) {
    const seq = ++version;
    status.textContent = 'Looking for Music Assistant…';
    refresh.disabled = true;
    try {
      const r = await (force ? postJSON('/setup/music/refresh') : fetch('/setup/music'));
      if (!r.ok) throw new Error();
      const result = await r.json();
      if (seq !== version || !root.isConnected) return;
      data = result;
      status.textContent = `${data.connected ? 'Connected' : 'Not connected'} · ${summary(data)}`;
      render();
    } catch {
      if (seq === version) status.textContent = 'Could not check Music Assistant. Save your Home Assistant connection and refresh.';
    } finally { if (seq === version) refresh.disabled = false; }
  }
  refresh.addEventListener('click', () => load(true));
  const section = root.closest('details');
  section.addEventListener('toggle', () => { if (section.open && !data) load(); });
  return {
    updates: () => Object.fromEntries(keys.filter(k => draft[k] !== (field(`home_assistant.${k}`) || ''))
      .map(k => [`home_assistant.${k}`, draft[k]])),
    reload() { draft = read(); load(); },
  };
}
