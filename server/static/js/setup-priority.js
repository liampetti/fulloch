import { el, getJSON, normalizeEndpointUrl, postJSON } from './setup-common.js';
import { clone, escapeHtml as esc, llmOptions, llmSelection, llmModelConfig } from './setup-models.js';

const kind = entry => ['external', 'openai'].includes(entry.backend) ? 'api'
  : entry.backend === 'laya' ? 'laya' : 'local';
const newId = () => 'model-' + Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16)).join('');

// Only convert an existing installation when the user actually edits the list.
function entries(llm) {
  if (llm.priority) return clone(llm.priority);
  const { fallbacks, ...primary } = llm;
  if (kind(primary) === 'api') {
    // Older files accepted scheme-less hosts and a default local server.
    const url = (primary.base_url || 'http://localhost:8888/v1').trim();
    primary.base_url = /^https?:\/\//i.test(url) ? url : 'http://' + url;
  }
  const rows = primary.backend === 'none' ? [] : [{ ...primary, id: `legacy-${kind(primary)}` }];
  if (fallbacks?.local) rows.push({ id: 'legacy-local', backend: 'local', local_model: fallbacks.local });
  if (fallbacks?.laya) rows.push({ id: 'legacy-laya', backend: 'laya' });
  return rows;
}

// A hardware preset changes the on-device stack, never the user's API servers.
export function applyAiPreset(current, preset) {
  const rows = entries(current || { backend: 'none' });
  if (!rows.some(row => kind(row) === 'api')) return clone(preset);
  const priority = rows.filter(row => kind(row) === 'api');
  const index = rows.findIndex(row => kind(row) === 'local');
  for (const row of entries(preset)) {
    row.id = newId();
    if (kind(row) === 'local' && index >= 0) priority.splice(index, 0, row);
    else priority.push(row);
  }
  return { priority };
}

export function createPriority(root, { schema, llm, keys, onChange, status }) {
  const locals = llmOptions(schema).filter(m => m.gpu_only);
  let rows = entries(llm || { backend: schema.default_backends.llm });
  let states = status?.model_cascade || [];
  let edited = false;
  root.innerHTML = `
    <div class="ai-first"><strong>⚡ Fast Commands</strong><span>Always first</span>
      <small>Common commands are recognised locally before asking an AI model.</small></div>
    <p class="help">Try enabled models from top to bottom. Skip unavailable models and return to the first choice when it recovers.</p>
    <ol class="ai-list" aria-label="Model priority"></ol>
    <p class="help ai-note" role="status"></p>
    <button type="button" class="ai-add">＋ Add model or endpoint</button>`;
  const list = root.querySelector('.ai-list');
  const add = root.querySelector('.ai-add');
  const note = root.querySelector('.ai-note');
  const localSpec = row => locals.find(m => m.backend === llmSelection(row));

  function showStates() {
    list.querySelectorAll('.ai-state').forEach((node, i) => {
      const row = rows[i];
      const live = states.find(s => s.id === row.id);
      const state = row.enabled === false ? 'disabled' : edited || !status ? 'enabled' : live?.state || 'pending';
      node.dataset.state = state;
      node.textContent = state[0].toUpperCase() + state.slice(1);
    });
  }

  function commit(focus, action) {
    edited = true;
    onChange({ priority: clone(rows) });
    render();
    const target = list.children[focus];
    (target?.querySelector(`[data-action="${action}"]:enabled`) || target?.querySelector('button:enabled') || add).focus();
  }

  function move(from, to) {
    if (to < 0 || to >= rows.length || from === to || kind(rows[from]) === 'laya' || kind(rows[to]) === 'laya') return;
    rows.splice(to, 0, rows.splice(from, 1)[0]);
    commit(to, to < from ? 'up' : 'down');
  }

  function render() {
    list.replaceChildren();
    let dragged = null;
    rows.forEach((row, i) => {
      const type = kind(row);
      const title = row.name || (type === 'api' ? row.model || 'OpenAI-compatible API' : type === 'laya'
        ? 'Laya' : localSpec(row)?.display_name || row.model?.split('/').pop() || 'Local model');
      const detail = type === 'api' ? ['OpenAI API', row.name && row.model, row.base_url].filter(Boolean).join(' · ')
        : type === 'laya' ? 'CPU · Commands only · Always last'
        : `Local · GPU${localSpec(row)?.vram_gb ? ` · ${localSpec(row).vram_gb} GB VRAM` : ''} · Kept loaded when enabled`;
      const item = el(`<li class="ai-row">
        <div class="ai-title"><span class="ai-index">${i + 1}</span>
          <strong>${esc(title)}</strong><span class="ai-state"></span></div>
        <small>${esc(detail)}${row.vision ?? (type === 'api') ? ' · Images' : ''}</small>
        <div class="ai-controls"></div></li>`);
      const controls = item.querySelector('.ai-controls');
      const button = (action, text, label, click, disabled = false) => {
        const b = el(`<button type="button" data-action="${action}" aria-label="${esc(label)} ${esc(title)}">${text}</button>`);
        b.disabled = disabled;
        b.onclick = click;
        controls.append(b);
      };
      if (type !== 'laya') {
        const grip = el('<span class="ai-grip" draggable="true" title="Drag to reorder" aria-hidden="true">⠿</span>');
        controls.append(grip);
        grip.ondragstart = event => {
          dragged = i;
          event.dataTransfer.setData('text/plain', row.id);
          event.dataTransfer.effectAllowed = 'move';
        };
        grip.ondragend = () => { dragged = null; list.querySelectorAll('.ai-drop').forEach(n => n.classList.remove('ai-drop')); };
        item.ondragover = event => {
          if (dragged === null) return;
          event.preventDefault();
          item.classList.add('ai-drop');
        };
        item.ondragleave = () => item.classList.remove('ai-drop');
        item.ondrop = event => {
          event.preventDefault();
          item.classList.remove('ai-drop');
          if (dragged !== null) move(dragged, i);
        };
        button('up', '↑', 'Move up', () => move(i, i - 1), i === 0);
        button('down', '↓', 'Move down', () => move(i, i + 1), !rows[i + 1] || kind(rows[i + 1]) === 'laya');
        button('edit', 'Edit', 'Edit', () => edit(i), type === 'local' && !locals.length);
      }
      const toggle = row.enabled === false ? 'Enable' : 'Disable';
      button('toggle', toggle, toggle, () => { row.enabled = row.enabled === false; commit(i, 'toggle'); },
        type === 'local' && !locals.length && row.enabled === false);
      button('remove', 'Remove', 'Remove', () => {
        rows.splice(i, 1);
        delete keys[row.id];
        commit(i);
      });
      list.append(item);
    });
    note.textContent = !rows.some(r => r.enabled !== false) ? 'Fast Commands only. Add or enable a model for more capabilities.'
      : edited && status ? 'Preview · Save and restart to use this order.' : '';
    add.disabled = rows.length >= 32;
    showStates();
  }

  function edit(index) {
    const row = rows[index];
    const type = row ? kind(row) : 'api';
    const existingLocal = rows.findIndex(r => kind(r) === 'local');
    const hasKey = row && (keys[row.id] !== undefined ? !!keys[row.id] : schema.endpoint_keys?.includes(row.id)
      || (row.id === 'legacy-api' && !schema.models?.llm?.priority && schema.credentials?.llm_api_key));
    const dialog = el(`<dialog class="ai-dialog" aria-labelledby="ai-heading">
      <h2 id="ai-heading">${row ? 'Edit model' : 'Add model or endpoint'}</h2>
      <form>
        <label for="ai-kind">Type</label>
        <select id="ai-kind">
          ${type === 'api' ? '<option value="api">OpenAI-compatible API</option>' : ''}
          ${locals.length && (!row || type === 'local') ? '<option value="local">Local language model</option><option value="custom">Custom GGUF model</option>' : ''}
          ${(type === 'laya' || (!row && !rows.some(r => kind(r) === 'laya'))) ? '<option value="laya">Laya · CPU commands only</option>' : ''}
        </select>
        <div id="ai-api">
          <label for="ai-name">Display name (optional)</label>
          <input type="text" id="ai-name" value="${esc(row?.name)}" placeholder="Home server">
          <label for="ai-url">API endpoint</label>
          <input type="text" id="ai-url" value="${esc(row?.base_url)}" placeholder="http://server:8080/v1">
          <p class="help">This server receives prompts and tool results when used. Cloud services may charge for requests, including connection and background health checks.</p>
          <label for="ai-key">API key (optional)</label>
          <input type="password" id="ai-key" autocomplete="new-password" placeholder="${hasKey ? 'Saved for this address · leave blank to keep' : 'Optional'}">
          <label ${hasKey ? '' : 'hidden'}><input type="checkbox" id="ai-clear"> Clear saved key</label>
          <label for="ai-model">Model ID (optional for single-model servers)</label>
          <input type="text" id="ai-model" list="ai-choices" value="${esc(row?.model)}" placeholder="Choose or type a model ID">
          <datalist id="ai-choices"></datalist>
          <div class="ai-controls"><button type="button" id="ai-list">Find models</button>
            <button type="button" id="ai-test">Test connection</button></div>
          <details><summary>Advanced</summary>
            <label for="ai-connect">Connect timeout (seconds)</label>
            <input type="number" id="ai-connect" step="any" min="0.001" placeholder="0.4" value="${esc(row?.connect_timeout)}">
            <label for="ai-read">Read timeout (seconds)</label>
            <input type="number" id="ai-read" step="any" min="0.001" placeholder="30" value="${esc(row?.read_timeout)}">
            <label for="ai-generation">Generation timeout (seconds)</label>
            <input type="number" id="ai-generation" step="any" min="0.001" placeholder="90" value="${esc(row?.generation_timeout)}">
            <label for="ai-interval">Health check interval (seconds)</label>
            <input type="number" id="ai-interval" min="10" max="3600" placeholder="30" value="${esc(row?.health_interval)}">
          </details>
        </div>
        <div id="ai-presets"><label for="ai-local">Local model</label>
          <select id="ai-local">${locals.map(m => `<option value="${esc(m.backend)}">${esc(m.display_name)}</option>`).join('')}</select>
          <p id="ai-description" class="help"></p></div>
        <div id="ai-custom"><label for="ai-path">GGUF file on the Fulloch host</label>
          <input id="ai-path" type="text" placeholder="/models/file.gguf" value="${esc(row?.model)}"></div>
        <p class="help" id="ai-memory">One local model can be kept loaded, including on standby. Allow GPU memory for speech too.</p>
        <p class="help" id="ai-laya">Laya handles supported commands after all language models are unavailable. It cannot answer general questions.</p>
        <label id="ai-vision-field"><input type="checkbox" id="ai-vision"> Support image attachments</label>
        <p class="help" id="ai-vision-note">Only enable for supported models. Local vision needs a matching projector and more memory.</p>
        <label for="ai-capability">Prompt scale</label>
        <select id="ai-capability">
          <option value="">Default (compact)</option>
          <option value="capable">Powerful model (capable)</option>
        </select>
        <p class="help" id="ai-capability-note">Tell Fulloch when this model is powerful enough to skip the extra worked examples in its prompt. Safety rules and action limits never change.</p>
        <div id="ai-projector-field"><label for="ai-projector">Matching vision projector on the Fulloch host</label>
          <input type="text" id="ai-projector" value="${esc(row?.vision_projector)}" placeholder="/models/mmproj.gguf"></div>
        <p role="status" id="ai-result" class="help"></p>
        <div class="actions"><button type="button" id="ai-cancel">Cancel</button><button class="primary" id="ai-apply">Apply</button></div>
      </form></dialog>`);
    document.body.append(dialog);
    const $ = id => dialog.querySelector('#ai-' + id);
    dialog.onclose = () => dialog.remove();
    $('cancel').onclick = () => dialog.close();
    const selected = () => locals.find(m => m.backend === $('local').value);
    const updateProjector = () => {
      $('projector-field').hidden = $('kind').value !== 'custom' || !$('vision').checked;
    };
    $('vision').onchange = updateProjector;
    if (type === 'local') {
      if (llmSelection(row) === 'custom') $('kind').value = 'custom';
      else $('local').value = llmSelection(row);
    }
    const update = () => {
      const choice = $('kind').value;
      const local = ['local', 'custom'].includes(choice);
      $('api').hidden = choice !== 'api';
      $('api').querySelectorAll('input').forEach(input => { input.disabled = choice !== 'api'; });
      $('presets').hidden = choice !== 'local';
      $('custom').hidden = choice !== 'custom';
      $('memory').hidden = !local;
      $('laya').hidden = choice !== 'laya';
      $('capability').hidden = $('capability-note').hidden = choice === 'laya';
      $('vision-field').hidden = $('vision-note').hidden = choice === 'laya';
      $('vision').checked = row?.vision ?? choice === 'api';
      updateProjector();
      $('description').textContent = [selected()?.vram_gb && `${selected().vram_gb} GB VRAM`, selected()?.notes].filter(Boolean).join(' · ');
      $('apply').textContent = row ? 'Apply' : local && existingLocal >= 0 ? 'Replace local model' : 'Add';
      $('result').textContent = '';
    };
    $('kind').onchange = $('local').onchange = update;
    $('capability').value = row?.capability === 'capable' ? 'capable' : '';
    update();
    function address() {
      const raw = $('url').value.trim();
      if (!raw || raw.startsWith('/') || (/[:][/][/]/.test(raw) && !/^https?:\/\//i.test(raw))) throw Error('Enter an HTTP(S) API address.');
      const original = row?.base_url === raw;
      const url = new URL(original ? raw : normalizeEndpointUrl(raw));
      if (url.username || url.password || url.search || url.hash) throw Error('Use an API address without credentials, query or fragment.');
      return original ? raw : url.href.replace(/\/$/, '');
    }
    const apiKey = url => $('clear').checked ? '' : $('key').value.trim() || (row?.base_url === url ? keys[row.id] : undefined);
    let revision = 0;
    dialog.oninput = event => {
      revision++;
      $('result').textContent = '';
      if (['ai-url', 'ai-key'].includes(event.target.id)) $('choices').replaceChildren();
      if (event.target === $('url')) {
        $('key').value = '';
        $('key').placeholder = 'Optional · saved keys stay with their original address';
      }
    };
    async function check(discover) {
      const pending = ++revision;
      try {
        const url = address();
        $('result').textContent = 'Connecting…';
        const response = await postJSON(discover ? '/setup/list-llm-models' : '/setup/test-llm', {
          base_url: url, model: $('model').value.trim(), endpoint_id: row?.id, api_key: apiKey(url),
        });
        const data = await response.json();
        if (revision !== pending || !dialog.open) return;
        if (!response.ok || !data.ok) throw Error(data.error || 'Connection failed.');
        if (discover) {
          $('choices').replaceChildren(...data.models.map(name => new Option(name, name)));
          $('model').focus();
          if (data.models.length === 1 && !$('model').value) $('model').value = data.models[0];
          $('result').textContent = `${data.models.length} models found. Choose or type a model ID above.`;
        } else $('result').textContent = 'Connected successfully.';
      } catch (error) {
        if (revision === pending) $('result').textContent = error.message + (discover ? ' You can enter a model ID manually.' : '');
      }
    }
    $('list').onclick = () => check(true);
    $('test').onclick = () => check(false);
    dialog.querySelector('form').onsubmit = event => {
      event.preventDefault();
      try {
        const choice = $('kind').value;
        let target = row ? index : rows.findIndex(r => kind(r) === 'laya');
        if (target < 0) target = rows.length;
        let entry;
        if (choice === 'api') {
          const url = address();
          entry = { ...row, id: row?.id || newId(), backend: 'external', base_url: url };
          for (const [key, input] of [['name', 'name'], ['model', 'model'], ['connect_timeout', 'connect'],
            ['read_timeout', 'read'], ['generation_timeout', 'generation'], ['health_interval', 'interval']]) {
            const value = $(input).value.trim();
            if (value) entry[key] = $(input).type === 'number' ? Number(value) : value;
            else delete entry[key];
          }
          const value = apiKey(url);
          if (value !== undefined) keys[entry.id] = value;
          else if (hasKey && row.base_url !== url) keys[entry.id] = '';
          else delete keys[entry.id];
        } else if (choice === 'laya') {
          entry = { id: newId(), backend: 'laya' };
        } else {
          if (existingLocal >= 0) target = existingLocal;
          const same = row && llmSelection(row) === (choice === 'custom' ? 'custom' : $('local').value);
          entry = same ? { ...row } : { id: row?.id || newId(), enabled: row?.enabled ?? true,
            ...(choice === 'custom' ? { backend: 'local', local_model: 'custom' } : llmModelConfig(selected())) };
          if (choice === 'custom') {
            entry.model = $('path').value.trim();
            if (!/\.gguf$/i.test(entry.model)) throw Error('Enter a path ending in .gguf.');
            if ($('vision').checked) {
              entry.vision_projector = $('projector').value.trim();
              if (!entry.vision_projector) throw Error('Enter the matching vision projector path.');
            }
          }
        }
        if (choice !== 'laya') {
          if ($('vision').checked === (choice === 'api')) delete entry.vision;
          else entry.vision = $('vision').checked;
          if ($('capability').value === 'capable') entry.capability = 'capable';
          else delete entry.capability;
        }
        const replace = row || (kind(entry) === 'local' && existingLocal >= 0);
        rows.splice(target, replace ? 1 : 0, entry);
        dialog.close();
        commit(target, 'edit');
      } catch (error) { $('result').textContent = error.message; }
    };
    dialog.showModal();
  }
  add.onclick = () => edit();
  render();
  if (status) {
    const poll = async () => {
      if (!root.isConnected || edited) return;
      if (!document.hidden && root.getClientRects().length) {
        try { states = (await getJSON('/status')).model_cascade || []; }
        catch { states = []; }
        showStates();
      }
      window.setTimeout(poll, 5000);
    };
    window.setTimeout(poll, 5000);
  }
  return { set(llm) { rows = entries(llm || { backend: schema.default_backends.llm }); edited = true; render(); } };
}
