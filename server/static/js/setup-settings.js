import { getJSON, postJSON, putJSON, $, el, screen, credPlaceholder,
  renderSteps } from './setup-common.js';
import { clone, escapeHtml as esc, offeredTiers, matchingTier, selectedWakeword,
  applyWakewordPreset, wakewordOptions, wakewordWarning, info, gatedNotice } from './setup-models.js';
import { createPriority, applyAiPreset } from './setup-priority.js';
import { integrationCard, wireIntegrationCard } from './setup-ha-integration.js';
import { createLanguageSelect } from './language-select.js';
import { speakerSettings } from './setup-music.js';
import { proactiveSettings, reviewProactiveChanges } from './setup-proactive.js';

const fieldValue = node => node.type === 'checkbox' ? node.checked : node.value;

// Deliberately allowlisted UI. The complete config schema remains available to
// config.yml users; editing these controls must not reset their hidden options.
export function createSettings({ state, voice, doRestart, doRestartToHttps }) {
  let models, initialModels, initialFields, initialWakeword, endpointKeys, music;
  let restartPending = false;
  let voiceGeneration = 0;
  let languageSaving = false, settingsSaving = false, languageSelect = null;
  let selectedTier = null, presetBaseline = null;
  const field = (path, fallback = '') => {
    const f = state.schema.fields.find(f => f.path === path);
    return f?.value ?? f?.default ?? fallback;
  };
  const icons = { General: '⚙️', 'Audio Models': '🎙️', 'AI & Model Priority': '🧠', Dashboard: '🖥️', Wakeword: '👂', Voice: '🗣️', 'Home Assistant': '🏠', 'Music Assistant': '🎵', 'Information Search': '🔍', 'Proactive Learning': '💡' };
  const section = (name, help, body) => el(`<div class="settings-group">
    <details class="connect-section settings-card" data-section="${esc(name)}">
    <summary><span class="settings-icon" aria-hidden="true">${icons[name] || '•'}</span><span class="csname">${esc(name)}</span></summary><div class="cbody"><p class="settings-section-intro">${esc(help)}</p>${body}</div></details></div>`);
  const input = (path, label, help, type = 'text') => `<div class="field">
    <label for="cf-${path.replaceAll('.', '_')}">${esc(label)} ${info(help)}</label>
    <input id="cf-${path.replaceAll('.', '_')}" data-path="${path}" type="${type}" value="${esc(field(path))}"></div>`;
  const backend = domain => {
    const fallback = state.schema.default_backends?.[domain];
    return models[domain]?.backend || fallback;
  };
  const optsFor = domain => (state.schema.backends[domain] || []).filter(b => b.offerable !== false
    && !(state.schema.variant === 'cpu' && b.gpu_only));
  const options = (items, current) => items.map(item =>
    `<option value="${esc(item.backend)}"${item.backend === current ? ' selected' : ''}>${esc(item.display_name)}</option>`).join('');
  const preservedOption = '<option value="__configured__">Configured in config.yml (unchanged)</option>';

  async function openSettings() {
    voice.stop(); renderSteps(0, 'settings'); $('subtitle').textContent = 'Settings';
    state.schema = await getJSON('/setup/schema');
    if (state.schema.models && !Object.keys(state.schema.models).length) state.schema.models = null;
    models = clone(state.schema.models || Object.fromEntries(Object.entries(state.schema.default_backends || {})
      .map(([domain, backend]) => [domain, { backend }])));
    initialModels = JSON.stringify(models);
    endpointKeys = Object.create(null);
    restartPending = false;
    const wake = selectedWakeword(state.schema, models, field('general.wakeword'), field('general.wakeword_pattern'));
    initialWakeword = wake?.id || '';
    screen().innerHTML = '';
    screen().appendChild(el('<div class="topbar"><button class="back" id="settings-back">Go back</button><h2>Settings</h2></div>'));
    $('settings-back').addEventListener('click', () => location.href = '/');
    const config = el('<div id="settings-config"></div>'); screen().appendChild(config);
    const tiers = offeredTiers(state.schema), matched = matchingTier(state.schema, models);
    selectedTier = matched?.id || null;
    presetBaseline = null;
    config.appendChild(el(`<section class="preset-panel" aria-labelledby="preset-heading">
      <div class="preset-heading"><div><span class="preset-kicker">YOUR SETUP</span><h3 id="preset-heading">Choose a preset</h3></div>${info('Applying a preset replaces speech and on-device AI models. Your API endpoints and wakeword are kept. A faded selection means you have customised settings since choosing it.')}</div>
      <p class="preset-intro">Pick the stack that suits your hardware. Fine-tune it below.</p>
      <div class="preset-pills" role="group" aria-label="Hardware presets">${tiers.map(t => `<button type="button" class="preset-pill" data-tier="${esc(t.id)}" aria-pressed="false"><span class="preset-pill-name">${esc(t.label.split(' — ')[0])}</span><span class="preset-pill-detail">${t.vram_class_gb ? `${t.vram_class_gb} GB` : 'No GPU'}</span></button>`).join('')}</div>
      <p class="preset-status" id="preset-description" aria-live="polite"></p><div id="preset-access"></div></section>`));
    config.appendChild(section('General', 'Home Assistant languages and notes storage. Other tuning remains in config.yml.',
      `<label>Home Assistant intent languages ${info('Choose the languages used to match Home Assistant commands. Your speech recognition and spoken response languages depend on your speech models. New language tables are downloaded once; changes save immediately.')}</label>
      <div id="settings-intent-languages"></div><p id="intent-language-status" class="help" role="status" aria-live="polite"></p>` +
      input('general.asr_language', 'Speech recognition language override', 'Leave blank for automatic detection where supported. Cohere defaults to English for commands under four seconds. Enter a supported language such as French to override. Independent of intent languages; restart required.') +
      input('notes.path', 'Notes directory', 'A directory on the Fulloch host/container for Markdown notes. It does not need to be an Obsidian vault.')));
    const asr = optsFor('asr'), tts = optsFor('tts');
    config.appendChild(section('Audio Models', 'Speech-to-text and text-to-speech models available in this image. Model changes require a restart; downloaded files are reused.', `
      <label for="sm-asr">Speech-to-text ${info('Transcribes your voice. Moonshine Base/Tiny run on CPU. The CPU image never offers GPU-only backends.')}</label>
      <select id="sm-asr" aria-describedby="asr-details">${!asr.some(b => b.backend === backend('asr')) ? preservedOption : ''}${options(asr, backend('asr'))}</select>
      <div id="asr-details" class="help" aria-live="polite"></div>
      <label for="sm-tts">Text-to-speech ${info('Kokoro has built-in voices. Qwen and Pocket support reference-audio voice cloning.')}</label>
      <select id="sm-tts">${!tts.some(b => b.backend === backend('tts')) ? preservedOption : ''}${options(tts, backend('tts'))}</select><div id="model-access"></div>`));
    config.appendChild(section('AI & Model Priority', 'Drag to reorder or use the arrows. Save and restart to apply changes.',
      '<div id="ai-priority"></div><div id="ai-access"></div>'));
    const priority = createPriority($('ai-priority'), {
      schema: state.schema, llm: models.llm, keys: endpointKeys, status: state.status,
      onChange(llm) { models.llm = llm; refreshAccess(); renderPreset(); },
    });
    config.appendChild(section('Dashboard', 'Network access, HTTPS, appearance and access protection.',
      input('general.dashboard_port', 'Port', 'Port used by the dashboard. Changing it requires reconnecting at the new address.', 'number') +
      input('general.dashboard_host', 'Host', '127.0.0.1 is local only; 0.0.0.0 listens on your network. Set a password before exposing it.') + `
      <label>HTTPS certificate ${info('Browsers require HTTPS for microphone access over the LAN. Generate a self-signed certificate, or load your own certificate and private key paths.')}</label>
      <button id="sec-cert-regen">Generate certificate</button>
      ${input('general.dashboard_ssl_certfile', 'Load certificate', 'Server path to a PEM certificate. Both certificate and private key are required.')}
      ${input('general.dashboard_ssl_keyfile', 'Private key', 'Server path to the matching PEM private key. Never share it.')}
      <label for="dashboard-theme">Colour scheme ${info('Auto follows your browser or operating system preference.')}</label>
      <select id="dashboard-theme" data-path="general.dashboard_theme">${['auto', 'light', 'dark'].map(t => `<option${field('general.dashboard_theme') === t ? ' selected' : ''}>${t}</option>`).join('')}</select>
      <label for="sec-pw">Dashboard password ${info('At least eight characters. Blank keeps the current password. Password changes are saved separately.')}</label>
      <input id="sec-pw" type="password" autocomplete="new-password" placeholder="New password">
      <label for="sec-pw2">Confirm password ${info('Repeat the new password exactly.')}</label>
      <input id="sec-pw2" type="password" autocomplete="new-password">
      <button id="sec-pw-save">Update password</button>
      <label>Update ${info('Container applications cannot replace their running image safely. Check releases, pull the matching CPU/GPU image and recreate the container with the same data volume.')}</label>
      <button id="dashboard-update">Update instructions</button><p id="update-instructions" class="help" hidden>See <a href="https://github.com/liampetti/fulloch/releases" target="_blank" rel="noopener noreferrer">Fulloch releases</a>. Pull the new image and recreate your container with the same data volume and settings. Your data is kept.</p>
      <p id="dashboard-action-note" class="help" role="status"></p>`));
    config.appendChild(section('Wakeword', 'Choose a bundled acoustic detector. Custom names, paths, regex and tuning are config-file only.', `
      <label for="wakeword-preset">Wakeword ${info('Atticus is the default. Say the name and continue directly with your command, or pause. Alexa and Hey Jarvis also run locally.')}</label>
      <select id="wakeword-preset">${wakewordOptions(state.schema, initialWakeword, !initialWakeword)}</select>
      <p id="wakeword-warning" class="help warning"></p><p id="wakeword-license" class="help"></p>`));
    config.appendChild(section('Voice', 'Choose a voice and play its sample. Custom reference audio appears only for cloning-capable TTS.', `
      <div id="tts-language-field" hidden><label for="tts-language">TTS model language ${info('Select pretrained language weights for supported models. French uses a larger, slower model. Independent of speech recognition and Home Assistant languages. Downloads may be required; restart to apply.')}</label>
      <select id="tts-language" data-path="general.tts_language"></select></div>
      <label for="voice-sel">Voice ${info('Preview plays the reference sample. Synthesized output depends on the selected TTS model.')}</label>
      <div class="voice-row"><select id="voice-sel"></select></div>
      <div id="custom-voice" hidden><label for="voice-reference">Custom WAV path ${info('Use a WAV file on the server with a matching .txt transcript alongside it. Only use voices you have permission to clone. For bundled samples choose the dropdown instead.')}</label>
        <input id="voice-reference" placeholder="/path/reference.wav"></div>`));
    config.appendChild(section('Home Assistant', 'Optional household device, music and calendar integration.',
      input('home_assistant.url', 'URL', 'Home Assistant LAN address. Inside Docker, localhost points to the container.') + `
      <label for="ha-access-token">Home Assistant access token ${info('A Home Assistant long-lived access token lets Fulloch control Home Assistant. It is different from the Fulloch integration token below. Blank keeps the existing secret.')}</label>
      <input id="ha-access-token" type="password" autocomplete="off" placeholder="${esc(credPlaceholder(state.schema.credentials?.ha_token, 'Optional'))}">` +
      input('home_assistant.calendar', 'Calendar entity', 'The Home Assistant calendar name or entity used for reminders.') + integrationCard()));
    config.appendChild(section('Music Assistant', 'Uses your saved Home Assistant connection.', `
      <div id="music-settings"><p role="status"></p><div class="music-choices"></div>
      <button type="button">Refresh speakers</button></div>`));
    music = speakerSettings(field);
    config.appendChild(section('Information Search', 'Optional providers for current information.',
      input('search.searxng_url', 'SearXNG URL', 'A SearXNG JSON search endpoint. Leave blank to disable. Restart required.') + `
      <label for="serpapi-enabled">SerpApi ${info('Uses structured results for supported lookups, reports and comparisons. Relevant queries are sent to SerpApi and can use its quota. Restart required after changing this setting.')}</label>
      <select id="serpapi-enabled" data-path="serpapi.enabled">
        <option value="true"${field('serpapi.enabled', true) ? ' selected' : ''}>Use when a key is configured</option>
        <option value="false"${field('serpapi.enabled', true) ? '' : ' selected'}>Off</option>
      </select>
      <label for="serpapi-key">SerpApi key ${info('Stored in credentials.json. Leaving this blank keeps the existing key.')}</label>
      <input id="serpapi-key" type="password" autocomplete="off" placeholder="${state.schema.credentials?.serpapi_api_key ? 'Key configured' : 'Optional'}">`));
    config.appendChild(section('Proactive Learning', 'Fulloch uses your Home Assistant setup automatically. Review suggestions in Insights. These permissions apply to everyone.', proactiveSettings(field)));
    screen().appendChild(el('<div class="card settings-save"><p id="save-note" role="status"></p><div class="actions"><button id="cfg-back" class="back">Go back</button><button id="save-cfg" class="primary">Save changes</button></div></div>'));
    let savedLanguages = [...field('general.intent_languages', ['en'])];
    const languageStatus = $('intent-language-status');
    languageSelect = createLanguageSelect({ options: state.schema.intent_languages, value: savedLanguages,
      onChange: async languages => {
        languageSaving = true; languageSelect.setDisabled(true); $('save-cfg').disabled = true;
        languageStatus.textContent = 'Saving and preparing languages…';
        try {
          const response = await putJSON('/config', { updates: { 'general.intent_languages': languages } });
          const result = await response.json();
          if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not save languages.');
          savedLanguages = [...languages];
          const spec = state.schema.fields.find(f => f.path === 'general.intent_languages');
          if (spec) { spec.value = [...languages]; spec.set = true; }
          restartPending ||= !!result.restart_required;
          languageStatus.textContent = result.restart_required ? 'Saved. Restart Fulloch to apply the language change. ' : 'Languages saved.';
          if (result.restart_required) {
            const restartButton = el('<button type="button">Restart now</button>');
            restartButton.addEventListener('click', doRestart); languageStatus.appendChild(restartButton);
          }
        } catch (error) {
          languageSelect.setValue(savedLanguages);
          languageStatus.textContent = `Language save failed: ${error.message}`;
        } finally {
          languageSaving = false; languageSelect.setDisabled(settingsSaving);
          const button = $('save-cfg'); if (button) button.disabled = settingsSaving;
        }
      } });
    $('settings-intent-languages').appendChild(languageSelect.element);
    $('cfg-back').addEventListener('click', () => location.href = '/');
    wireIntegrationCard();
    refreshTtsLanguage();
    initialFields = {};
    document.querySelectorAll('[data-path]').forEach(n => initialFields[n.dataset.path] = fieldValue(n));
    document.querySelectorAll('.preset-pill').forEach(button => button.addEventListener('click', async () => {
      const tier = tiers.find(t => t.id === button.dataset.tier);
      selectedTier = tier.id;
      for (const domain of ['asr', 'tts']) models[domain] = clone(tier.models[domain]);
      models.llm = applyAiPreset(models.llm, tier.models.llm);
      priority.set(models.llm);
      $('sm-asr').value = backend('asr'); $('sm-tts').value = backend('tts');
      refreshWakeword(); refreshAccess(); refreshTtsLanguage();
      await refreshVoices(true);
      presetBaseline = settingsSnapshot(); renderPreset();
    }));
    ['asr', 'tts'].forEach(domain => $(`sm-${domain}`).addEventListener('change', e => {
      if (e.target.value === '__configured__') return;
      models[domain] = { backend: e.target.value };
      refreshWakeword(); refreshAccess();
      if (domain === 'tts') { refreshTtsLanguage(); refreshVoices(true); }
    }));
    $('wakeword-preset').addEventListener('change', refreshWakeword);
    $('voice-sel').addEventListener('change', () => {
      $('custom-voice').hidden = $('voice-sel').value !== '__custom__';
      document.querySelector('.voice-play').disabled = $('voice-sel').value === '__custom__';
    });
    $('voice-sel').parentElement.appendChild(voice.makeVoicePreview($('voice-sel')));
    $('save-cfg').addEventListener('click', saveAllSettings);
    $('sec-pw-save').addEventListener('click', async () => {
      const password = $('sec-pw').value;
      if (password.length < 8 || password !== $('sec-pw2').value) {
        $('dashboard-action-note').textContent = 'Passwords must match and contain at least eight characters.'; return;
      }
      if (await action('/setup/password', { password }, 'Password updated.')) { $('sec-pw').value = ''; $('sec-pw2').value = ''; }
    });
    $('sec-cert-regen').addEventListener('click', async () => {
      if (!confirm('Generate a new self-signed certificate? Existing certificate trust may need updating.')) return;
      if (await action('/setup/regen-cert', {}, 'Certificate generated. Restart required.')) {
        const cfg = await getJSON('/setup/schema');
        for (const path of ['general.dashboard_ssl_certfile', 'general.dashboard_ssl_keyfile']) {
          const value = cfg.fields.find(f => f.path === path)?.value || '';
          document.querySelector(`[data-path="${path}"]`).value = value; initialFields[path] = value;
        }
        const button = el('<button>Restart with HTTPS</button>');
        button.addEventListener('click', doRestartToHttps); $('dashboard-action-note').appendChild(button);
      }
    });
    $('dashboard-update').addEventListener('click', () => $('update-instructions').hidden = !$('update-instructions').hidden);
    $('dashboard-theme').addEventListener('change', applyTheme);
    config.addEventListener('input', renderPreset);
    config.addEventListener('change', renderPreset);
    refreshWakeword(); refreshAccess(); await refreshVoices(false);
    presetBaseline = settingsSnapshot(); renderPreset();
    if (new URLSearchParams(location.search).get('section') === 'ai') {
      const card = $('ai-priority').closest('details');
      card.open = true;
      card.scrollIntoView({ block: 'center' });
    } else if (new URLSearchParams(location.search).get('section') === 'notes') {
      document.querySelector('[data-section="General"]').open = true;
    } else if (new URLSearchParams(location.search).get('section') === 'proactive') {
      const card = document.querySelector('[data-section="Proactive Learning"]');
      card.open = true;
      card.scrollIntoView({ block: 'start' });
    }
  }

  function settingsSnapshot() {
    return JSON.stringify({ models, values: Array.from(document.querySelectorAll('#settings-config input, #settings-config select'))
      .map(node => [node.id || node.dataset.path, fieldValue(node)]) });
  }

  function renderPreset() {
    const tier = offeredTiers(state.schema).find(t => t.id === selectedTier);
    const custom = tier && presetBaseline !== null && settingsSnapshot() !== presetBaseline;
    document.querySelectorAll('.preset-pill').forEach(button => {
      const selected = button.dataset.tier === selectedTier;
      button.classList.toggle('selected', selected);
      button.classList.toggle('customised', selected && !!custom);
      button.setAttribute('aria-pressed', String(selected));
    });
    $('preset-description').textContent = tier
      ? `${custom ? 'Customised from ' : 'Selected: '}${tier.label}. ${tier.blurb}`
      : 'Custom configuration — choose a preset to start from a ready-made stack.';
  }

  function refreshAccess() {
    const asr = optsFor('asr').find(item => item.backend === backend('asr'));
    $('asr-details').innerHTML = [
      asr?.vram_gb && `<span class="badge ok">~${esc(asr.vram_gb)} GB VRAM</span>`,
      asr?.download_size_gb && `~${esc(asr.download_size_gb)} GB download`,
      asr?.notes && esc(asr.notes),
    ].filter(Boolean).join(' · ');
    $('model-access').innerHTML = gatedNotice(state.schema, { asr: models.asr, tts: models.tts });
    $('ai-access').innerHTML = gatedNotice(state.schema, { llm: models.llm });
    const tier = offeredTiers(state.schema).find(t => t.id === selectedTier);
    $('preset-access').innerHTML = tier ? gatedNotice(state.schema, tier.models) : '';
  }

  function refreshTtsLanguage() {
    const languages = state.schema.tts_model_languages?.[backend('tts')] || [];
    const select = $('tts-language');
    const current = select.value || field('general.tts_language', 'english');
    $('tts-language-field').hidden = !languages.length;
    // Keep the configured value intact when switching to an unsupported model.
    const values = languages.includes(current) ? languages : [current, ...languages];
    select.innerHTML = values.map(value => `<option value="${esc(value)}"${value === current ? ' selected' : ''}>${esc(value.charAt(0).toUpperCase() + value.slice(1))}</option>`).join('');
  }

  function refreshWakeword() {
    const p = state.schema.wakeword_presets.find(p => p.id === $('wakeword-preset').value);
    const preview = applyWakewordPreset(clone(models), p);
    $('wakeword-warning').textContent = wakewordWarning(state.schema, preview);
    $('wakeword-license').textContent = p?.license ? `Model license: ${p.license}.` : '';
  }

  async function refreshVoices(changedTts) {
    voice.stop();
    const generation = ++voiceGeneration;
    $('save-cfg').disabled = true;
    const kokoro = backend('tts') === 'kokoro-onnx';
    const spec = optsFor('tts').find(b => b.backend === backend('tts'));
    const cloning = spec?.voice_cloning === true;
    $('custom-voice').hidden = true;
    const current = changedTts ? (kokoro ? voice.KOKORO_RECOMMENDED : 'atticus') : field('general.voice_clone', 'atticus');
    let voices = kokoro ? voice.KOKORO_VOICES : [];
    if (!kokoro) {
      try { voices = (await getJSON('/setup/voices')).voices || []; } catch { /* keep current */ }
    }
    if (generation !== voiceGeneration || !$('voice-sel')) return;
    const custom = cloning && /\.wav$/i.test(current);
    if (current && !custom && !voices.includes(current)) voices = [current, ...voices];
    $('voice-sel').innerHTML = voices.map(v => `<option value="${esc(v)}"${v === current ? ' selected' : ''}>${esc(v)}</option>`).join('')
      + (cloning ? `<option value="__custom__"${custom ? ' selected' : ''}>Custom reference</option>` : '');
    $('voice-reference').value = custom ? current : '';
    $('custom-voice').hidden = !custom;
    document.querySelector('.voice-play').disabled = custom;
    $('save-cfg').disabled = languageSaving || settingsSaving;
  }

  function applyTheme() {
    const theme = $('dashboard-theme').value;
    document.documentElement.classList.toggle('dark', theme === 'dark'
      || (theme === 'auto' && matchMedia('(prefers-color-scheme: dark)').matches));
  }

  async function action(url, body, message) {
    try {
      const r = await postJSON(url, body);
      if (!r.ok) throw new Error((await r.json()).detail || 'Request failed');
      $('dashboard-action-note').textContent = message;
      return true;
    } catch (e) { $('dashboard-action-note').textContent = String(e.message); return false; }
  }

  async function saveAllSettings() {
    const note = $('save-note'), button = $('save-cfg');
    settingsSaving = true; languageSelect?.setDisabled(true);
    button.disabled = true;
    try {
      const next = clone(models);
      const wake = state.schema.wakeword_presets.find(p => p.id === $('wakeword-preset').value);
      applyWakewordPreset(next, wake);
      const updates = music.updates();
      document.querySelectorAll('[data-path]').forEach(n => {
        if (fieldValue(n) !== initialFields[n.dataset.path]) updates[n.dataset.path] = fieldValue(n);
      });
      if (!reviewProactiveChanges(updates)) {
        note.textContent = 'Changes have not been saved.';
        return;
      }
      if (wake && wake.id !== initialWakeword) {
        updates['general.wakeword'] = wake.wakeword;
        updates['general.wakeword_pattern'] = wake.pattern;
      }
      const selectedVoice = $('voice-sel').value;
      const selectedReference = $('voice-reference').value.trim();
      if (selectedVoice === '__custom__' && !/\.wav$/i.test(selectedReference)) throw new Error('Enter the custom WAV reference path; a matching .txt transcript must exist alongside it.');
      const voiceValue = selectedVoice === '__custom__' ? selectedReference : selectedVoice;
      if (voiceValue && voiceValue !== field('general.voice_clone')) updates['general.voice_clone'] = voiceValue;
      let restart = JSON.stringify(next) !== initialModels || Object.keys(endpointKeys).length > 0;
      if (restart) {
        const r = await postJSON('/setup/models', { models: next, endpoint_keys: endpointKeys });
        if (!r.ok) throw new Error(JSON.stringify((await r.json()).detail || 'Could not save models'));
        models = next; initialModels = JSON.stringify(next);
        const savedKeys = new Set(state.schema.endpoint_keys);
        for (const [id, value] of Object.entries(endpointKeys)) {
          if (value) savedKeys.add(id); else savedKeys.delete(id);
          delete endpointKeys[id];
        }
        state.schema.endpoint_keys = [...savedKeys];
        restartPending = true;
      }
      if (Object.keys(updates).length) {
        const r = await putJSON('/config', { updates });
        if (!r.ok) throw new Error(JSON.stringify((await r.json()).detail || 'Could not save settings'));
        restart = (await r.json()).restart_required || restart;
        restartPending ||= restart;
        Object.assign(initialFields, updates);
        for (const f of state.schema.fields) if (f.path in updates) f.value = updates[f.path];
      }
      const reconnect = !!$('ha-access-token').value.trim();
      for (const [key, inputId] of [
        ['ha_token', 'ha-access-token'], ['serpapi_api_key', 'serpapi-key'],
      ]) {
        const input = $(inputId);
        const value = input.value.trim();
        if (!value) continue;
        const r = await postJSON('/setup/credential', { key, value });
        if (!r.ok) throw new Error('Could not save credential: ' + key);
        input.value = '';
        state.schema.credentials[key] = true;
        input.placeholder = key === 'serpapi_api_key' ? 'Key configured' : credPlaceholder(true, 'Optional');
      }
      if (reconnect || Object.keys(updates).some(k => k.startsWith('home_assistant.music_'))) music.reload();
      initialWakeword = $('wakeword-preset').value;
      note.textContent = restartPending ? 'Saved. Restart Fulloch to apply these changes.' : 'Saved.';
      if (restartPending) {
        const restartButton = el('<button class="primary">Restart now</button>');
        restartButton.addEventListener('click', doRestart); note.appendChild(restartButton);
      }
    } catch (e) { note.textContent = 'Save failed: ' + e.message; }
    finally { settingsSaving = false; languageSelect?.setDisabled(languageSaving); button.disabled = languageSaving; }
  }

  return { openSettings };
}
