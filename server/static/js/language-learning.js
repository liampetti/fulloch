import { createStickerBook } from './learning-stickers.js';

const styles = { important: 'Important mistakes', requested: 'Only when asked' };

async function post(path, body, { signal, keepalive } = {}) {
  const response = await fetch(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body), signal, keepalive,
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Please try again.');
  return result;
}

export function createLanguageLearning({ sync, openChat, setComposer, satellite }) {
  const $ = id => document.getElementById(id);
  const button = $('learn-button');
  const dialog = $('learn-setup');
  const form = $('learn-form');
  const mic = $('learn-mic');
  const details = $('learn-details');
  function showDetails(expanded) {
    details.setAttribute('aria-expanded', String(expanded));
    details.textContent = expanded ? 'Less' : 'Details';
  }
  details.onclick = () => showDetails(details.getAttribute('aria-expanded') !== 'true');
  const stopButton = $('learn-stop');
  const retry = $('learn-retry');
  const feedback = $('learn-status');
  const stickers = createStickerBook({ post, sync });
  const scenario = form.elements.scenario;
  form.elements.level.addEventListener('change', () => {
    const level = form.elements.level.value;
    $('learn-scene').hidden = scenario.disabled = level === 'beginner';
    scenario.value = level === 'advanced' ? 'restaurant' : 'cafe';
  });
  let state = null;
  let enabled = false;
  let names = {};
  let voiceLanguages = [];
  let locked = false;
  let inFlight = null;
  let firstPromptRequested = false;
  let micState = 'off';
  let micAttempt = null;
  let localNotice = '';

  function setLanguages(languages, spoken) {
    // Status is polled. Leave open pickers and in-progress selections alone.
    if (JSON.stringify([names, voiceLanguages]) === JSON.stringify([languages, spoken])) return;
    names = languages;
    voiceLanguages = spoken;
    const all = Object.keys(names);
    const choices = spoken.length ? spoken : all;
    for (const select of [form.elements.primary, form.elements.target, $('sticker-target')]) {
      const previous = select.value;
      const book = select.id === 'sticker-target';
      const codes = book ? all : choices;
      select.replaceChildren(...codes.map(code => new Option(names[code], code)));
      if (!book) select.prepend(new Option('Choose a language', ''));
      select.value = codes.includes(previous) ? previous : book ? 'en' : '';
    }
  }

  function render() {
    const active = Boolean(state?.session);
    $('learn-cards').hidden = !state || locked;
    details.hidden = !active;
    stickers.update(state, enabled && !locked, names[state?.settings.target]);
    if (state) {
      const { primary, target, level, correction } = state.settings;
      $('learn-settings').textContent =
        `${names[target]} practice · ${names[primary]} explanations · ${level[0].toUpperCase() + level.slice(1)} · ${styles[correction]}`;
      if (state.scenario) {
        const option = [...scenario.options].find(o => o.value === state.scenario);
        if (option) $('learn-settings').textContent += ` · ${option.text}`;
      }
      $('learn-state').textContent = active
        ? `Practice active. Home Assistant controls are unavailable.${state.voice ? '' : ' Microphone practice is unavailable; you can type.'}`
        : enabled ? 'Session stopped. Resume from Learn or conversation history.'
          : 'Saved practice. This conversation is read-only.';
      $('learn-progress').textContent = `${state.completed} ${state.completed === 1 ? 'task' : 'tasks'} completed`;
      if (level === 'beginner' && state.task) {
        const activity = state.task_kind === 'question' ? 'Recall' : 'Listen and repeat';
        $('learn-progress').textContent += ` · Round ${(state.rounds ?? 0) + 1} · ${activity}`;
      }
    }
    button.hidden = !enabled;
    button.disabled = !enabled || locked;
    stopButton.hidden = !active;
    mic.hidden = !active;
    mic.disabled = !state?.voice;
    mic.textContent = {
      on: 'Mute microphone', muted: 'Unmute microphone', connecting: 'Use text instead', off: 'Enable microphone',
    }[micState];
    retry.hidden = !active || !!state.task || !!inFlight || state.busy || !firstPromptRequested;
    feedback.textContent = localNotice || state?.notice || (state?.busy ? 'Tutor is replying…' : '');
    $('satellite-btn').hidden = Boolean(state);
    setComposer({
      learning: !!state, locked, available: active && !!state.task && !inFlight && !state.busy,
      // Bubbles are replayable only while this tab owns a voice lesson;
      // ended, read-only, or text-only sessions have no audio path.
      replay: active && state.voice && (micState === 'on' || micState === 'muted')
        ? state.replay_languages ?? voiceLanguages : [],
    });
  }

  async function sendTurn(fields) {
    if (!state?.session || inFlight) return;
    const session = state.session;
    const controller = inFlight = new AbortController();
    localNotice = fields.resume ? 'Replaying the last lesson prompts…' : 'Tutor is replying…';
    render();
    try {
      await post('/learn/turn', { session, turn_number: state.turn_number, ...fields }, { signal: controller.signal });
      if (state?.session === session && !controller.signal.aborted) localNotice = '';
    } catch (error) {
      if (controller.signal.aborted) return;
      localNotice = error.message;
      if (fields.text) throw error;
    } finally {
      if (inFlight === controller) {
        inFlight = null;
        render();
        sync();
      }
    }
  }

  function openPractice() {
    if (!state?.session || firstPromptRequested) return;
    firstPromptRequested = true;
    if (!state.task) sendTurn({});
    else if (micState === 'on' && !state.busy) sendTurn({ resume: true });
  }

  async function enableMic() {
    const session = state.session;
    const attempt = micAttempt = {};
    micState = 'connecting';
    render();
    const connected = await satellite.connectLearning(session);
    if (state?.session !== session || micAttempt !== attempt) return;
    micAttempt = null;
    micState = connected ? 'on' : 'off';
    localNotice = connected ? '' : 'Microphone unavailable. You can still type your answers.';
    openPractice();
    render();
  }

  function apply(learning, exclusive, learnEnabled = enabled, languages = names, spoken = voiceLanguages) {
    const previous = state?.session;
    const changed = previous !== learning?.session;
    if (changed) {
      showDetails(false);
      inFlight?.abort();
      inFlight = null;
      if (previous) satellite.disconnectLearning(previous);
      micAttempt = null;
      micState = 'off';
      localNotice = '';
      firstPromptRequested = false;
    }
    state = learning;
    setLanguages(languages, spoken);
    enabled = learnEnabled === true;
    $('learning-voice-notice').hidden = !enabled || spoken.length > 0;
    locked = !!exclusive && !exclusive.own;
    if ((!enabled || locked) && dialog.open && !$('learn-continue').disabled) dialog.close();
    if (changed && state?.session) {
      if (state.voice) enableMic();
      else openPractice();
    }
    render();
  }

  async function stop({ keepalive = false } = {}) {
    if (!state?.session) return;
    const previous = state;
    await post('/learn/stop', { session: previous.session }, { keepalive });
    if (state?.session === previous.session) apply({ ...state, session: null }, null);
    if (!keepalive) await sync();
  }

  mic.addEventListener('click', async () => {
    if (micState === 'off') {
      await enableMic();
      return;
    }
    if (micState === 'connecting') {
      micAttempt = null;
      satellite.disconnectLearning(state.session);
      micState = 'off';
      openPractice();
    } else {
      const enabled = micState === 'muted';
      micState = satellite.setLearningMic(enabled) ? (enabled ? 'on' : 'muted') : 'off';
    }
    render();
  });
  const picker = $('learn-saved');
  const sessions = $('learn-sessions');
  const more = $('learn-more');
  const toggle = $('learn-switch');
  const setupStatus = $('learn-setup-status');
  let listing;
  async function listLessons(offset) {
    const controller = listing = new AbortController();
    more.hidden = true;
    setupStatus.textContent = 'Loading lessons…';
    try {
      const response = await fetch(`/learn/sessions?offset=${offset}`, { signal: controller.signal });
      if (!response.ok) throw new Error('Could not load saved lessons.');
      const { lessons, next_offset } = await response.json();
      if (controller.signal.aborted) return;
      for (const { id, settings, updated, completed } of lessons) {
        const item = document.createElement('button');
        item.type = 'button';
        item.className = 'satellite-action quiet';
        const date = new Date(updated * 1000).toLocaleString();
        const scene = [...scenario.options].find(o => o.value === settings.scenario);
        item.textContent = `${names[settings.target]} · ${settings.level}${scene ? ` · ${scene.text}` : ''} · ` +
          `${names[settings.primary]} explanations · ${completed} completed · ${date}`;
        item.onclick = () => openLesson(`/conversations/${encodeURIComponent(id)}/load`, { current: 'archive' });
        sessions.append(item);
      }
      more.hidden = next_offset == null;
      more.onclick = () => listLessons(next_offset);
      setupStatus.textContent = sessions.childElementCount ? '' : 'No saved lessons yet.';
    } catch (error) {
      if (!controller.signal.aborted) setupStatus.textContent = error.message;
    }
  }
  function showSaved(saved) {
    listing?.abort();
    sessions.replaceChildren();
    setupStatus.textContent = '';
    toggle.textContent = saved ? 'Start a new lesson' : 'Continue a saved lesson';
    picker.hidden = !saved;
    form.hidden = $('learn-continue').hidden = saved;
    if (saved) listLessons(0);
  }
  toggle.onclick = () => showSaved(picker.hidden);
  dialog.addEventListener('close', () => listing?.abort());
  button.addEventListener('click', () => {
    showSaved(false);
    dialog.showModal();
  });
  $('learn-cancel').addEventListener('click', () => dialog.close());
  form.addEventListener('submit', async event => {
    event.preventDefault();
    await openLesson('/learn/start', Object.fromEntries(new FormData(form)));
  });
  async function openLesson(path, body) {
    if ($('learn-continue').disabled) return;
    listing?.abort();
    picker.inert = toggle.disabled = $('learn-continue').disabled = $('learn-cancel').disabled = true;
    try {
      const result = await post(path, body);
      dialog.close();
      await openChat(result.revision);
      await sync();
    } catch (error) {
      $('learn-setup-status').textContent = error.message;
    } finally {
      picker.inert = toggle.disabled = $('learn-continue').disabled = $('learn-cancel').disabled = false;
    }
  }
  dialog.addEventListener('cancel', event => {
    if ($('learn-continue').disabled) event.preventDefault();
  });
  retry.addEventListener('click', () => sendTurn({}));
  stopButton.addEventListener('click', () => stop().catch(error => { feedback.textContent = error.message; }));

  return {
    apply, stop, submit: text => sendTurn({ text }),
    micDisconnected(session) {
      if (state?.session !== session) return;
      micState = 'off';
      localNotice = 'Microphone disconnected. You can still type your answers.';
      render();
    },
    get active() { return !!state?.session; },
    get session() { return state?.session || null; },
    destroy() {
      stickers.destroy();
      stop({ keepalive: true }).catch(() => {});
      inFlight?.abort();
      if (state?.session) satellite.disconnectLearning(state.session);
    },
  };
}
