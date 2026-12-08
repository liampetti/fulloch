const names = { en: 'English', de: 'German', fr: 'French' };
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
  const stopButton = $('learn-stop');
  const retry = $('learn-retry');
  const feedback = $('learn-status');
  let state = null;
  let enabled = false;
  let locked = false;
  let inFlight = null;
  let firstPromptRequested = false;
  let micState = 'off';
  let micAttempt = null;
  let localNotice = '';

  function render() {
    const active = Boolean(state?.session);
    $('learn-cards').hidden = !state || locked;
    if (state) {
      const { primary, target, level, correction } = state.settings;
      $('learn-settings').textContent =
        `${names[target]} practice · ${names[primary]} explanations · ${level[0].toUpperCase() + level.slice(1)} · ${styles[correction]}`;
      $('learn-state').textContent = active
        ? `Practice active. Home Assistant controls are unavailable.${state.voice ? '' : ' Microphone practice is unavailable; you can type.'}`
        : enabled ? 'Session stopped. Select this conversation in history to resume.'
          : 'Saved practice. This conversation is read-only.';
      $('learn-progress').textContent = `${state.completed} ${state.completed === 1 ? 'task' : 'tasks'} completed`;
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
    setComposer({ learning: !!state, locked, available: active && !!state.task && !inFlight && !state.busy });
  }

  async function sendTurn(fields) {
    if (!state?.session || inFlight) return;
    const session = state.session;
    const controller = inFlight = new AbortController();
    localNotice = 'Tutor is replying…';
    render();
    try {
      await post('/learn/turn', { session, ...fields }, { signal: controller.signal });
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
    if (state?.session && !state.task && !firstPromptRequested) {
      firstPromptRequested = true;
      sendTurn({});
    }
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

  function apply(learning, exclusive, learnEnabled = enabled) {
    const previous = state?.session;
    const changed = previous !== learning?.session;
    if (changed) {
      inFlight?.abort();
      inFlight = null;
      if (previous) satellite.disconnectLearning(previous);
      micAttempt = null;
      micState = 'off';
      localNotice = '';
      firstPromptRequested = false;
    }
    state = learning;
    enabled = learnEnabled === true;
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
  button.addEventListener('click', () => {
    $('learn-setup-status').textContent = '';
    dialog.showModal();
  });
  $('learn-cancel').addEventListener('click', () => dialog.close());
  form.addEventListener('submit', async event => {
    event.preventDefault();
    $('learn-continue').disabled = true;
    $('learn-cancel').disabled = true;
    try {
      const result = await post('/learn/start', Object.fromEntries(new FormData(form)));
      dialog.close();
      await openChat(result.revision);
      await sync();
    } catch (error) {
      $('learn-setup-status').textContent = error.message;
    } finally {
      $('learn-continue').disabled = false;
      $('learn-cancel').disabled = false;
    }
  });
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
    destroy() {
      stop({ keepalive: true }).catch(() => {});
      inFlight?.abort();
      if (state?.session) satellite.disconnectLearning(state.session);
    },
  };
}
