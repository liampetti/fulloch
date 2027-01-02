// Insights panel: the persistent notification-card inbox.
//
// Cards are suggestions — this module renders them, collects the user's
// explicit confirm, and posts to the notification routes. Nothing here can
// change the world without a click: world-changing actions open a confirm
// step showing the exact payload (full automation YAML before any create)
// before the POST goes out.
//
// The dashboard's /stream subscriber forwards card changes to applyEvent.

import { createArtifactCards } from './artifact-cards.js';

const KIND_LABELS = {
  insight: 'Insight',
  automation_suggestion: 'Automation suggestion',
  fact_suggestion: 'Suggested fact',
  fact_review: 'Fact review',
  guidance_proposal: 'Learning suggestion',
  learned: 'Learned',
  report: 'Report',
  event: 'Event',
};

const ACTION_LABELS = {
  read_aloud: 'Read aloud',
  open_report: 'Open report',
  run_deep_think: 'Deep Think report',
  add_calendar_event: 'Add to calendar',
  add_todo: 'Add to list',
  create_automation: 'Review automation',
  remember_fact: 'Remember or edit',
  save_playbook: 'Save playbook',
  save_correction: 'Save correction',
  dismiss: 'Dismiss',
};

// Cheap, read-only-ish actions confirm with a single click. Everything that
// changes the world gets the full payload-preview confirm step.
const DIRECT_ACTIONS = new Set(['read_aloud', 'open_report', 'run_deep_think', 'dismiss']);

// Mirrors server/routes_notifications.py REPORT_URL_RE and artifact-cards.js.
const REPORT_URL_RE = /^\/reports\/fulloch-reports\/(?:[0-9]{8}T[0-9]{12}Z-[a-z0-9-]{1,64}-[0-9a-f]{8}(?:-partial)?|[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9a-f]{8})$/;

export function createNotifications({ lifetime, connectSpeaker }) {
  const badge = document.getElementById('notifications-badge');
  const listEl = document.getElementById('notifications-list');
  const statusEl = document.getElementById('notifications-status');
  const following = document.getElementById('following');
  const watchForm = document.getElementById('following-form');
  const watchError = document.getElementById('following-error');
  const savedRoutines = document.getElementById('saved-routines');
  const preferences = document.getElementById('saved-preferences');
  let inboxScope;
  let routines = [];
  let cards = [];
  let session = new AbortController();
  let scope = '';
  // Cards may embed one bounded HA chart (temperature/light timeline). The
  // chat artifact renderers already know how to draw those; submitCommand is
  // unused because chart cards carry no interactive controls.
  const artifactCards = createArtifactCards({ submitCommand: () => {} });

  const showStatus = (text) => {
    if (!statusEl) return;
    statusEl.textContent = text;
    statusEl.hidden = !text;
    if (text) lifetime.setTimeout(() => { if (statusEl.textContent === text) statusEl.hidden = true; }, 6000);
  };

  const renderBadge = (unread) => {
    if (!badge) return;
    const n = Number(unread) || 0;
    badge.textContent = n > 99 ? '99+' : String(n);
    badge.hidden = n === 0;
  };

  const request = async (path, options = {}) => {
    const {signal} = session;
    const headers = {...options.headers};
    if (scope) headers['X-Insights-Scope'] = scope;
    const response = await fetch(path, {...options, signal, headers, cache: 'no-store'});
    let data = null;
    try { data = await response.json(); } catch { /* empty body */ }
    signal.throwIfAborted();
    if (!response.ok) {
      if (response.status === 401 || response.headers.has('X-Insights-Reset')) resetProfile(false);
      const detail = data && data.detail ? data.detail : `Request failed (${response.status})`;
      throw new Error(Array.isArray(detail) ? detail.map(e => e.msg).join('; ') : detail);
    }
    const responseScope = response.headers.get('X-Insights-Scope');
    if (responseScope) {
      if (scope && scope !== responseScope) {
        resetProfile(false);
        throw new Error('Profile changed. Reopen Insights.');
      }
      scope = responseScope;
    }
    return data;
  };

  const post = (path, body) => request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const showError = e => {
    if (e.name === 'AbortError') return;
    if (following.open) watchError.textContent = e.message;
    else showStatus(e.message);
  };

  const localCard = (id) => cards.find((c) => c.id === id);

  const proactivePanel = document.getElementById('proactive-panel');
  const runButton = document.getElementById('proactive-run');
  const state = document.getElementById('proactive-state');
  const reason = document.getElementById('proactive-reason');
  const runsDetails = document.getElementById('proactive-runs');
  const runsList = document.getElementById('proactive-runs-list');

  const RUN_OUTCOMES = {
    ok: 'Completed', invalid: 'Findings dropped (invalid format)',
    error: 'Failed', cancelled: 'Cancelled',
    timeout: 'Timed out', interrupted: 'Interrupted',
  };

  // Transparency: show what each recent run actually checked and produced,
  // including why findings were dropped, so runs stop feeling random.
  const renderRecentRuns = (runs) => {
    runsList.replaceChildren();
    for (const run of runs || []) {
      const li = document.createElement('li');
      const when = run.at ? new Date(run.at * 1000).toLocaleString() : 'Unknown time';
      const outcome = RUN_OUTCOMES[run.outcome] || run.outcome || 'Incomplete';
      const topics = Array.isArray(run.topics) ? run.topics : [];
      const detail = [];
      if (topics.length) detail.push(`Checked: ${topics.join(', ')}`);
      if (run.lookback) detail.push(`Lookback: ${run.lookback}`);
      if (typeof run.tool_calls === 'number') detail.push(`${run.tool_calls} tool call${run.tool_calls === 1 ? '' : 's'}`);
      if (run.outcome === 'ok') {
        detail.push(`${run.findings || 0} finding${run.findings === 1 ? '' : 's'}`);
        detail.push(`${run.cards || 0} card${run.cards === 1 ? '' : 's'} created`);
        const dropped = Object.entries(run.dropped || {});
        if (dropped.length) detail.push(`Dropped: ${dropped.map(([why, n]) => `${why} (${n})`).join('; ')}`);
      }
      if (run.budget_exhausted) detail.push('Tool budget exhausted');
      // Early exits and dropped payloads explain themselves instead of
      // leaving the user guessing why a run stayed silent.
      if (run.reason) detail.push(run.reason);
      if (run.drop_reason) detail.push(run.drop_reason);
      const strong = document.createElement('strong');
      strong.textContent = `${when} — ${outcome}`;
      li.append(strong);
      if (detail.length) {
        const p = document.createElement('span');
        p.textContent = detail.join(' · ');
        li.append(p);
      }
      runsList.append(li);
    }
    runsDetails.hidden = !runs || !runs.length;
  };

  let timer, statusSequence = 0, submitting = false, refreshAfterRun = false;
  const setText = (id, text) => { document.getElementById(`proactive-${id}`).textContent = text; };
  const refreshProactive = async () => {
    lifetime.clearTimeout(timer);
    if (submitting || document.getElementById('notifications').hidden) return;
    const sequence = ++statusSequence;
    let delay = 15000;
    try {
      const data = await request('/notifications/proactive');
      if (sequence !== statusSequence || lifetime.destroyed) return;
      const off = ['disabled', 'stopped'].includes(data.reason);
      const working = ['queued', 'running'].includes(data.reason);
      const label = off ? 'Disabled' : data.reason && !working ? 'Waiting' : 'Active';
      state.textContent = state.dataset.state = label;
      reason.textContent = data.message;
      reason.hidden = !data.message;
      setText('last', data.last_run ? new Date(data.last_run * 1000).toLocaleString() : 'None since startup');
      setText('next', data.next_run ? new Date(data.next_run * 1000).toLocaleString() : working ? 'After this run' : 'Unscheduled');
      setText('budget', `${data.runs_today} / ${data.daily_limit}`);
      setText('saved', data.active_saved == null ? 'Unavailable' : `${data.active_saved} active`);
      renderRecentRuns(data.recent_runs);
      runButton.disabled = data.reason !== null;
      if (working) delay = 3000;
      proactivePanel.hidden = false;
      if (refreshAfterRun && !working) {
        // Household card broadcasts are suppressed. Fetch the inbox once
        // after a requested run finishes, even if it finished between polls.
        refreshAfterRun = false;
        void load();
      }
    } catch (e) {
      if (e.name === 'AbortError' || sequence !== statusSequence) return;
      proactivePanel.hidden = true;
      showError(e);
    }
    if (sequence === statusSequence) timer = lifetime.setTimeout(refreshProactive, delay);
  };
  runButton.addEventListener('click', async () => {
    submitting = runButton.disabled = true;
    ++statusSequence;
    const {signal} = session;
    try {
      await post('/notifications/proactive/run', {});
      refreshAfterRun = true;
      showStatus('Investigation requested. Only supported findings create cards.');
    } catch (e) { showError(e); }
    finally {
      if (!signal.aborted) {
        submitting = false;
        void refreshProactive();
      }
    }
  });

  // Previously saved personal overrides remain inspectable and removable.
  const refreshPreferences = async () => {
    preferences.replaceChildren();
    if (inboxScope === 'Household') return;
    try {
      for (const name of ['corrections', 'playbooks']) {
        const path = `/notifications/preferences/${name}`;
        const entries = await request(path);
        if (!following.open) return;
        for (const row of entries) {
          const section = document.createElement('section');
          const text = document.createElement('p');
          // Lifecycle bookkeeping (timestamps, usage counts, provenance) is
          // for the store, not for the preferences list.
          const META = ['id', 'source', 'created_at', 'last_used', 'use_count', 'archived_at', 'variants', 'corrections'];
          text.textContent = (name === 'corrections' ? 'Correction: ' : 'Research instructions: ')
            + Object.entries(row).filter(([k, v]) => !META.includes(k) && v).map(([,v]) => v).join(' · ');
          const button = document.createElement('button');
          button.className = 'satellite-action quiet';
          button.textContent = 'Remove';
          button.onclick = async () => {
            if (!window.confirm(`Remove “${row.trigger}”?`)) return;
            try {
              await post(`${path}/${row.id}/delete`);
              section.remove();
            } catch (e) { showError(e); }
          };
          section.append(text, button);
          preferences.append(section);
        }
      }
    } catch (e) { showError(e); }
  };

  const routineCard = row => {
    const section = document.createElement('section');
    section.className = 'notification-card';
    const title = document.createElement('strong');
    title.textContent = `${row.kind === 'scene' ? 'Scene' : 'Script'}: ${row.phrases.join(' / ')}`;
    section.append(title);
    const preview = JSON.stringify(row.config, null, 2);
    if (row.state !== 'ready') {
      const body = document.createElement('p');
      body.className = 'notification-body';
      body.textContent = row.state === 'draft' ? 'Review before installing in Home Assistant.'
        : 'Installation uncertain. Check Home Assistant, then verify.';
      const config = document.createElement('pre');
      config.style.overflow = 'auto';
      config.textContent = preview;
      section.append(body, config);
    }
    const action = {draft: 'install', uncertain: 'verify', ready: 'alias'}[row.state];
    const actions = document.createElement('div');
    actions.className = 'notification-actions';
    for (const op of [action, 'forget']) {
      const btn = document.createElement('button');
      btn.className = 'satellite-action quiet';
      btn.textContent = {install: 'Install in HA', verify: 'Verify', alias: 'Add phrase', forget: 'Forget'}[op];
      btn.onclick = async () => {
        const phrase = op === 'alias' ? window.prompt('Alternative phrase after “run routine”') : '';
        if (op === 'alias' && !phrase) return;
        if (op === 'install' && !window.confirm(`Install this ${row.kind} in HA?\n${preview}`)) return;
        if (op === 'forget' && !window.confirm('Forget this shortcut? Any installed script or scene stays in HA.')) return;
        btn.disabled = true;
        try {
          await post(`/notifications/routines/${row.id}/${op}?phrase=${encodeURIComponent(phrase)}`);
          if (op === 'install' || op === 'verify') showStatus('Routine verified in Home Assistant.');
        } catch (e) {
          if (e.name === 'AbortError') return;
          showError(e);
        }
        await refreshRoutines();
      };
      actions.append(btn);
    }
    section.append(actions);
    return section;
  };
  const refreshRoutines = async () => {
    if (inboxScope) return;
    try {
      const rows = await request('/notifications/routines');
      routines = rows.filter(r => Array.isArray(r.phrases) && ['draft', 'uncertain', 'ready'].includes(r.state));
      savedRoutines.replaceChildren(...routines.filter(r => r.state === 'ready').map(routineCard));
      render();
    } catch (e) { showError(e); }
  };
  const refreshWatches = async () => {
    try {
      const {items, enabled, web_enabled} = await request('/notifications/following');
      void refreshProactive();
      if (!following.open) return;
      watchForm.elements.external.parentElement.hidden = !web_enabled;
      if (!web_enabled) watchForm.elements.external.checked = false;
      document.getElementById('following-status').textContent = enabled
        ? 'Fulloch checks while idle and alerts you when something changes.'
        : 'Checks are paused until proactive investigations are running.';
      const list = document.getElementById('following-items');
      list.replaceChildren();
      for (const row of items) {
        const item = document.createElement('section');
        item.className = 'notification-card';
        const text = document.createElement('p');
        const state = row.expired ? 'Expired' : row.paused ? 'Paused' : row.external && !web_enabled
          ? 'Web access disabled' : row.due * 1000 <= Date.now()
          ? 'Queued' : `Next: ${new Date(row.due * 1000).toLocaleString()}`;
        text.textContent = `${row.external ? 'Web · ' : ''}${row.question} · ${row.hours}h · ${state} · ${row.last || 'No baseline yet'}`;
        item.append(text);
        for (const event of row.history) {
          const line = document.createElement('p');
          line.textContent = `${new Date(event.at * 1000).toLocaleString()} · ${event.status} ${event.value}`;
          item.append(line);
        }
        for (const op of [row.paused ? 'resume' : 'pause', 'check', 'delete']) {
          const button = document.createElement('button');
          button.className = 'satellite-action quiet';
          button.textContent = op === 'check' ? (row.paused ? 'Resume & check' : 'Check now') : op[0].toUpperCase() + op.slice(1);
          button.onclick = async () => {
            if (op === 'delete' && !window.confirm('Delete this investigation and history?')) return;
            try {
              await post(`/notifications/following/${row.id}/${op}`);
              await refreshWatches();
            } catch (e) { showError(e); }
          };
          item.append(button);
        }
        list.append(item);
      }
    } catch (e) { showError(e); }
  };
  document.getElementById('saved-checks').onclick = () => {
    following.showModal();
    void refreshWatches();
    void refreshPreferences();
  };
  document.getElementById('following-close').onclick = () => following.close();
  const clearSaved = () => {
    watchForm.reset();
    watchForm.elements.external.parentElement.hidden = true;
    watchError.textContent = '';
    document.getElementById('following-status').textContent = '';
    document.getElementById('following-items').replaceChildren();
    preferences.replaceChildren();
  };
  following.onclose = clearSaved;
  watchForm.addEventListener('submit', async event => {
    event.preventDefault();
    const submit = watchForm.querySelector('button');
    if (submit.disabled) return;
    const question = watchForm.elements.question.value.trim();
    const external = watchForm.elements.external.checked;
    if (external && !window.confirm(`Send this exact query to SearXNG daily?\n${question}`)) return;
    watchError.textContent = '';
    submit.disabled = true;
    try {
      await post('/notifications/following', {question, external, hours: 24});
      watchForm.reset();
      await refreshWatches();
    } catch (e) { showError(e); }
    finally { submit.disabled = false; }
  });

  const markSeen = (card) => {
    if (!card || card.status !== 'new') return;
    card.status = 'seen';
    // Fade the card immediately so the click gets feedback without waiting
    // for the server echo (which render() would otherwise suppress).
    const node = listEl.querySelector(`.notification-card[data-id="${CSS.escape(card.id)}"]`);
    if (node) node.dataset.status = 'seen';
    renderBadge(cards.filter((c) => c.status === 'new').length);
    post(`/notifications/${encodeURIComponent(card.id)}/read`).catch(() => {});
  };

  const removeCard = (id) => {
    cards = cards.filter((c) => c.id !== id);
    render();
    renderBadge(cards.filter((c) => c.status === 'new').length);
  };

  // The header "x" and the card's own Dismiss action share one path: the
  // server transition decides what is dismissable, then the card leaves the
  // inbox (status "dismissed" — no longer new, no longer shown).
  const dismissCard = async (card, button) => {
    if (button) button.disabled = true;
    try {
      await post(`/notifications/${encodeURIComponent(card.id)}/dismiss`);
      removeCard(card.id);
      showStatus('Card dismissed.');
    } catch (e) {
      if (button) button.disabled = false;
      showError(e);
    }
  };

  // Read-aloud stop control: while this tab's speaker reads a card aloud its
  // button becomes a stop button — the same contract as the document viewer's
  // speaker icon — so the user can silence it at any time. Cleared by the
  // speaker's playback ending after tts_end, by an explicit stop, or by the
  // /status backstop when a request never produced audio.
  let speakingCardId = null;
  let speakingSatelliteId = null;
  let idleGraceTimer = null;

  const clearSpeaking = () => {
    speakingCardId = null;
    speakingSatelliteId = null;
    lifetime.clearTimeout(idleGraceTimer);
    idleGraceTimer = null;
  };

  const stopSpeaking = async () => {
    const satelliteId = speakingSatelliteId;
    clearSpeaking();
    render();
    try {
      await post('/stop', satelliteId ? { satellite_id: satelliteId } : {});
    } catch (e) { showError(e); }
  };

  const afterAction = (card, action, result) => {
    showStatus(result || 'Done.');
    const fresh = localCard(card.id);
    if (fresh && fresh.status !== 'done') {
      fresh.status = DIRECT_ACTIONS.has(action.type)
        && card.actions.some(a => !DIRECT_ACTIONS.has(a.type)) ? 'seen' : 'done';
    }
    if (fresh && ['create_automation', 'add_todo', 'add_calendar_event'].includes(action.type)) {
      fresh.write_result = result;
    }
    render();
    renderBadge(cards.filter((c) => c.status === 'new').length);
  };

  const confirmText = (action) => {
    if (action.type === 'add_calendar_event') {
      const when = action.time ? ` at ${action.time}` : '';
      return `Add "${action.summary}" on ${action.date}${when} to your calendar?`;
    }
    if (action.type === 'add_todo') return `Add "${action.item}" to your todo / shopping list?`;
    if (action.type === 'remember_fact') return action.until
      ? `Remember this fact through ${action.until}?` : 'Remember this fact for future conversations?';
    if (action.type === 'save_playbook') return `Save this as a research playbook for "${action.trigger}"?`;
    if (action.type === 'save_correction') return 'Save this response preference?';
    return 'Create this automation?';
  };

  const runAction = async (card, action, button) => {
    if (action.type === 'open_report') {
      markSeen(card);
      return; // the anchor navigates
    }
    if (action.type === 'dismiss') {
      await dismissCard(card, button);
      return;
    }
    button.disabled = true;
    try {
      const payload = { type: action.type };
      if (action.type === 'remember_fact') payload.text = action.fact;
      if (action.type === 'read_aloud') {
        // Name the speaker exactly like the chat's replay button: the audio
        // goes to this device only, never to every connected satellite.
        const speakerId = await connectSpeaker?.();
        if (!speakerId) throw new Error('speaker connection failed');
        payload.satellite_id = speakerId;
      }
      const data = await post(`/notifications/${encodeURIComponent(card.id)}/action`, payload);
      if (action.type === 'read_aloud') {
        // The card's button turns into a stop button while this speaker reads.
        speakingCardId = card.id;
        speakingSatelliteId = payload.satellite_id;
        lifetime.clearTimeout(idleGraceTimer);
        idleGraceTimer = null;
      }
      afterAction(card, action, data && data.result);
    } catch (e) {
      showError(e);
    } finally {
      if (button.isConnected) button.disabled = false;
    }
  };

  const openConfirm = (card, action, panel) => {
    panel.hidden = false;
    const preview = panel.querySelector('[data-role="preview"]');
    preview.textContent = '';
    const prompt = document.createElement('p');
    prompt.textContent = confirmText(action);
    preview.append(prompt);
    let editor;
    if (action.type === 'remember_fact') {
      editor = document.createElement('input');
      editor.type = 'text';
      editor.setAttribute('aria-label', 'Suggested fact');
      editor.value = action.fact;
      editor.maxLength = 200;
      editor.minLength = 10;
      editor.required = true;
      preview.append(editor);
      editor.focus();
    }
    if (action.type === 'create_automation') {
      const pre = document.createElement('pre');
      pre.textContent = action.automation_yaml || '';
      preview.append(pre);
    }
    if (action.type === 'save_playbook') {
      // The exact payload approval will save, before any POST goes out.
      const pre = document.createElement('pre');
      pre.textContent = `Steps:\n${action.steps || ''}\n\nDone when: ${action.completion || ''}`;
      preview.append(pre);
    }
    const confirmBtn = panel.querySelector('[data-role="confirm"]');
    confirmBtn.onclick = async () => {
      if (editor && !editor.reportValidity()) return;
      confirmBtn.disabled = true;
      panel.hidden = true;
      await runAction(card, editor ? { ...action, fact: editor.value } : action, confirmBtn);
    };
    const cancelBtn = panel.querySelector('[data-role="cancel"]');
    cancelBtn.onclick = () => { panel.hidden = true; };
  };

  const buildCard = (card) => {
    const section = document.createElement('article');
    section.className = 'notification-card';
    section.dataset.id = card.id;
    section.dataset.status = card.status;

    const head = document.createElement('div');
    head.className = 'notification-head';
    const kind = document.createElement('span');
    kind.className = 'notification-kind';
    kind.textContent = KIND_LABELS[card.kind] || card.kind;
    head.append(kind);
    if (card.status === 'done') {
      const done = document.createElement('span');
      done.className = 'notification-kind notification-done';
      done.textContent = card.write_result ? 'Reviewed' : 'Done';
      head.append(done);
    }
    const time = document.createElement('time');
    time.className = 'notification-time';
    const created = card.created ? new Date(card.created) : null;
    if (created && !Number.isNaN(created.getTime())) {
      time.dateTime = created.toISOString();
      time.textContent = created.toLocaleString();
    }
    head.append(time);
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'notification-close';
    close.textContent = '×';
    close.setAttribute('aria-label', 'Dismiss card');
    close.title = 'Dismiss';
    close.addEventListener('click', (event) => {
      event.stopPropagation();
      void dismissCard(card, close);
    });
    head.append(close);
    section.append(head);

    const title = document.createElement('strong');
    title.className = 'notification-title';
    title.textContent = card.title || '';
    section.append(title);

    if (card.body) {
      const body = document.createElement('p');
      body.className = 'notification-body';
      body.textContent = card.body;
      section.append(body);
    }
    if (card.artifact && typeof card.artifact === 'object') {
      // A timeline the investigation retrieved, drawn by the shared
      // artifact renderers; unknown or malformed types render nothing.
      for (const node of artifactCards.renderArtifacts([card.artifact])) {
        section.append(node);
      }
    }
    if (card.write_result) {
      const result = document.createElement('p');
      result.className = 'notification-result';
      result.textContent = card.write_result;
      section.append(result);
    }

    if (Array.isArray(card.evidence) && card.evidence.length) {
      const details = document.createElement('details');
      details.className = 'notification-evidence';
      const summary = document.createElement('summary');
      summary.textContent = `Evidence (${card.evidence.length})`;
      details.append(summary);
      const ul = document.createElement('ul');
      for (const item of card.evidence) {
        const li = document.createElement('li');
        const where = [item.source, item.ref].filter(Boolean).join(' · ');
        if (where) {
          const b = document.createElement('b');
          b.textContent = where;
          li.append(b, ' ');
        }
        li.append(document.createTextNode(item.detail || ''));
        ul.append(li);
      }
      details.append(ul);
      details.addEventListener('toggle', () => { if (details.open) markSeen(card); });
      section.append(details);
    }

    const actions = document.createElement('div');
    actions.className = 'notification-actions';
    const panel = document.createElement('div');
    panel.className = 'notification-confirm';
    panel.hidden = true;
    const preview = document.createElement('div');
    preview.dataset.role = 'preview';
    const confirmBtn = document.createElement('button');
    confirmBtn.type = 'button';
    confirmBtn.className = 'satellite-action';
    confirmBtn.dataset.role = 'confirm';
    confirmBtn.textContent = 'Confirm';
    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'satellite-action quiet';
    cancelBtn.dataset.role = 'cancel';
    cancelBtn.textContent = 'Cancel';
    panel.append(preview, confirmBtn, cancelBtn);

    const finished = card.status === 'done';
    for (const action of card.actions || []) {
      if (action.type === 'open_report') {
        const url = card.report_url;
        if (typeof url !== 'string' || !REPORT_URL_RE.test(url)) continue;
        const link = document.createElement('a');
        link.className = 'satellite-action quiet';
        link.href = url;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.textContent = ACTION_LABELS.open_report;
        link.addEventListener('click', () => markSeen(card));
        actions.append(link);
        continue;
      }
      const button = document.createElement('button');
      button.type = 'button';
      const reading = action.type === 'read_aloud' && speakingCardId === card.id;
      button.className = reading ? 'satellite-action stop'
        : action.type === 'dismiss' ? 'satellite-action quiet' : 'satellite-action';
      button.textContent = reading ? 'Stop reading' : (ACTION_LABELS[action.type] || action.type);
      if (reading) {
        // Stays live even once the card is marked done — stopping must always
        // be possible while audio plays.
        button.setAttribute('aria-label', 'Stop reading aloud');
        button.title = 'Stop reading aloud';
        button.addEventListener('click', () => { void stopSpeaking(); });
      } else {
        button.disabled = finished && action.type !== 'dismiss';
        button.addEventListener('click', () => {
          markSeen(card);
          if (DIRECT_ACTIONS.has(action.type)) {
            void runAction(card, action, button);
          } else {
            openConfirm(card, action, panel);
          }
        });
      }
      actions.append(button);
    }
    section.append(actions, panel);
    // Clicking anywhere else on the card marks it read (no longer a new
    // notification); buttons, links and the evidence disclosure keep their
    // own behaviour.
    section.addEventListener('click', (event) => {
      if (event.target.closest('button, a, summary, input, details, .notification-confirm')) return;
      markSeen(card);
    });
    return section;
  };

  const render = () => {
    // Keep an open review in place when the server echoes markSeen or
    // another card arrives. A terminal transition still closes the review.
    const reviews = new Map([...listEl.querySelectorAll('.notification-card[data-id]')]
      .filter(el => !el.querySelector('.notification-confirm').hidden || el.querySelector('details[open]'))
      .map(el => [el.dataset.id, el]));
    listEl.textContent = '';
    const visible = cards.filter((c) => c.status !== 'dismissed' && c.status !== 'expired');
    for (const row of routines) {
      if (row.state !== 'ready') listEl.append(routineCard(row));
    }
    if (!visible.length && !listEl.childElementCount) {
      const empty = document.createElement('p');
      empty.className = 'notification-empty';
      empty.textContent = 'No insights yet. When Fulloch notices something worth knowing, it will appear here.';
      listEl.append(empty);
      return;
    }
    for (const card of visible) {
      const review = card.status === 'seen' && reviews.get(card.id);
      listEl.append(review || buildCard(card));
    }
  };

  const mergeCard = (card) => {
    if (!card || !card.id) return;
    const existing = localCard(card.id);
    if (existing) Object.assign(existing, card);
    else cards.unshift(card);
  };

  const applyEvent = (event) => {
    const seenEcho = event.card?.status === 'seen' && localCard(event.card.id)?.status === 'seen';
    mergeCard(event.card);
    if (!seenEcho) render();
    if (typeof event.unread === 'number') renderBadge(event.unread);
    else renderBadge(cards.filter((c) => c.status === 'new').length);
  };

  const load = async () => {
    try {
      const data = await request('/notifications');
      inboxScope = data.scope;
      const personal = data.scope === 'Personal';
      runButton.hidden = document.getElementById('proactive-settings').hidden = personal;
      void refreshProactive();
      void refreshRoutines();
      cards = Array.isArray(data.cards) ? data.cards : [];
      const title = document.querySelector('#notifications h1');
      if (title) title.textContent = data.scope ? `${data.scope} Insights` : 'Insights';
      render();
      renderBadge(data.unread);
    } catch (e) {
      if (e.name === 'AbortError') return;
      listEl.textContent = '';
      const error = document.createElement('p');
      error.className = 'notification-empty';
      error.textContent = 'Could not load insights.';
      listEl.append(error);
      console.warn('notifications load failed', e);
    }
  };

  const refreshBadge = async () => {
    if (!document.getElementById('notifications').hidden) return load();
    try {
      const data = await request('/notifications?summary=1');
      renderBadge(data.unread);
    } catch { /* badge stays as-is */ }
  };

  const resetProfile = (refresh = true) => {
    session.abort();
    ++statusSequence;
    lifetime.clearTimeout(timer);
    proactivePanel.hidden = runButton.disabled = true;
    submitting = refreshAfterRun = false;
    setText('saved', '');
    renderRecentRuns([]);
    session = new AbortController();
    scope = '';
    cards = [];
    listEl.replaceChildren();
    renderBadge(0);
    showStatus('');
    document.querySelector('#notifications h1').textContent = 'Insights';
    inboxScope = undefined;
    routines = [];
    savedRoutines.replaceChildren();
    following.close();
    clearSaved();
    if (refresh) void refreshBadge();
  };
  return {
    load, refreshBadge, applyEvent, resetProfile,
    // Playback feedback from the dashboard's satellite. A quiet that follows
    // tts_end means the reading finished; a mid-stream pause (synthesis
    // briefly behind playback) must not clear the stop button.
    playbackChanged(playing, streamEnded) {
      if (playing || !speakingCardId || !streamEnded) return;
      clearSpeaking();
      render();
    },
    // /status backstop: if the server reports idle for a sustained stretch
    // while a card claims to be reading — dead socket, vanished satellite —
    // don't leave the stop button hanging. 90s covers speak_proactive's 60s
    // wait for a busy voice line before generation even begins.
    assistantState(state) {
      if (!speakingCardId) return;
      if (state !== 'idle') {
        lifetime.clearTimeout(idleGraceTimer);
        idleGraceTimer = null;
        return;
      }
      if (idleGraceTimer === null) {
        idleGraceTimer = lifetime.setTimeout(() => {
          idleGraceTimer = null;
          if (speakingCardId) { clearSpeaking(); render(); }
        }, 90000);
      }
    },
  };
}
