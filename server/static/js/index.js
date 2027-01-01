import { escapeHtml } from './browser-utils.js';
import { createLifetime } from './browser-lifetime.js';
import { createChatUI } from './chat-ui.js';
import { createChatSidebar } from './chat-sidebar.js';
import { createBrowserSatellite } from './browser-satellite.js';
import { createBrandLogo } from './brand-logo.js';
import { createSatelliteSetup } from './satellite-setup.js';
import { createLanguageLearning } from './language-learning.js';
import { createNotifications } from './notifications.js';
import { createProfiles } from './profiles.js';
import { createVoiceWizard } from './voice-id.js';
import { createNowPlaying } from './music.js';

const lifetime = createLifetime();
const nowPlaying = createNowPlaying(document.getElementById('now-playing'), lifetime,
  document.getElementById('music-toggle'), () => sidebar.closeMobile());
const brandLogo = createBrandLogo(document.getElementById('brand-logo'));
let activeChatId = null;
let exclusiveStatus = null;
const tab = Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('');
const chatUI = createChatUI({
  tab,
  onExclusiveChange: () => pollStatus(),
  submitPractice: text => learning.submit(text),
  getLearningSession: () => learning.session,
  connectSpeaker: async () => await satellite.connect(true) ? satellite.id : null,
  getChatContext: () => satellite.chatContext,
  onHistoryChange: () => sidebar.refresh(),
  onNotification: event => event ? notificationsView.applyEvent(event) : notificationsView.refreshBadge(),
  onSelectionChange: (id, chatId) => {
    sidebar.setSelection(id);
    if (chatId && activeChatId !== chatId) {
      activeChatId = chatId;
      renderThinkingJob(null);
      pollStatus();
    }
  },
  onThinking: ev => {
    if (ev.conversation_id && ev.conversation_id !== activeChatId) return;
    const id = ev.job_id || ev.id;
    renderThinkingJob({ ...(thinkingJob?.id === id ? thinkingJob : {}), ...ev, id });
    pollStatus();
  },
});
const satellite = createBrowserSatellite({
  tab,
  onPlaybackChange: (playing, streamEnded) => {
    brandLogo.setTalking(playing);
    // The Insights card's stop button lives and dies with this speaker.
    // (notificationsView is declared below; this callback only ever runs
    // after module evaluation, from a WebSocket event.)
    notificationsView.playbackChanged(playing, streamEnded);
  },
  onLearningDisconnect: session => learning.micDisconnected(session),
});
  // Session cookie auth — the browser sends the cookie automatically on every
  // fetch and WebSocket upgrade. On 401 (session expired after server restart)
  // redirect to /login so the user can re-authenticate.
  const _origFetch = window.fetch.bind(window);
   window.fetch = (url, opts = {}) => {
     if (typeof url === 'string' && url.startsWith('/') && !url.startsWith('//')) {
       const headers = new Headers(opts.headers);
       headers.set('X-Fulloch-Tab', tab);
       opts = { ...opts, headers };
     }
     return _origFetch(url, opts).then((r) => {
     if (r.status === 401) location.href = '/login';
     return r;
     });
   };
  // Busy-status banner: another satellite or browser session is mid-turn.
  // Typed chat shares the server's ``dashboard-text`` pseudo-session, while
  // this tab only has a satellite ID after Voice mode connects. Treat this
  // tab's in-flight typed request as local too; otherwise its own request is
  // incorrectly presented as work happening in another room.
  const busyBanner = document.getElementById('busy-banner');
  const busyBannerText = document.getElementById('busy-banner-text');
  const thinkingJobCard = document.getElementById('thinking-job-card');
  const thinkingJobTask = document.getElementById('thinking-job-task');
  const thinkingJobStage = document.getElementById('thinking-job-stage');
  const thinkingJobOutcome = document.getElementById('thinking-job-outcome');
  const thinkingJobReport = document.getElementById('thinking-job-report');
  const thinkingJobCancel = document.getElementById('thinking-job-cancel');
  const thinkingJobDetails = document.getElementById('thinking-job-details');
  const thinkingJobDiagnostics = document.getElementById('thinking-job-diagnostics');
  let thinkingJob = null;
  const dismissedThinkingJobsKey = 'fulloch.dismissed_thinking_jobs_v1';
  let dismissedThinkingJobs;
  try {
    const saved = JSON.parse(localStorage.getItem(dismissedThinkingJobsKey) || '[]');
    dismissedThinkingJobs = new Set(Array.isArray(saved) ? saved : []);
  } catch { dismissedThinkingJobs = new Set(); }
  const dismissThinkingJob = id => {
    dismissedThinkingJobs.add(id);
    try { localStorage.setItem(dismissedThinkingJobsKey, JSON.stringify([...dismissedThinkingJobs])); } catch {}
    if (thinkingJob?.id === id) renderThinkingJob(null);
  };
  let thinkingReceivedAt = 0;
  let thinkingOutcomeTimer = null;
  let thinkingDismissTimer = null;
  let thinkingDismissDeadline = null;
  const terminalThinkingJob = job => ['READY', 'FAILED', 'CANCELLED'].includes(job?.status);
  const renderThinkingOutcome = () => {
    if (!thinkingJob || !thinkingJobOutcome) return;
    const terminal = terminalThinkingJob(thinkingJob);
    const rawDuration = thinkingJob.job_duration_seconds ?? thinkingJob.elapsed_seconds;
    const duration = rawDuration == null ? NaN : Number(rawDuration);
    const extra = thinkingJob.status === 'RUNNING' ? (Date.now() - thinkingReceivedAt) / 1000 : 0;
    const seconds = Math.floor(Math.max(0, duration + extra));
    const durationText = Number.isFinite(duration)
      ? `${terminal ? 'Duration' : 'Elapsed'}: ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}` : '';
    const sources = Number(thinkingJob.progress?.processed_unique_documents) || 0;
    const sourceStatus = thinkingJob.status === 'FAILED' ? 'collected' : 'reviewed';
    const sourceText = sources ? `${sources} source${sources === 1 ? '' : 's'} ${sourceStatus}` : '';
    thinkingJobOutcome.textContent = [durationText, sourceText].filter(Boolean).join(' · ');
    thinkingJobOutcome.hidden = !thinkingJobOutcome.textContent;
  };
  const renderThinkingJob = (job) => {
    if (job?.id && dismissedThinkingJobs.has(job.id)) return;
    const changedJob = thinkingJob?.id !== job?.id;
    if (changedJob || !['READY', 'FAILED'].includes(job?.status)) {
      if (thinkingDismissTimer !== null) lifetime.clearTimeout(thinkingDismissTimer);
      thinkingDismissTimer = null;
      thinkingDismissDeadline = null;
    }
    thinkingJob = job || null;
    if (job?.id && ['READY', 'FAILED'].includes(job.status)) {
      const finishedAt = Number(job.finished_at || job.updated_at);
      const deadline = Number.isFinite(finishedAt) && finishedAt > 0
        ? finishedAt * 1000 + 300000 : Date.now() + 300000;
      if (thinkingDismissDeadline === null || deadline < thinkingDismissDeadline) {
        if (thinkingDismissTimer !== null) lifetime.clearTimeout(thinkingDismissTimer);
        thinkingDismissDeadline = deadline;
        if (deadline <= Date.now()) {
          dismissThinkingJob(job.id);
          return;
        }
        thinkingDismissTimer = lifetime.setTimeout(() => dismissThinkingJob(job.id), deadline - Date.now());
      }
    }
    thinkingReceivedAt = Date.now();
    if (thinkingJob?.status === 'RUNNING' && thinkingOutcomeTimer === null) {
      thinkingOutcomeTimer = lifetime.setInterval(renderThinkingOutcome, 1000);
    } else if (thinkingJob?.status !== 'RUNNING' && thinkingOutcomeTimer !== null) {
      lifetime.clearInterval(thinkingOutcomeTimer);
      thinkingOutcomeTimer = null;
    }
    if (!thinkingJobCard) return;
    thinkingJobCard.hidden = !thinkingJob;
    if (!thinkingJob) return;
    thinkingJobCard.dataset.status = thinkingJob.status || '';
    if (changedJob && thinkingJobDetails) thinkingJobDetails.open = false;
    if (thinkingJobTask) thinkingJobTask.textContent = thinkingJob.title || thinkingJob.objective || thinkingJob.task || 'Deliberate work';
    const statusLabels = { QUEUED: 'Queued', PAUSED: 'Paused', NEEDS_INPUT: 'Waiting for your answer',
      FAILED: 'Couldn’t complete the report', CANCELLED: 'Cancelled' };
    if (thinkingJobStage) thinkingJobStage.textContent = statusLabels[thinkingJob.status]
      || thinkingJob.stage || (thinkingJob.status === 'READY' ? 'Report ready' : 'Working');
    renderThinkingOutcome();
    if (thinkingJobDiagnostics) {
      const terminal = terminalThinkingJob(thinkingJob);
      const duration = Number(thinkingJob.elapsed_seconds);
      const durationText = Number.isFinite(duration)
        ? `${terminal ? 'Research duration' : 'Elapsed'}: ${duration.toFixed(1)}s` : '';
      const reason = terminal && !['completed', 'complete', 'ready'].includes(thinkingJob.terminal_reason)
        ? String(thinkingJob.terminal_reason || '') : '';
      const cited = thinkingJob.progress?.cited_documents;
      const progressText = Number.isFinite(cited) ? `${cited} source${cited === 1 ? '' : 's'} cited` : '';
      const ack = thinkingJob.acknowledgement_seconds == null ? NaN : Number(thinkingJob.acknowledgement_seconds);
      const jobDuration = Number(thinkingJob.job_duration_seconds);
      const lifecycleText = Number.isFinite(ack)
        ? `Acknowledged in ${ack.toFixed(3)}s · job ${Number.isFinite(jobDuration) ? jobDuration.toFixed(1) : '0.0'}s` : durationText;
      const error = thinkingJob.error || reason;
      thinkingJobDiagnostics.textContent = [thinkingJob.task, lifecycleText, progressText, error]
        .filter(Boolean).join('\n');
    }
    if (thinkingJobReport) {
      const link = String(thinkingJob.partial_artifact_link || '');
      const valid = link.startsWith('/reports/') && !link.startsWith('//');
      thinkingJobReport.hidden = !valid;
      if (valid) {
        thinkingJobReport.href = link;
        thinkingJobReport.textContent = thinkingJob.status === 'FAILED' ? 'Open saved research notes' : 'Open saved report';
      }
      else thinkingJobReport.removeAttribute('href');
    }
    if (thinkingJobCancel) {
      const dismissOnly = terminalThinkingJob(thinkingJob) || thinkingJob.status === 'NEEDS_INPUT';
      thinkingJobCancel.title = dismissOnly ? 'Dismiss Deep Think job' : 'Cancel Deep Think job';
      thinkingJobCancel.setAttribute('aria-label', thinkingJobCancel.title);
    }
  };
  thinkingJobCancel?.addEventListener('click', async () => {
    if (!thinkingJob?.id) return;
    const job = thinkingJob;
    const dismissOnly = terminalThinkingJob(job) || job.status === 'NEEDS_INPUT';
    if (!dismissOnly && !window.confirm('Cancel this Deep Think job?')) return;
    thinkingJobCancel.disabled = true;
    try {
      if (!dismissOnly) {
        const response = await fetch(`/thinking/${encodeURIComponent(job.id)}/cancel`, { method: 'POST' });
        if (!response.ok) {
          // The job may have finished while the confirmation was open.
          const status = await fetch(`/thinking/${encodeURIComponent(job.id)}`);
          const latest = status.ok ? await status.json() : null;
          if (!latest || !(terminalThinkingJob(latest) || latest.status === 'NEEDS_INPUT')) {
            throw new Error('Cancellation failed');
          }
        }
      }
      dismissThinkingJob(job.id);
      pollStatus();
    } catch (e) {
      window.alert('Could not cancel the Deep Think job. Please try again.');
    } finally {
      thinkingJobCancel.disabled = false;
    }
  });
  const setSatelliteBusy = (ownerId, ownerLabel) => {
    const ownTextTurn = ownerId === 'dashboard-text' && chatUI.isTextTurnActive();
    const showBusy = !!ownerId && ownerId !== satellite.id && !ownTextTurn;
    if (busyBanner) busyBanner.hidden = !showBusy;
    if (showBusy && busyBannerText) {
      busyBannerText.textContent = ownerId === 'dashboard-text'
        ? 'Busy — another browser is chatting'
        : ownerLabel
        ? `Busy — talking to ${ownerLabel}`
        : 'Busy — talking to another room';
    }
  };
  // ---- Dashboard views ----
  const viewButtons = document.querySelectorAll('.nav-button[data-view]');
  const views = {
    chat: document.getElementById('chat'),
    notifications: document.getElementById('notifications'),
    facts: document.getElementById('facts'),
    entities: document.getElementById('entities'),
    obsidian: document.getElementById('obsidian'),
    satellites: document.getElementById('satellites'),
  };
  // Insights shares the dashboard's existing SSE subscription. Its read-aloud
  // names this tab's speaker, exactly like the chat's replay button.
  const notificationsView = createNotifications({
    lifetime,
    connectSpeaker: async () => await satellite.connect(true) ? satellite.id : null,
  });
  const chatFooter = document.getElementById('chat-footer');
  const factsList = document.getElementById('facts-list');
  const factsForm = document.getElementById('facts-form');
  const factInput = document.getElementById('fact-input');
  const addFactBtn = document.getElementById('add-fact');
  const factsPath = document.getElementById('facts-path');
  const factsBadge = document.getElementById('facts-badge');
  const factsCapacity = document.getElementById('facts-capacity');

  // Capacity warning: the facts block is capped (facts.block_max_chars in
  // config.yml). Past 80% of the cap the oldest facts are about to fall out
  // of the assistant's context — badge on the nav item, banner in the view.
  const renderCapacity = (cap) => {
    if (!cap || !cap.warn) {
      factsBadge.hidden = true;
      factsCapacity.hidden = true;
      return;
    }
    factsBadge.hidden = false;
    factsBadge.textContent = '!';
    factsBadge.title = 'Facts are close to the prompt-block limit';
    factsCapacity.hidden = false;
    factsCapacity.textContent = cap.full
      ? `Your facts use ${cap.used} of ${cap.max} characters of the block Fulloch keeps in context — the oldest facts are already falling outside what the assistant remembers. Review the list below and remove anything you no longer want it to carry.`
      : `Your facts use ${cap.used} of ${cap.max} characters of the block Fulloch keeps in context. New facts will push the oldest ones out of the assistant's context — review the list below and remove anything you no longer want it to carry.`;
  };

  const renderFacts = (facts, capacity) => {
    renderCapacity(capacity);
    factsList.innerHTML = '';
    if (!facts.length) {
      const empty = document.createElement('div');
      empty.className = 'facts-empty';
      empty.textContent = 'No facts saved yet. Add one above, or say "remember that …" to Fulloch.';
      factsList.appendChild(empty);
      return;
    }
    for (const f of facts) factsList.appendChild(renderFactRow(f));
  };

  const renderFactRow = (f) => {
    const row = document.createElement('div');
    row.className = 'fact-row';
    row.dataset.index = f.index;
    row.innerHTML = `
      <div class="fact-body">
        <div class="fact-date">${escapeHtml(f.date)}</div>
        <div class="fact-text"></div>
      </div>
      <div class="fact-actions">
        <button class="fact-btn edit" type="button" aria-label="Edit" title="Edit">
          <svg viewBox="0 0 24 24"><path d="M3 17.25V21h3.75l11.06-11.06-3.75-3.75L3 17.25zm17.71-10.04a1 1 0 0 0 0-1.41l-2.5-2.5a1 1 0 0 0-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z"/></svg>
        </button>
        <button class="fact-btn danger delete" type="button" aria-label="Delete" title="Delete">
          <svg viewBox="0 0 24 24"><path d="M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM19 4h-3.5l-1-1h-5l-1 1H5v2h14V4z"/></svg>
        </button>
      </div>`;
    row.querySelector('.fact-text').textContent = f.text;
    row.querySelector('.edit').addEventListener('click', () => startEdit(row, f));
    row.querySelector('.delete').addEventListener('click', () => deleteFact(f));
    return row;
  };

  const startEdit = (row, f) => {
    const body = row.querySelector('.fact-body');
    body.innerHTML = `
      <div class="fact-date">${escapeHtml(f.date)}</div>
      <textarea class="fact-edit"></textarea>`;
    const ta = body.querySelector('.fact-edit');
    ta.value = f.text;
    ta.focus();
    ta.setSelectionRange(ta.value.length, ta.value.length);

    const actions = row.querySelector('.fact-actions');
    actions.innerHTML = `
      <button class="fact-btn save" type="button" aria-label="Save" title="Save">
        <svg viewBox="0 0 24 24"><path d="M9 16.2 4.8 12l-1.4 1.4L9 19 21 7l-1.4-1.4z"/></svg>
      </button>
      <button class="fact-btn cancel" type="button" aria-label="Cancel" title="Cancel">
        <svg viewBox="0 0 24 24"><path d="M19 6.4 17.6 5 12 10.6 6.4 5 5 6.4 10.6 12 5 17.6 6.4 19 12 13.4 17.6 19 19 17.6 13.4 12z"/></svg>
      </button>`;
    actions.querySelector('.save').addEventListener('click', () => saveEdit(f.index, ta.value));
    actions.querySelector('.cancel').addEventListener('click', loadFacts);
    ta.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) saveEdit(f.index, ta.value);
      else if (e.key === 'Escape') loadFacts();
    });
  };

  const loadFacts = async () => {
    try {
      const r = await fetch('/facts');
      const data = await r.json();
      renderFacts(data.facts || [], data.capacity);
    } catch (e) {
      console.warn('facts load failed', e);
      factsList.innerHTML = '<div class="facts-empty">Couldn\'t load facts.</div>';
    }
  };

  // Nav badge only: refresh on startup so the warning is visible without
  // opening the view. Mutations and view opens keep it current themselves.
  const loadFactsBadge = async () => {
    try {
      const r = await fetch('/facts');
      if (!r.ok) return;
      renderCapacity((await r.json()).capacity);
    } catch (e) { /* cosmetic; a later refresh retries */ }
  };

  const saveEdit = async (idx, text) => {
    text = text.trim();
    if (!text) return;
    try {
      const r = await fetch(`/facts/${idx}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      if (!r.ok) throw new Error(`status ${r.status}`);
      const data = await r.json();
      renderFacts(data.facts || [], data.capacity);
    } catch (e) {
      console.error('save failed', e);
      loadFacts();
    }
  };

  const deleteFact = async (f) => {
    if (!confirm(`Forget this fact?\n\n${f.text}`)) return;
    try {
      const r = await fetch(`/facts/${f.index}`, { method: 'DELETE' });
      if (!r.ok) throw new Error(`status ${r.status}`);
      const data = await r.json();
      renderFacts(data.facts || [], data.capacity);
    } catch (e) {
      console.error('delete failed', e);
      loadFacts();
    }
  };

  factsForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const text = factInput.value.trim();
    if (!text) return;
    addFactBtn.disabled = true;
    try {
      const r = await fetch('/facts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      if (!r.ok) throw new Error(`status ${r.status}`);
      const data = await r.json();
      factInput.value = '';
      renderFacts(data.facts || [], data.capacity);
    } catch (e) {
      console.error('add failed', e);
    } finally {
      addFactBtn.disabled = false;
      factInput.focus();
    }
  });

  // ---- Fact import: one-time Markdown copy with preview ----
  const factsImportDialog = document.getElementById('facts-import');
  const factsImportText = document.getElementById('facts-import-text');
  const factsImportPreviewBtn = document.getElementById('facts-import-preview');
  const factsImportResult = document.getElementById('facts-import-result');
  const factsImportSummary = document.getElementById('facts-import-summary');
  const factsImportList = document.getElementById('facts-import-list');
  const factsImportInvalid = document.getElementById('facts-import-invalid');
  const factsImportConfirm = document.getElementById('facts-import-confirm');
  const factsImportMessage = document.getElementById('facts-import-message');
  let factsImportMarkdown = '';

  // Mirrors server-side duplicate normalization (case + whitespace).
  const factKey = (t) => (t || '').toLowerCase().replace(/\s+/g, ' ').trim();

  document.getElementById('facts-import-open').addEventListener('click', () => {
    factsImportText.value = '';
    factsImportResult.hidden = true;
    factsImportConfirm.disabled = true;
    factsImportMessage.textContent = '';
    factsImportDialog.showModal();
    factsImportText.focus();
  });
  for (const id of ['facts-import-cancel', 'facts-import-cancel2']) {
    document.getElementById(id).addEventListener('click', () => factsImportDialog.close());
  }

  const renderImportPreview = () => {
    const facts = importPreview.facts || [];
    const dupeKeys = new Set((importPreview.duplicates || []).map((d) => factKey(d.text)));
    factsImportList.innerHTML = '';
    for (let i = 0; i < facts.length; i++) {
      const f = facts[i];
      const dupe = dupeKeys.has(factKey(f.text));
      const row = document.createElement('label');
      row.className = dupe ? 'facts-import-row dupe' : 'facts-import-row';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = !dupe; // Duplicates are skipped by default (server skips too).
      cb.dataset.index = i;
      cb.addEventListener('change', () => {
        factsImportConfirm.disabled = ![...factsImportList.querySelectorAll('input:checked')].length;
      });
      const date = document.createElement('span');
      date.className = 'facts-import-date';
      date.textContent = f.date;
      const text = document.createElement('span');
      text.textContent = f.text;
      row.append(cb, date, text);
      if (dupe) {
        const badge = document.createElement('em');
        badge.textContent = 'already saved';
        row.appendChild(badge);
      }
      factsImportList.appendChild(row);
    }
    const invalid = importPreview.invalid || [];
    factsImportInvalid.hidden = invalid.length === 0;
    factsImportInvalid.textContent = invalid.length
      ? `Skipped ${invalid.length} line${invalid.length === 1 ? '' : 's'} that are not "- [date] fact" items.`
      : '';
    factsImportSummary.textContent =
      `${facts.length} fact${facts.length === 1 ? '' : 's'} parsed, ` +
      `${(importPreview.duplicates || []).length} already saved` +
      (importPreview.truncated ? ' (input truncated)' : '') + '.';
    factsImportResult.hidden = false;
    factsImportConfirm.disabled = true; // Operator selects explicitly.
  };

  factsImportPreviewBtn.addEventListener('click', async () => {
    factsImportMarkdown = factsImportText.value;
    if (!factsImportMarkdown.trim()) {
      factsImportMessage.textContent = 'Paste some facts first.';
      return;
    }
    factsImportPreviewBtn.disabled = true;
    factsImportMessage.textContent = '';
    try {
      const r = await fetch('/facts/import/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ markdown: factsImportMarkdown }),
      });
      if (!r.ok) {
        const data = await r.json().catch(() => ({}));
        throw new Error(typeof data.detail === 'string' ? data.detail : `Preview failed (${r.status})`);
      }
      importPreview = await r.json();
      renderImportPreview();
    } catch (e) {
      factsImportMessage.textContent = e.message || 'Preview failed';
    } finally {
      factsImportPreviewBtn.disabled = false;
    }
  });

  factsImportConfirm.addEventListener('click', async () => {
    const confirmed = [...factsImportList.querySelectorAll('input:checked')]
      .map((cb) => Number(cb.dataset.index));
    if (!confirmed.length) return;
    factsImportConfirm.disabled = true;
    try {
      const r = await fetch('/facts/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ markdown: factsImportMarkdown, confirmed }),
      });
      if (!r.ok) {
        const data = await r.json().catch(() => ({}));
        throw new Error(typeof data.detail === 'string' ? data.detail : `Import failed (${r.status})`);
      }
      const data = await r.json();
      renderFacts(data.facts || [], data.capacity);
      factsImportDialog.close();
    } catch (e) {
      factsImportMessage.textContent = e.message || 'Import failed';
      factsImportConfirm.disabled = false;
    }
  });

  // ---- Entities viewer ----
  const entitiesList = document.getElementById('entities-list');
  const entitiesHint = document.getElementById('entities-hint');
  const entitySearch = document.getElementById('entity-search');
  const entitiesAllControls = document.getElementById('entities-all-controls');
  const entitiesAllowAll = document.getElementById('entities-allow-all');
  const entitiesBlockAll = document.getElementById('entities-block-all');
  const entitiesError = document.getElementById('entities-error');
  const entitiesRefresh = document.getElementById('entities-refresh');
  let allEntities = [];
  let entitiesBusy = false;
  let entitiesRequestVersion = 0;
  const expandedEntityDomains = new Set();

  const renderEntities = () => {
    const q = entitySearch.value.trim().toLowerCase();
    const items = q
      ? allEntities.filter((e) =>
          e.name.toLowerCase().includes(q) ||
          e.entity_id.toLowerCase().includes(q))
      : allEntities;
    entitiesList.innerHTML = '';
    entitiesAllControls.hidden = !allEntities.length;
    entitiesAllowAll.disabled = entitiesBusy || !allEntities.some((e) => e.denied);
    entitiesBlockAll.disabled = entitiesBusy || !allEntities.some((e) => !e.denied);
    if (!items.length) {
      const empty = document.createElement('div');
      empty.className = 'entities-empty';
      empty.textContent = allEntities.length
        ? 'No entities match your search.'
        : 'No Home Assistant entities found.';
      entitiesList.appendChild(empty);
      return;
    }
    const groups = new Map();
    for (const e of items) {
      if (!groups.has(e.domain)) groups.set(e.domain, []);
      groups.get(e.domain).push(e);
    }
    for (const [domain, visibleEntities] of groups) {
      const domainEntities = allEntities.filter((e) => e.domain === domain);
      const group = document.createElement('details');
      group.className = 'entity-group';
      group.open = expandedEntityDomains.has(domain);
      const head = document.createElement('summary');
      head.className = 'entity-domain-head';
      head.textContent = `${domain} (${visibleEntities.length}${visibleEntities.length !== domainEntities.length ? ` of ${domainEntities.length}` : ''})`;
      head.addEventListener('click', () => {
        if (group.open) expandedEntityDomains.delete(domain);
        else expandedEntityDomains.add(domain);
      });
      const controls = document.createElement('div');
      controls.className = 'entity-bulk-controls';
      const scope = document.createElement('span');
      scope.textContent = `All ${domain} entities`;
      controls.appendChild(scope);
      for (const [text, denied] of [['Allow all', false], ['Block all', true]]) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = text;
        button.setAttribute('aria-label', `${text} ${domain} entities`);
        button.disabled = entitiesBusy || !domainEntities.some((e) => e.denied !== denied);
        button.addEventListener('click', () => setEntitiesDenied(domainEntities, denied));
        controls.appendChild(button);
      }
      const rows = document.createElement('div');
      rows.className = 'entity-group-rows';
      for (const e of visibleEntities) rows.appendChild(renderEntityRow(e));
      group.append(head, controls, rows);
      entitiesList.appendChild(group);
    }
  };

  const renderEntityRow = (e) => {
    const row = document.createElement('div');
    row.className = 'entity-row' + (e.denied ? ' denied' : '');
    const body = document.createElement('div');
    body.className = 'entity-body';
    const name = document.createElement('div');
    name.className = 'entity-name';
    name.textContent = e.name;
    const id = document.createElement('div');
    id.className = 'entity-id';
    id.textContent = e.entity_id;
    body.append(name, id);

    const label = document.createElement('label');
    label.className = 'switch';
    label.title = 'Voice control';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = !e.denied;  // checked = allowed for voice
    input.disabled = entitiesBusy;
    input.setAttribute('aria-label', `Allow voice control of ${e.name}`);
    const slider = document.createElement('span');
    slider.className = 'slider';
    label.append(input, slider);
    input.addEventListener('change', () => setEntitiesDenied([e], !input.checked, true));

    row.append(body, label);
    return row;
  };

  const setEntitiesDenied = async (entities, denied, single = false) => {
    if (entitiesBusy || !entities.length) return;
    entitiesBusy = true;
    entitiesRequestVersion++;
    entitiesError.hidden = true;
    renderEntities();
    try {
      const r = await fetch(single ? '/entities' : '/entities/bulk', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(single
          ? { entity_id: entities[0].entity_id, denied }
          : { entity_ids: entities.map((e) => e.entity_id), denied }),
      });
      if (!r.ok) throw new Error(`status ${r.status}`);
      const data = await r.json();
      allEntities = data.entities || [];
    } catch (err) {
      console.error('entity toggle failed', err);
      entitiesError.textContent = 'Could not update voice access. Please try again.';
      entitiesError.hidden = false;
    } finally {
      entitiesBusy = false;
      renderEntities();
    }
  };

  const loadEntities = async () => {
    if (entitiesBusy) return;
    const version = ++entitiesRequestVersion;
    try {
      const r = await fetch('/entities');
      if (!r.ok) throw new Error(`status ${r.status}`);
      const data = await r.json();
      if (version !== entitiesRequestVersion) return;
      if (!data.available) {
        allEntities = [];
        entitiesRefresh.hidden = true;
        entitiesAllControls.hidden = true;
        entitiesList.innerHTML =
          '<div class="entities-empty">Home Assistant isn\'t configured.</div>';
        entitiesHint.hidden = true;
        return;
      }
      entitiesRefresh.hidden = false;
      entitiesHint.hidden = false;
      allEntities = data.entities || [];
      renderEntities();
    } catch (e) {
      if (version !== entitiesRequestVersion) return;
      console.warn('entities load failed', e);
      allEntities = [];
      entitiesList.innerHTML =
        '<div class="entities-empty">Couldn\'t load entities.</div>';
      entitiesAllControls.hidden = true;
      entitiesHint.hidden = true;
    }
  };

  // The server refreshes HA in the background; update an open view as well.
  lifetime.setInterval(() => {
    if (!document.getElementById('entities').hidden) loadEntities();
  }, 30000);

  entitySearch.addEventListener('input', renderEntities);
  entitiesRefresh.addEventListener('click', async () => {
    if (entitiesBusy) return;
    entitiesBusy = true;
    entitiesRefresh.disabled = true;
    entitiesError.hidden = true;
    ++entitiesRequestVersion;
    renderEntities();
    try {
      const r = await fetch('/entities/refresh', { method: 'POST' });
      if (!r.ok) throw new Error(`status ${r.status}`);
      const data = await r.json();
      allEntities = data.entities || [];
    } catch (err) {
      console.error('entity refresh failed', err);
      entitiesError.textContent = 'Could not refresh from Home Assistant. Showing the previous list.';
      entitiesError.hidden = false;
    } finally {
      entitiesBusy = false;
      entitiesRefresh.disabled = false;
      renderEntities();
    }
  });
  entitiesAllowAll.addEventListener('click', () => setEntitiesDenied(allEntities, false));
  entitiesBlockAll.addEventListener('click', () => setEntitiesDenied(allEntities, true));

  // ---- Documents workspace + optional Obsidian integration ----
  const obsPill = document.getElementById('obs-pill');
  const obsStatusDetail = document.getElementById('obs-status-detail');
  const obsError = document.getElementById('obs-error');
  const obsProgress = document.getElementById('obs-progress');
  const obsProgressBar = document.getElementById('obs-progress-bar');
  const obsProgressText = document.getElementById('obs-progress-text');
  const obsActions = document.getElementById('obs-actions');
  const obsidianHint = document.getElementById('obsidian-hint');
  const obsEditAlert = document.getElementById('obs-edit-alert');
  const obsidianPluginInfo = document.getElementById('obsidian-plugin-info');
  const obsidianPluginInfoDismiss = document.getElementById('obsidian-plugin-info-dismiss');
  const obsPathWarning = document.getElementById('obs-path-warning');
  const documentsList = document.getElementById('documents-list');
  const documentsRefresh = document.getElementById('documents-refresh');
  const documentsSort = document.getElementById('documents-sort');
  const documentsSearchForm = document.getElementById('documents-search-form');
  const documentsSearch = document.getElementById('documents-search');
  const documentsSearchClear = document.getElementById('documents-search-clear');
  const documentsSearchStatus = document.getElementById('documents-search-status');
  const DOCUMENTS_PAGE_SIZE = 25;
  let loadedDocuments = [];
  let activeDocumentQuery = '';
  let documentsSearchVersion = 0;
  let documentsLoadVersion = 0;
  const OBSIDIAN_PLUGIN_INFO_DISMISS_KEY = 'fulloch.obsidian_plugin_info_dismissed_v1';
  let obsState = null;

  try {
    if (localStorage.getItem(OBSIDIAN_PLUGIN_INFO_DISMISS_KEY) === '1') obsidianPluginInfo.hidden = true;
  } catch { /* Storage blocked. */ }
  obsidianPluginInfoDismiss.addEventListener('click', () => {
    obsidianPluginInfo.hidden = true;
    try { localStorage.setItem(OBSIDIAN_PLUGIN_INFO_DISMISS_KEY, '1'); } catch (_) { /* private mode */ }
  });

  const escapeObs = (s) => escapeHtml(s || '');

  const documentUrl = (path) => '/documents/' + path.split('/').map(encodeURIComponent).join('/');

  const makeDocumentLink = (file) => {
    const link = document.createElement('a');
    link.className = 'document-file';
    link.href = documentUrl(file.path);
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = file.title || file.path.split('/').at(-1).replace(/\.md$/i, '');
    link.title = file.path;
    return link;
  };

  const renderDocuments = (documents) => {
    documentsList.innerHTML = '';
    if (!documents.length) {
      const empty = document.createElement('p');
      empty.className = 'documents-empty';
      empty.textContent = 'No Markdown documents are available in this folder yet.';
      documentsList.appendChild(empty);
      return;
    }
    const root = { folders: new Map(), files: [] };
    for (const file of documents) {
      if (!file || typeof file.path !== 'string' || !file.path.endsWith('.md')) continue;
      const parts = file.path.split('/');
      const filename = parts.pop();
      if (!filename || parts.some(part => !part || part === '.' || part === '..')) continue;
      let current = root;
      for (const folder of parts) {
        if (!current.folders.has(folder)) current.folders.set(folder, { folders: new Map(), files: [] });
        current = current.folders.get(folder);
      }
      current.files.push(file);
    }
    const prepareTree = (node) => {
      node.entries = [
        ...[...node.folders].map(([name, child]) => {
          prepareTree(child);
          return { name, child, modified: child.modified };
        }),
        ...node.files.map(file => ({ name: file.path.split('/').at(-1), file, modified: file.modified_at || 0 })),
      ];
      node.modified = node.entries.reduce((latest, entry) => Math.max(latest, entry.modified), 0);
      node.entries.sort((a, b) => {
        const byName = a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
        return documentsSort.value === 'recent' ? b.modified - a.modified || byName : byName;
      });
    };
    prepareTree(root);
    const appendTree = (container, node, page = 0) => {
      container.replaceChildren();
      const start = page * DOCUMENTS_PAGE_SIZE;
      for (const entry of node.entries.slice(start, start + DOCUMENTS_PAGE_SIZE)) {
        if (entry.file) {
          container.appendChild(makeDocumentLink(entry.file));
          continue;
        }
        const details = document.createElement('details');
        details.className = 'documents-folder';
        const summary = document.createElement('summary');
        summary.textContent = entry.name;
        const children = document.createElement('div');
        children.className = 'documents-folder-children';
        // Populate only when opened, keeping large collapsed trees lightweight.
        details.addEventListener('toggle', () => {
          if (details.open && !children.childElementCount) appendTree(children, entry.child);
        });
        details.append(summary, children);
        container.appendChild(details);
      }
      if (node.entries.length > DOCUMENTS_PAGE_SIZE) {
        const pager = document.createElement('nav');
        pager.className = 'documents-pagination';
        pager.setAttribute('aria-label', 'Document pages');
        const pages = Math.ceil(node.entries.length / DOCUMENTS_PAGE_SIZE);
        const previous = document.createElement('button');
        previous.type = 'button';
        previous.textContent = 'Previous';
        previous.disabled = page === 0;
        const next = document.createElement('button');
        next.type = 'button';
        next.textContent = 'Next';
        next.disabled = page + 1 === pages;
        const status = document.createElement('span');
        status.textContent = `Page ${page + 1} of ${pages} · ${node.entries.length} entries`;
        const changePage = (newPage, direction) => {
          appendTree(container, node, newPage);
          const buttons = container.lastElementChild.querySelectorAll('button');
          const preferred = buttons[direction];
          (preferred.disabled ? buttons[1 - direction] : preferred).focus();
        };
        previous.addEventListener('click', () => changePage(page - 1, 0));
        next.addEventListener('click', () => changePage(page + 1, 1));
        pager.append(previous, status, next);
        container.appendChild(pager);
      }
    };
    appendTree(documentsList, root);
  };

  const loadDocuments = async () => {
    const version = ++documentsLoadVersion;
    if (!activeDocumentQuery) documentsList.innerHTML = '<p class="documents-empty">Loading documents…</p>';
    try {
      const r = await fetch('/api/documents');
      if (!r.ok) throw new Error(`status ${r.status}`);
      const data = await r.json();
      if (version !== documentsLoadVersion) return;
      loadedDocuments = Array.isArray(data.documents) ? data.documents : [];
      if (activeDocumentQuery) searchDocuments(activeDocumentQuery);
      else renderDocuments(loadedDocuments);
    } catch (e) {
      if (version !== documentsLoadVersion) return;
      console.warn('documents load failed', e);
      if (!activeDocumentQuery) documentsList.innerHTML = '<p class="documents-empty">Couldn\'t load documents.</p>';
    }
  };
  const resetDocumentSearch = () => {
    documentsSearchVersion++;
    activeDocumentQuery = '';
    documentsSort.disabled = false;
    documentsSearchStatus.textContent = '';
    renderDocuments(loadedDocuments);
  };
  const searchDocuments = async (query) => {
    const version = ++documentsSearchVersion;
    activeDocumentQuery = query;
    documentsSort.disabled = true;
    documentsSearchStatus.textContent = 'Searching documents…';
    documentsList.replaceChildren();
    try {
      const r = await fetch('/api/documents/search', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      });
      if (!r.ok) throw new Error(`status ${r.status}`);
      const data = await r.json();
      if (version !== documentsSearchVersion) return;
      const results = Array.isArray(data.results) ? data.results : [];
      documentsSearchStatus.textContent = results.length
        ? `Top ${results.length} matching document${results.length === 1 ? '' : 's'}, ranked by relevance.`
        : 'No matching documents found.';
      for (const file of results) {
        if (!file || typeof file.path !== 'string' || !file.path.endsWith('.md') ||
            file.path.split('/').some(part => !part || part === '.' || part === '..')) continue;
        const item = document.createElement('div');
        item.className = 'document-search-result';
        const path = document.createElement('p');
        path.className = 'document-search-path';
        path.textContent = file.path;
        const excerpt = document.createElement('p');
        excerpt.className = 'document-search-excerpt';
        excerpt.textContent = typeof file.excerpt === 'string' ? file.excerpt : '';
        item.append(makeDocumentLink(file), path, excerpt);
        documentsList.appendChild(item);
      }
    } catch (e) {
      if (version !== documentsSearchVersion) return;
      console.warn('documents search failed', e);
      documentsSearchStatus.textContent = 'Could not search documents. Please try again.';
    }
  };
  documentsSearchForm.addEventListener('submit', (event) => {
    event.preventDefault();
    const query = documentsSearch.value.trim();
    if (query) searchDocuments(query);
    else resetDocumentSearch();
  });
  documentsSearch.addEventListener('input', () => {
    if (activeDocumentQuery) resetDocumentSearch();
  });
  documentsSearchClear.addEventListener('click', () => {
    documentsSearch.value = '';
    resetDocumentSearch();
    documentsSearch.focus();
  });
  documentsRefresh.addEventListener('click', loadDocuments);
  documentsSort.addEventListener('change', () => {
    if (!activeDocumentQuery) renderDocuments(loadedDocuments);
  });

  const obsJson = async (url, opts) => {
    const r = await fetch(url, opts);
    const t = await r.text();
    let body = null;
    try { body = t ? JSON.parse(t) : null; } catch (_) { body = t; }
    return { ok: r.ok, status: r.status, body };
  };

  const renderObsidian = (state) => {
    obsState = state || {};
    const err = state.last_error;
    const connected = !!state.connected;
    obsEditAlert.hidden = !(connected && obsState.allow_edit_delete);
    const pathNavigationMismatch = !!state.path_navigation_mismatch;
    obsPathWarning.hidden = !pathNavigationMismatch;
    if (pathNavigationMismatch) {
      obsPathWarning.textContent = 'Docker path translation detected: live context and editing work, but Fulloch cannot automatically open notes it writes in Obsidian because the host and container vault paths differ.';
    }
    const vaultPath = state.vault_path;
    if (factsPath) factsPath.textContent = `${state.notes_path || './data/notes'}/fulloch_facts.md`;
    const lastConn = state.last_connected_at;
    obsPill.className = 'obs-pill';
    obsError.hidden = true;
    obsProgress.hidden = true;

    if (err) {
      obsPill.textContent = 'Error';
      obsPill.classList.add('error');
      const msg = err === 'not_a_vault' ? "Fulloch says that path isn't a vault (no .obsidian/ folder)."
        : err === 'unreadable' ? "Fulloch can't read that path."
        : err === 'missing' ? 'Fulloch says the vault path is missing.'
        : 'Connection error: ' + escapeObs(err);
      obsError.textContent = msg;
      obsError.hidden = false;
      obsStatusDetail.innerHTML = `Document folder: <code>${escapeObs(state.notes_path || './data/notes')}</code>`;
      renderObsActions(connected);
    } else if (connected) {
      obsPill.textContent = 'Obsidian connected';
      obsPill.classList.add('connected');
      obsStatusDetail.innerHTML = `Document folder: <code>${escapeObs(state.notes_path || './data/notes')}</code>`;
      if (state.indexing_progress != null) {
        const pct = Math.max(0, Math.min(1, state.indexing_progress));
        obsProgress.hidden = false;
        obsProgressBar.style.width = (pct * 100).toFixed(0) + '%';
        obsProgressText.textContent = `Indexing ${(pct * 100).toFixed(0)}%`;
      }
      renderObsActions(connected);
    } else if (vaultPath) {
      obsPill.textContent = 'Obsidian disconnected';
      obsPill.classList.add('disconnected');
      const last = lastConn ? new Date(lastConn * 1000).toLocaleString() : '';
      obsStatusDetail.innerHTML = `Document folder: <code>${escapeObs(state.notes_path || vaultPath)}</code>` +
        (last ? ` <span class="obs-help">— last seen ${escapeObs(last)}</span>` : '');
      renderObsActions(connected);
    } else {
      obsPill.textContent = 'Folder ready';
      obsPill.classList.add('idle');
      obsStatusDetail.innerHTML = `Document folder: <code>${escapeObs(state.notes_path || './data/notes')}</code>`;
      renderObsActions(connected);
    }
  };

  const renderObsActions = (connected) => {
    obsActions.innerHTML = '';
    const settingsBtn = document.createElement('button');
    settingsBtn.className = 'obs-btn';
    settingsBtn.type = 'button';
    settingsBtn.textContent = 'Configure document folder';
    settingsBtn.addEventListener('click', () => { location.href = '/setup?section=notes'; });
    obsActions.appendChild(settingsBtn);
    if (connected && obsState.allow_edit_delete) {
      const indicator = document.createElement('span');
      indicator.className = 'obs-edit-mode';
      indicator.innerHTML = '<i></i>Edit/delete mode active';
      obsActions.appendChild(indicator);
    }
    obsidianHint.innerHTML = connected
      ? 'Obsidian is connected. Its plugin supplies the active note and selected text; with edit/delete enabled in Settings, Fulloch can edit the active note.'
      : 'Fulloch creates, appends, reads, and searches Markdown documents directly in the folder above. Connect Obsidian in Settings only if you want active-note and selected-text context.';
  };

  const loadObsidian = async () => {
    try {
      const status = await obsJson('/api/obsidian/status');
      if (status.ok) renderObsidian(status.body);
    } catch (e) {
      console.warn('obsidian status load failed', e);
    }
  };

  // ---- Satellites workspace ----
  const satellitesStage = document.getElementById('satellites-stage');
  const satelliteSetup = createSatelliteSetup({ onSuccess: () => loadSatellites() });

  const satelliteDevice = ({ transport, device_info: info = {} }) => {
    if (transport === 'browser') return { icon: 'browser', label: 'Browser', model: 'Dashboard browser' };
    if (info.platform === 'android') return { icon: 'android', label: 'Android', model: 'Fulloch for Android' };
    if (info.platform === 'ios') return { icon: 'iphone', label: 'iPhone', model: 'Fulloch for iPhone (iOS)' };
    if (info.platform === 'ipad') return { icon: 'phone', label: 'iPad', model: 'Fulloch for iPad' };
    if (info.platform === 'mobile') return { icon: 'phone', label: 'Mobile app', model: 'Paired mobile app' };
    switch (info.board) {
      case 'waveshare_touch_lcd_185c_box_rev2':
        return { icon: 'waveshare', label: 'Waveshare', model: 'Waveshare ESP32-S3 Touch LCD 1.85C Box Rev 2' };
      case 'respeaker_lite':
        return { icon: 'respeaker', label: 'ReSpeaker Lite', model: 'ReSpeaker Lite with XIAO ESP32-S3' };
      case 'headless':
        return { icon: 'headless', label: 'Headless', model: 'Headless satellite client' };
      default:
        return { icon: 'sat', label: 'Native satellite', model: info.board || 'Not reported' };
    }
  };

  const satelliteIcon = (satellite) => {
    const name = `${satellite.label || ''} ${satellite.area || ''}`.toLowerCase();
    const rooms = [
      [/bed(room)?|nursery|guest/, '🛏️'],
      [/living|lounge|family|media|theat(er|re)/, '🛋️'],
      [/kitchen|pantry|scullery/, '🍳'],
      [/dining|breakfast/, '🍽️'],
      [/office|study|desk|workshop/, '💻'],
      [/bath(room)?|ensuite|toilet|powder/, '🛁'],
      [/garage|carport/, '🚗'],
      [/garden|yard|patio|deck|outdoor|porch|veranda/, '🌿'],
      [/laundry|utility/, '🧺'],
      [/hall|entry|foyer|corridor/, '🚪'],
      [/gym|fitness/, '🏋️'],
    ];
    const match = rooms.find(([pattern]) => pattern.test(name));
    return match ? match[1] : satellite.transport === 'native' ? '📡' : '🎙️';
  };

  const satelliteButton = (label, className, action) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = className;
    button.textContent = label;
    button.addEventListener('click', action);
    return button;
  };

  const setSatelliteSetting = async (satellite, setting, enabled) => {
    const route = setting === 'conversation'
      ? `/satellites/${encodeURIComponent(satellite.id)}/conversation-mode`
      : setting === 'recognise'
        ? `/satellites/${encodeURIComponent(satellite.id)}/recognise-speakers`
        : `/satellites/${encodeURIComponent(satellite.id)}/mute`;
    if (setting === 'conversation' && enabled && !confirm(
      'Start conversation mode here?\n\nOther connected voice satellites will be disconnected.'
    )) return;
    try {
      const r = await fetch(route, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled }),
      });
      const body = await r.json();
      if (!r.ok || !body.ok) throw new Error(body.message || 'Satellite unavailable');
      loadSatellites();
    } catch (error) {
      console.warn('satellite setting failed', error);
      loadSatellites('Could not update that satellite.');
    }
  };

  const stopSatellite = async (satellite) => {
    try {
      await fetch('/stop', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ satellite_id: satellite.id }),
      });
    } finally {
      loadSatellites();
    }
  };

  const renderSatellite = (satellite, index, expanded) => {
    const device = satelliteDevice(satellite);
    const info = satellite.device_info || {};
    const card = document.createElement('article');
    card.className = `satellite-card ${satellite.transport} ${satellite.conversation_owner ? 'conversation-owner' : ''}`;
    card.style.setProperty('--sat-delay', `${index * 55}ms`);
    const beacon = document.createElement('div');
    beacon.className = 'satellite-beacon';
    beacon.textContent = satelliteIcon(satellite);
    const head = document.createElement('div');
    head.className = 'satellite-card-head';
    const title = document.createElement('div');
    title.className = 'satellite-title';
    const name = document.createElement('h2');
    name.textContent = satellite.label;
    const meta = document.createElement('p');
    const source = satellite.transport === 'native' ? 'Native room satellite' : 'Dashboard voice satellite';
    meta.textContent = satellite.area && satellite.area !== satellite.label
      ? satellite.area : info.platform ? 'Paired app' : source;
    title.append(name, meta);
    const state = document.createElement('span');
    state.className = `satellite-state ${satellite.state}`;
    state.textContent = satellite.muted ? 'Listening paused' : satellite.conversation_owner ? 'In conversation' : satellite.state;
    head.append(beacon, title, state);

    const orbit = document.createElement('div');
    orbit.className = 'satellite-orbit';
    const mode = document.createElement('span');
    mode.textContent = satellite.conversation_owner ? 'Wakeword-free room' : 'Wakeword gated';
    const type = document.createElement('span');
    type.className = 'satellite-device';
    type.innerHTML = `<svg aria-hidden="true"><use href="#i-${device.icon}"/></svg>`;
    type.append(device.label);
    orbit.append(mode, type);

   const controls = document.createElement('div');
   controls.className = 'satellite-controls';
   controls.inert = Boolean(exclusiveStatus && !exclusiveStatus.own);
    controls.append(
      satelliteButton(
        satellite.conversation_mode ? 'End conversation' : 'Start conversation',
        `satellite-action ${satellite.conversation_mode ? 'active' : ''}`,
        () => setSatelliteSetting(satellite, 'conversation', !satellite.conversation_mode),
      ),
      satelliteButton(
        satellite.muted ? 'Resume listening' : 'Pause listening',
        'satellite-action quiet',
        () => setSatelliteSetting(satellite, 'mute', !satellite.muted),
      ),
      // Household voice ID (Phase 5): opt a shared microphone in to speaker
      // recognition. Only profiles that explicitly allowed shared-mic use are
      // ever matched; a connection with an unlocked profile session never
      // needs matching and ignores this switch.
      ...(householdMode ? [satelliteButton(
        satellite.recognise_speakers ? 'Stop recognising speakers' : 'Recognise speakers',
        `satellite-action ${satellite.recognise_speakers ? 'active' : 'quiet'}`,
        () => setSatelliteSetting(satellite, 'recognise', !satellite.recognise_speakers),
      )] : []),
    );
    if (satellite.state !== 'idle') {
      controls.append(satelliteButton('Stop', 'satellite-action stop', () => stopSatellite(satellite)));
    }

    const details = document.createElement('details');
    details.className = 'satellite-details';
    details.dataset.session = satellite.id;
    details.open = expanded;
    const summary = document.createElement('summary');
    summary.textContent = 'Satellite details';
    const detailGrid = document.createElement('div');
    detailGrid.className = 'satellite-detail-grid';
    const detail = (label, value, wide = false) => {
      const cell = document.createElement('div');
      if (wide) cell.className = 'wide';
      const key = document.createElement('span');
      key.textContent = label;
      const val = document.createElement('code');
      val.textContent = value;
      cell.append(key, val);
      return cell;
    };
    detailGrid.append(detail('Device type', device.model, true));
    const paired = info.platform && mobileState?.devices.find(app => app.id === satellite.device_id);
    if (paired) detailGrid.append(detail('Paired as', paired.label));
    if (info.firmware) detailGrid.append(detail('Firmware', info.firmware));
    if (info.build) detailGrid.append(detail('Build', info.build));
    if (satellite.connected_at) {
      const connected = new Date(satellite.connected_at * 1000);
      detailGrid.append(detail('Connected since', connected.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })));
    }
    const transport = satellite.transport === 'native' ? 'Native' : 'Browser';
    const socket = info.secure == null ? '' : info.secure ? ' · WSS (TLS)' : ' · WS';
    detailGrid.append(detail('Transport', transport + socket));
    if (info.protocol) detailGrid.append(detail('Protocol', `Satellite v${info.protocol}`));
    if (info.uplink_channels) {
      const channels = info.uplink_channels === 2 ? '2 channels' : 'mono';
      detailGrid.append(detail('Mic audio', `16 kHz · ${channels}`));
    }
    if (satellite.half_duplex != null) {
      detailGrid.append(detail('Audio mode', satellite.half_duplex ? 'Half duplex' : 'Full duplex'));
    }
    detailGrid.append(detail('Endpointing', satellite.server_vad ? 'Server VAD' : 'Device VAD'));
    if (householdMode) {
      detailGrid.append(detail('Speaker recognition', satellite.profile_session
        ? 'Signed in (PIN session)'
        : satellite.recognise_speakers ? 'Matching consented voices' : 'Off'));
    }
    if (info.platform) detailGrid.append(detail('Tap to listen', info.manual_control ? 'Supported' : 'Unavailable'));
    if (satellite.device_id) detailGrid.append(detail('Device ID', satellite.device_id, true));
    detailGrid.append(detail('Session ID', satellite.id, true));
    details.append(summary, detailGrid);
    card.append(head, orbit, controls, details);
    return card;
  };

  const mobileHeaders = { 'X-Fulloch-Provisioning': '1' };
  let mobileState = null;
  const shownPairingRequests = new Set();
  const loadMobileApps = async () => {
    if (location.protocol !== 'https:') return;
    try {
      const response = await fetch('/mobile/manage', { headers: mobileHeaders, cache: 'no-store' });
      if (!response.ok) return;
      mobileState = await response.json();
      for (const request of mobileState.pending) {
        if (!shownPairingRequests.has(request.id)) {
          shownPairingRequests.add(request.id);
          window.alert(`Phone pairing request: ${request.label}\n\nCode: ${request.code}\n\nOnly enter this code on a phone you are pairing now.`);
        }
      }
    } catch (_) { /* Dashboard may be reconnecting. */ }
  };
  loadMobileApps();
  lifetime.setInterval(() => {
    if (document.getElementById('satellites').hidden) loadMobileApps();
    else loadSatellites();
  }, 3000);

  let satelliteSnapshot = null;
  const renderSatellites = (state, error = '') => {
    const snapshot = JSON.stringify([state, mobileState, exclusiveStatus, error]);
    if (snapshot === satelliteSnapshot) return;
    satelliteSnapshot = snapshot;
    const expanded = new Set(Array.from(
      satellitesStage.querySelectorAll('.satellite-details[open]'), details => details.dataset.session,
    ));
    satellitesStage.innerHTML = '';
    const satellites = state.satellites || [];
    const masthead = document.createElement('section');
    masthead.className = 'satellite-masthead';
    const eyebrow = document.createElement('p');
    eyebrow.textContent = satellites.length ? `${satellites.length} room${satellites.length === 1 ? '' : 's'} online` : 'No rooms online';
    const heading = document.createElement('h1');
    heading.textContent = satellites.length ? 'Your home, in listening range.' : 'The house is quiet.';
    const copy = document.createElement('p');
    copy.className = 'satellite-masthead-copy';
    copy.textContent = satellites.length
      ? 'Conversation mode belongs to one room at a time. Pause listening without disconnecting a room.'
      : 'Start a voice conversation in Chat or connect a satellite to bring a room online.';
    const refresh = satelliteButton('Refresh rooms', 'satellite-refresh', () => loadSatellites());
    const setup = satelliteButton('Set up satellite via USB', 'satellite-refresh', () => satelliteSetup.open());
    masthead.append(eyebrow, heading, copy, refresh, setup);
    satellitesStage.append(masthead);
    if (exclusiveStatus) {
      const exclusive = exclusiveStatus;
      const card = document.createElement('section');
      card.className = 'satellite-card conversation-owner';
      const mode = exclusive.mode === 'learn' ? 'Learn mode' : 'Conversation mode';
      const title = document.createElement('h2');
      title.textContent = `${exclusive.label} · ${mode}`;
      card.append(title);
      if (exclusive.can_end && !exclusive.own) {
        card.append(satelliteButton('End exclusive session', 'satellite-action', async () => {
          if (!window.confirm(`End ${mode} on ${exclusive.label}?`)) return;
          const response = await fetch('/exclusive/end', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session: exclusive.session }),
          }).catch(() => null);
          await pollStatus();
          if (!response?.ok) loadSatellites('Could not end that session; it may have already changed.');
        }));
      }
      satellitesStage.append(card);
    }
    if (error) {
      const message = document.createElement('p');
      message.className = 'satellite-error';
      message.textContent = error;
      satellitesStage.append(message);
    }
    const map = document.createElement('div');
    map.className = 'satellite-map';
    if (satellites.length) {
      satellites.forEach((satellite, index) => map.append(renderSatellite(satellite, index, expanded.has(satellite.id))));
    } else {
      const empty = document.createElement('div');
      empty.className = 'satellite-empty';
      empty.textContent = 'No connected satellites yet.';
      map.append(empty);
    }
    satellitesStage.append(map);
    const apps = document.createElement('section');
    const title = document.createElement('h2');
    title.textContent = 'Paired apps';
    apps.append(title);
    if (!mobileState) {
      const message = document.createElement('p');
      message.textContent = 'Paired apps are available from a password-authenticated HTTPS dashboard.';
      apps.append(message);
    } else if (!mobileState.devices.length) {
      const message = document.createElement('p');
      message.textContent = 'No paired apps.';
      apps.append(message);
    } else {
      const appMap = document.createElement('div');
      appMap.className = 'satellite-map';
      mobileState.devices.forEach((device) => {
        const card = document.createElement('div');
        card.className = 'satellite-card';
        card.style.setProperty('--sat-delay', '0ms');
        const name = document.createElement('h3');
        name.textContent = device.label;
        const id = document.createElement('p');
        id.textContent = `Paired app · ${device.id}`;
        const unpair = satelliteButton('Unpair', 'satellite-refresh', async () => {
          if (!window.confirm(`Unpair ${device.label}? This phone will need to pair again.`)) return;
          try {
            const response = await fetch(`/mobile/manage/${encodeURIComponent(device.id)}`, {
              method: 'DELETE', headers: mobileHeaders,
            });
            if (!response.ok) throw new Error('Unpair failed');
            await loadMobileApps();
            await loadSatellites();
          } catch (_) { window.alert('Could not unpair this app.'); }
        });
        card.append(name, id);
        if (device.satellite_authorized) {
          const authorization = document.createElement('p');
          authorization.textContent = 'Satellite mode authorized';
          const revoke = satelliteButton('Revoke satellite access', 'satellite-refresh', async () => {
            if (!window.confirm(`Revoke satellite access for ${device.label}? The app will stay paired.`)) return;
            try {
              const response = await fetch(`/mobile/manage/${encodeURIComponent(device.id)}/satellite`, {
                method: 'DELETE', headers: mobileHeaders,
              });
              if (!response.ok) throw new Error('Revocation failed');
              await loadMobileApps();
              await loadSatellites();
            } catch (_) { window.alert('Could not revoke satellite access.'); }
          });
          card.append(authorization, revoke);
        }
        card.append(unpair);
        appMap.append(card);
      });
      apps.append(appMap);
    }
    satellitesStage.append(apps);
  };

  // Household mode gates the per-satellite "Recognise speakers" switch;
  // /me reports it once per page load (alongside the first /satellites fetch,
  // in parallel) so single-user installs never see the control.
  let householdMode = false;
  let householdChecked = false;

  const loadSatellites = async (error = '') => {
    try {
      await loadMobileApps();
      const [satR, meR] = await Promise.all([
        fetch('/satellites'),
        householdChecked ? Promise.resolve(null) : fetch('/me').catch(() => null),
      ]);
      if (!householdChecked) {
        householdChecked = true;
        if (meR && meR.ok) householdMode = !!(await meR.json()).household;
      }
      if (!satR.ok) throw new Error(`status ${satR.status}`);
      renderSatellites(await satR.json(), error);
    } catch (e) {
      console.warn('satellites load failed', e);
      renderSatellites({ satellites: [] }, error || 'Could not reach the satellite service.');
    }
  };

  const setView = (name) => {
    viewButtons.forEach(button => {
      const on = button.dataset.view === name;
      button.classList.toggle('active', on);
      if (on) button.setAttribute('aria-current', 'page');
      else button.removeAttribute('aria-current');
    });
    for (const [k, el] of Object.entries(views)) el.hidden = k !== name;
    chatFooter.hidden = name !== 'chat';
    document.getElementById('thinking-job-surface').hidden = name !== 'chat';
    if (name === 'facts') loadFacts();
    if (name === 'entities') loadEntities();
    if (name === 'obsidian') { loadObsidian(); loadDocuments(); }
    if (name === 'satellites') loadSatellites();
    if (name === 'notifications') notificationsView.load();
  };

  // Keep Auto in sync with the browser or OS while this dashboard is open.
  const themeMeta = document.querySelector('meta[name="theme-color"]');
  const darkMql = window.matchMedia('(prefers-color-scheme: dark)');
  const syncThemeMeta = () => {
    if (themeMeta) {
      themeMeta.setAttribute('content',
        getComputedStyle(document.documentElement).backgroundColor);
    }
  };
  syncThemeMeta();
  lifetime.listen(darkMql, 'change', (e) => {
    if (window.FULLOCH_DASHBOARD_PREFS.theme === 'auto') {
      document.documentElement.classList.toggle('dark', e.matches);
      syncThemeMeta();
    }
  });
  // Poll the agent's state so the stop button appears for voice turns (and any
  // work this page didn't start), and clears once playback finishes. Text turns
  // this page started are tracked locally via `waiting` for snappier feedback.
  let statusPollSequence = 0;
  let dashboardScope = '';
  const pollStatus = async () => {
    const sequence = ++statusPollSequence;
    try {
      const r = await fetch('/status');
      if (r.status === 401 && sequence === statusPollSequence && !lifetime.destroyed) {
        notificationsView.resetProfile(false);
        location.replace('/login');
        return;
      }
      if (!r.ok) return;
      const s = await r.json();
      if (sequence !== statusPollSequence || lifetime.destroyed) return;
      const scope = r.headers.get('X-Insights-Scope');
      if (scope && dashboardScope && scope !== dashboardScope) {
        // The cookie changed in another tab, or the PIN session expired.
        notificationsView.resetProfile(false);
        location.reload();
        return;
      }
      dashboardScope = scope;
      // The dashboard is only usable once the assistant is READY (models loaded
      // + greeting done). A restart can return it to setup mode while this page
      // remains open, so force a fresh document request for the wizard.
      if (s.phase === 'NEEDS_SETUP') { location.reload(); return; }
      if (s.phase && s.phase !== 'READY') { location.href = '/'; return; }
      nowPlaying.refresh();
      const previousExclusive = exclusiveStatus;
      exclusiveStatus = s.exclusive;
      const locked = Boolean(exclusiveStatus && !exclusiveStatus.own);
      const notice = document.getElementById('exclusive-chat-notice');
      notice.hidden = !locked;
      notice.textContent = locked ? `Chat is in use in another session: ${exclusiveStatus.label}. See Satellites for details.` : '';
      document.body.classList.toggle('chat-is-locked', locked);
      document.getElementById('messages').inert = locked;
      document.getElementById('chat-footer').inert = locked;
      sidebar.setLocked(locked);
      learning.apply(s.learning, s.exclusive, s.learn_enabled, s.learning_languages, s.learning_voice_languages);
      if (JSON.stringify(previousExclusive) !== JSON.stringify(exclusiveStatus)
          && !document.getElementById('satellites').hidden) loadSatellites();
      const busy = s.state !== 'idle';
      // Also clears a stuck Insights stop button if its read-aloud request
      // never produced audio (dead socket, vanished satellite).
      notificationsView.assistantState(s.state);
      chatUI.setVoiceBusy(busy);
      chatUI.setImageAttachments(!!s.image_attachments, !!(s.endpoint_configured ?? s.remote_llm));
      applyBranding(!!s.remote_llm, !!s.lan_llm);
      renderModelStatus(s.model_cascade || []);
      setSatelliteBusy(s.active_owner_id, s.active_owner_label);
      if (s.conversation_id && s.conversation_id !== activeChatId) return;
      if (s.thinking_job) renderThinkingJob(s.thinking_job);
      else if (thinkingJob?.id && (!terminalThinkingJob(thinkingJob)
        || (thinkingJob.status === 'READY' && !thinkingJob.partial_artifact_link))) {
        // Active jobs disappear from /status when they finish. Fetch the last
        // job directly so missed SSE events cannot leave a stale running card.
        const id = thinkingJob.id;
        const result = await fetch(`/thinking/${encodeURIComponent(id)}`);
        const job = result.ok ? await result.json() : null;
        if (sequence !== statusPollSequence || lifetime.destroyed || thinkingJob?.id !== id) return;
        if (job) renderThinkingJob(job);
        else if (result.status === 404) renderThinkingJob(null);
      }
    } catch (e) { /* transient; next tick retries */ }
  };

  let brandLocation = null;
  const applyBranding = (remote, lan) => {
    const location = remote ? 'external' : lan ? 'lan' : 'local';
    if (location === brandLocation) return;
    brandLocation = location;
    brandLogo.setRemote(remote);
    const name = remote ? 'Parloch' : 'Fulloch';
    document.getElementById('brand-name').textContent = name;
    const composer = document.getElementById('input');
    composer.placeholder = `Message ${name}…`;
    composer.setAttribute('aria-label', `Message ${name}`);
    const sub = document.getElementById('brand-sub');
    const logo = document.getElementById('brand-logo');
    if (remote) {
      sub.textContent = 'language model is off-device';
      if (logo) logo.title = "Fulloch's gone travelling — the language model is running on a remote server, so this isn't fully local.";
    } else {
      sub.textContent = lan ? 'language model on your network' : 'fully-local home assistant';
      if (logo) logo.title = '';
    }
  };
  // Model status surface: the active model's name sits beside the connection
  // dot; clicking the dot opens a small popover listing every configured model
  // in priority order with its cached health — green connected, red offline.
  // Health is probed server-side in the background, never during a request.
  const MODEL_STATE = {
    active: ['ok', ''], standby: ['ok', ''],
    checking: ['pending', 'checking'], loading: ['pending', 'loading'],
    offline: ['bad', 'offline'], disabled: ['off', 'disabled'],
  };
  let modelRows = [];
  const modelButton = document.getElementById('model-status');
  const modelPopover = document.getElementById('model-popover');
  const modelLabel = document.getElementById('model-label');
  const renderModelPopover = () => {
    const fragment = document.createDocumentFragment();
    for (const tier of modelRows) {
      const [tone, note] = MODEL_STATE[tier.state] || ['off', tier.state];
      const row = document.createElement('div');
      row.className = `mp-row mp-${tone}`;
      const dot = document.createElement('span');
      dot.className = `mp-dot mp-${tone}`;
      dot.setAttribute('aria-hidden', 'true');
      const name = document.createElement('span');
      name.className = 'mp-name';
      name.textContent = tier.model;
      row.append(dot, name);
      if (note) {
        const state = document.createElement('small');
        state.textContent = note;
        row.append(state);
      }
      fragment.append(row);
    }
    modelPopover.replaceChildren(fragment);
  };
  const setModelPopover = (open) => {
    modelPopover.hidden = !open;
    modelButton.setAttribute('aria-expanded', String(open));
    if (open) renderModelPopover();
  };
  const renderModelStatus = (tiers) => {
    modelRows = tiers;
    const name = tiers.find(t => t.state === 'active' && t.id)?.model || '';
    if (modelLabel.textContent !== name) modelLabel.textContent = name;
    modelLabel.hidden = !name;
    modelButton.title = name ? `${name} — click for model status` : 'Click for model status';
    modelButton.setAttribute('aria-label', name ? `Model status: ${name}` : 'Model status');
    if (!modelPopover.hidden) renderModelPopover();
  };
  modelButton.addEventListener('click', () => {
    if (modelRows.length) setModelPopover(modelPopover.hidden);
  });
  document.addEventListener('click', event => {
    if (!modelPopover.hidden && !event.target.closest('#status')) setModelPopover(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !modelPopover.hidden) { setModelPopover(false); modelButton.focus(); }
  });

  // 5s polling: the UI elements driven by /status (mic button state,
  // branding, busy indicator, model status) all change on the
  // order of seconds, not milliseconds. 1Hz was bloating the server log
  // and burning battery on mobile devices; 5s is the slowest rate that
  // still feels "live" to a human watching the dashboard. Polling also
  // pauses when the tab is hidden (see `pollStatus` below) so a backgrounded
  // dashboard doesn't keep firing requests.
  const STATUS_POLL_MS = 5000;
  let statusTimer = null;
  const startStatusPolling = () => {
    if (statusTimer !== null) return;
    pollStatus();
    statusTimer = lifetime.setInterval(pollStatus, STATUS_POLL_MS);
  };
  const stopStatusPolling = () => {
    if (statusTimer === null) return;
    lifetime.clearInterval(statusTimer);
    statusTimer = null;
  };
  lifetime.listen(document, "visibilitychange", () => {
    if (document.visibilityState === "visible") startStatusPolling();
    else stopStatusPolling();
  });
  if (document.visibilityState === "visible") startStatusPolling();
  loadFactsBadge();

  // Poll globally so the destructive-edit indicator stays accurate beside the
  // Obsidian tab even while the user is chatting.
  loadObsidian();
  lifetime.setInterval(loadObsidian, 5000);

const sidebar = createChatSidebar({
  openView: setView,
  navigate: async name => {
    if (learning.active) await learning.stop();
    setView(name);
  },
  loadTranscript: chatUI.loadHistory,
  focusComposer: chatUI.focusComposer,
  focusTranscript: chatUI.focusTranscript,
  syncExclusive: pollStatus,
});
const learning = createLanguageLearning({
  sync: pollStatus,
  openChat: async revision => {
    sidebar.closeMobile();
    setView('chat');
    await chatUI.loadHistory(revision);
    chatUI.focusTranscript();
  },
  setComposer: chatUI.setPractice,
  satellite,
});
chatUI.start();

// Household profiles: the button only appears when household mode is on
// (/me reports it); the panel hosts login, the profile menu and the Voice ID
// wizard. The wizard pauses satellite streaming while it records so clips
// never reach ASR, wakeword debugging, chat or TTS.
const voiceWizard = createVoiceWizard({
  onRecordingChange: (active) => satellite.setMicPaused(active),
});
const profiles = createProfiles({
  onProfileChange: () => {
    profileBtn.hidden = false;
    // A profile change (sign-in, lock, PIN change) must not leave the
    // previous person's state behind: end any running lesson (the server
    // releases the reservation on lock/switch too), disconnect the browser
    // satellite — it carries the old profile's session token and the open
    // microphone — drop unsent drafts, then reload the transcript, the
    // conversation list and the exclusive state for the new (or no)
    // identity.
    if (learning.active) learning.stop().catch(() => {});
    satellite.disconnect();
    dashboardScope = '';
    notificationsView.resetProfile();
    renderThinkingJob(null);
    for (const field of [thinkingJobTask, thinkingJobDiagnostics, thinkingJobOutcome]) {
      if (field) field.textContent = '';
    }
    thinkingJobReport?.removeAttribute('href');
    chatUI.clearDraft();
    chatUI.loadHistory().catch(() => {});
    sidebar.refresh();
    pollStatus();
  },
  voiceWizard,
});
const profileBtn = document.getElementById('profile-btn');
const profilePanel = document.getElementById('profile-panel');
profileBtn.addEventListener('click', () => {
  profilePanel.hidden = !profilePanel.hidden;
  if (!profilePanel.hidden) profiles.showProfileMenu(profilePanel);
});
document.addEventListener('click', event => {
  if (!profilePanel.hidden
      && !event.target.closest('#profile-panel')
      && !event.target.closest('#profile-btn')) {
    profilePanel.hidden = true;
  }
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !profilePanel.hidden) {
    profilePanel.hidden = true;
    profileBtn.focus();
  }
});
profiles.loadCurrentProfile().then(data => {
  if (data && data.household) profileBtn.hidden = false;
});

window.addEventListener('pagehide', () => {
  voiceWizard.close();
  learning.destroy();
  lifetime.destroy();
  brandLogo.destroy();
  chatUI.destroy();
  sidebar.destroy();
  satellite.destroy();
}, { once: true });
// A cached document has already disposed its audio and event streams.
window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
