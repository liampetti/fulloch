import { createLifetime } from './browser-lifetime.js';
import { createArtifactCards } from './artifact-cards.js';

const BREEZE_AUDIO_TAG_RE = /\((?:laughs|chuckles|giggles|crying|sobs|whimpers|groans|moans|sighs|gasps|inhales|exhales|breathing heavily|whispers|shouts|screams|singing|humming|stutters|pause|clears throat|coughs|sniffs|smacks lips|clicks tongue|yawns|sneezes|hiccups|burps|gulps|gags|grunts|scoffs|snorts)\)/gi;

const HTML_ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (c) => HTML_ESCAPES[c]);

// Minimal, safe Markdown for assistant bubbles. The whole text is escaped
// first, so raw HTML never reaches the DOM; only this small subset is
// converted: fenced code blocks, inline code, bold, italic, strikethrough,
// links, headings, bullet/numbered lists, pipe tables, horizontal rules and
// paragraphs.
export function renderRichText(text) {
  const blocks = [];
  let source = String(text ?? '').replace(/```[\w+-]*\n?([\s\S]*?)```/g, (_match, body) => {
    blocks.push(`<pre><code>${escapeHtml(body.replace(/\n$/, ''))}</code></pre>`);
    return `\u0000${blocks.length - 1}\u0000`;
  });
  source = escapeHtml(source);
  const inlines = [];
  source = source.replace(/`([^`\n]+)`/g, (_match, body) => {
    inlines.push(`<code>${body}</code>`);
    return `\u0000I${inlines.length - 1}\u0000`;
  });
  source = source
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g,
      (_match, label, href) => `<a href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`)
    // Vault documents and saved reports open in the standalone reader tab
    // too, never over the conversation. The anchored prefix rules out
    // scheme-relative or javascript: hrefs.
    .replace(/\[([^\]\n]+)\]\((\/(?:documents|reports)\/[^)\s]*)\)/g,
      (_match, label, href) => `<a href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`)
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s.,!?)]|$)/g, '$1<em>$2</em>')
    .replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
  const lines = source.split('\n');
  let html = '';
  let buffer = [];
  let list = null;
  const flushParagraph = () => {
    if (buffer.length) {
      html += `<p>${buffer.join('<br>')}</p>`;
      buffer = [];
    }
  };
  const closeList = () => {
    if (list) {
      html += `</${list}>`;
      list = null;
    }
  };
  const tableCells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((cell) => cell.trim());
  const isTableRow = (line) => {
    const trimmed = line.trim();
    return trimmed.length > 1 && trimmed.startsWith('|') && trimmed.endsWith('|');
  };
  const isTableSep = (line) => isTableRow(line) && tableCells(line).every((cell) => /^:?-+:?$/.test(cell));
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const heading = /^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/.exec(line);
    const rule = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/.test(line);
    const bullet = /^\s*[-*•]\s+(.*)$/.exec(line);
    const numbered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    if (heading) {
      flushParagraph();
      closeList();
      const level = heading[1].length;
      html += `<h${level}>${heading[2]}</h${level}>`;
    } else if (rule) {
      flushParagraph();
      closeList();
      html += '<hr>';
    } else if (isTableRow(line) && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      // A pipe table: header row, separator row, then body rows. Cell text
      // is already escaped; alignment syntax is ignored (left-aligned).
      flushParagraph();
      closeList();
      const head = tableCells(line);
      i += 1;  // consume the separator row
      let body = '';
      while (i + 1 < lines.length && isTableRow(lines[i + 1])) {
        i += 1;
        body += `<tr>${tableCells(lines[i]).map((cell) => `<td>${cell}</td>`).join('')}</tr>`;
      }
      html += `<table><thead><tr>${head.map((cell) => `<th>${cell}</th>`).join('')}</tr></thead><tbody>${body}</tbody></table>`;
    } else if (bullet || numbered) {
      flushParagraph();
      const want = bullet ? 'ul' : 'ol';
      if (list !== want) {
        closeList();
        html += `<${want}>`;
        list = want;
      }
      html += `<li>${bullet ? bullet[1] : numbered[1]}</li>`;
    } else if (!line.trim()) {
      flushParagraph();
      closeList();
    } else {
      closeList();
      buffer.push(line.trim());
    }
  }
  flushParagraph();
  closeList();
  return html
    .replace(/\u0000I(\d+)\u0000/g, (_match, i) => inlines[Number(i)])
    .replace(/\u0000(\d+)\u0000/g, (_match, i) => blocks[Number(i)]);
}

export function createChatUI({
  connectSpeaker, onThinking, onHistoryChange, onSelectionChange, getChatContext, onNotification,
  tab, onExclusiveChange, submitPractice, getLearningSession,
}) {
  const lifetime = createLifetime();
  let stream = null;
  let streamHasOpened = false;
  const cards = createArtifactCards({ submitCommand });
  const { renderArtifacts } = cards;
  const chat = document.getElementById('chat');
  const messages = document.getElementById('messages');
  const chatTitle = document.getElementById('chat-title');
  const form = document.getElementById('form');
  const input = document.getElementById('input');
  const sendBtn = document.getElementById('send');
  const attachmentAdd = document.getElementById('attachment-add');
  const attachmentFile = document.getElementById('attachment-file');
  const attachmentDraft = document.getElementById('attachment-draft');
  const attachmentPreview = document.getElementById('attachment-preview');
  const attachmentName = document.getElementById('attachment-name');
  const attachmentDestination = document.getElementById('attachment-destination');
  const attachmentRemove = document.getElementById('attachment-remove');
  const statusDot = document.getElementById('status-dot');
  const statusText = document.getElementById('status-text');
  const conversationStatus = document.getElementById('conversation-status');
  // When on, every turn's trace group + stats panel start expanded.
  let alwaysDetail = !!window.FULLOCH_DASHBOARD_PREFS.show_turn_details;

  let typingEl = null;
  let waiting = false;       // this page's text turn is in flight
  let voiceBusy = false;     // a voice/other turn is working, from /status
  let lastTs = 0;
  let startupMessage = null;
  let conversationId = null;
  let revision = null;
  let requiredRevision = 0;
  let historySync = null;
  let resyncAfterHistory = false;
  let pendingEvents = [];
  let practice = false;
  let learningReplay = [];
  let practiceAvailable = false;
  let locked = false;
  let canAttachImage = false;
  let externalImages = false;
  let attachment = null;
  let attachmentRevision = null;
  let imageRequest = null;
  let pendingComposerText = null; // undone message waiting to return to the composer

  const clearAttachment = () => {
    if (attachment) URL.revokeObjectURL(attachment.previewUrl);
    attachment = null;
    attachmentFile.value = '';
    attachmentPreview.removeAttribute('src');
    attachmentName.textContent = '';
    attachmentDraft.hidden = true;
  };

  // The send button doubles as a stop button while the agent is working.
  const SEND_SVG = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3.4 20.4 22 12 3.4 3.6 3 10l13 2-13 2z"/></svg>';
  const STOP_SVG = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="1.5"/></svg>';
  const UNDO_SVG = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12.5 8c-2.65 0-5.05 1-6.9 2.6L2 7v9h9l-3.62-3.62c1.39-1.16 3.16-1.88 5.12-1.88 3.54 0 6.55 2.31 7.6 5.5l2.37-.78C21.08 11.03 17.15 8 12.5 8z"/></svg>';
  const transcriptReady = () => streamHasOpened && revision !== null && !historySync;
  // Undo hands the reverted message back to the composer. The transcript
  // reload that follows the revision bump clears drafts, so the text waits
  // in pendingComposerText until that reload lands — or, if it already
  // landed, until now.
  const restoreComposer = () => {
    if (pendingComposerText === null) return;
    const restored = pendingComposerText;
    pendingComposerText = null;
    input.value = restored;
    autosize();
    if (!input.disabled) input.focus();
  };
  // Undo belongs to the newest sent message only, and only while nothing is
  // in flight — the server rejects rollbacks mid-turn anyway.
  const syncUndoTarget = () => {
    for (const btn of messages.querySelectorAll('.msg-undo')) btn.remove();
    if (!transcriptReady() || waiting || voiceBusy || locked || practice) return;
    const bubbles = messages.querySelectorAll('.msg.user');
    const meta = bubbles[bubbles.length - 1]?.querySelector('.meta');
    if (!meta) return;
    const undo = document.createElement('button');
    undo.className = 'msg-undo';
    undo.type = 'button';
    undo.setAttribute('aria-label', 'Undo this message and its reply');
    undo.title = 'Undo this message and its reply';
    undo.innerHTML = UNDO_SVG;
    undo.addEventListener('click', async () => {
      undo.disabled = true;
      try {
        const response = await fetch('/undo', { method: 'POST' });
        if (!response.ok) {
          const body = await response.json().catch(() => ({}));
          throw new Error(typeof body.detail === 'string' ? body.detail : 'Could not undo the last message.');
        }
        // The revision bump makes every open tab reload the trimmed
        // transcript; the reverted text goes to the composer for editing.
        // The reload applies it when it lands, or we apply it here if the
        // reload already completed.
        const body = await response.json().catch(() => ({}));
        pendingComposerText = typeof body.text === 'string' ? body.text : '';
        if (revision !== null && body.revision === revision) restoreComposer();
      } catch (err) {
        showConversationStatus(err.message);
      } finally {
        undo.disabled = false;
      }
    });
    meta.append(undo);
  };
  const syncButton = () => {
    const stop = !practice && (waiting || voiceBusy);
    sendBtn.classList.toggle('stop', stop);
    sendBtn.disabled = locked || (practice && !practiceAvailable) || (!stop && !transcriptReady());
    input.disabled = locked || (practice && !practiceAvailable);
    sendBtn.setAttribute('aria-label', stop ? 'Stop' : 'Send');
    sendBtn.title = stop ? 'Stop' : 'Send';
    sendBtn.innerHTML = stop ? STOP_SVG : SEND_SVG;
    attachmentAdd.hidden = !canAttachImage || practice;
    attachmentAdd.disabled = !canAttachImage || locked || practice || stop || !!imageRequest || !transcriptReady();
    attachmentAdd.title = externalImages ? 'Attach an image for the external AI endpoint' : 'Attach an image';
    attachmentRemove.disabled = !!imageRequest || locked;
    attachmentDestination.hidden = !externalImages;
    syncUndoTarget();
  };
  const doStop = async () => {
    imageRequest?.abort();
    try { await fetch('/stop', { method: 'POST' }); }
    catch (e) { console.warn('stop failed', e); }
    // Optimistic: snap any in-flight typewriter to full, drop the typing
    // indicator, and revert the button. The `stopped` SSE event and /status
    // poll confirm the wind-down.
    finishTyping();
    removeTyping();
    waiting = false;
    voiceBusy = false;
    syncButton();
    input.focus();
  };
  let typingTimer = null;   // live typewriter tick handle
  let finishActive = null;  // finalises the in-flight typewriter, if any
  const statsMsgs = new Map();  // assistant ts -> {stats, panel, btn}
  // Per-turn trace group. Reset on every user event so the next batch of
  // agent events (plan/step/observation) gets gathered under its own
  // collapsible <details> block placed right after the user bubble.
  let activeTraceGroup = null;
  let activeTraceSummary = null;
  let activeTraceCount = 0;
  let pendingArtifacts = [];

  // Reverse TTS-friendly word forms back to a natural display.
  // Mirrors the inverse of `tools/time_tools.py:get_current_time` and
  // `core/datetime_utils.py:tts_friendly_event_summary`. Anything that
  // doesn't match falls through unchanged.
  const WORD_NUM = {
    zero:0, one:1, two:2, three:3, four:4, five:5, six:6, seven:7,
    eight:8, nine:9, ten:10, eleven:11, twelve:12, thirteen:13,
    fourteen:14, fifteen:15, sixteen:16, seventeen:17, eighteen:18,
    nineteen:19, twenty:20, thirty:30, forty:40, fifty:50,
  };
  const ALL_NUM = { ...WORD_NUM };
  for (const [t, tv] of Object.entries(WORD_NUM)) {
    if (tv >= 20 && tv % 10 === 0) {
      for (const [o, ov] of Object.entries(WORD_NUM)) {
        if (ov >= 1 && ov <= 9) ALL_NUM[`${t}-${o}`] = tv + ov;
      }
    }
  }
  const NUM_PAT = Object.keys(ALL_NUM).sort((a,b) => b.length - a.length).join('|');
  const DAY_ORD = {
    first:1, second:2, third:3, fourth:4, fifth:5, sixth:6, seventh:7,
    eighth:8, ninth:9, tenth:10, eleventh:11, twelfth:12, thirteenth:13,
    fourteenth:14, fifteenth:15, sixteenth:16, seventeenth:17,
    eighteenth:18, nineteenth:19, twentieth:20, 'twenty-first':21,
    'twenty-second':22, 'twenty-third':23, 'twenty-fourth':24,
    'twenty-fifth':25, 'twenty-sixth':26, 'twenty-seventh':27,
    'twenty-eighth':28, 'twenty-ninth':29, thirtieth:30, 'thirty-first':31,
  };
  const ORD_PAT = Object.keys(DAY_ORD).sort((a,b) => b.length - a.length).join('|');
  const CENTURY = 'eighteen|nineteen|twenty';

  const naturalize = (text) => {
    if (typeof text !== 'string' || !text) return text;
    let s = text;
    s = s.replace(/\b([ap]) m\b/g, (_, c) => c.toUpperCase() + 'M');
    s = s.replace(new RegExp(`\\b(${CENTURY}) hundred\\b`, 'g'),
      (_, c) => String(ALL_NUM[c] * 100));
    s = s.replace(new RegExp(`\\b(${CENTURY}) oh (${NUM_PAT})\\b`, 'g'),
      (m, c, r) => {
        const rv = ALL_NUM[r];
        return (rv >= 1 && rv <= 9) ? `${ALL_NUM[c]}0${rv}` : m;
      });
    s = s.replace(new RegExp(`\\b(${CENTURY}) (${NUM_PAT})\\b`, 'g'),
      (m, c, r) => {
        const rv = ALL_NUM[r];
        return (rv >= 10 && rv <= 99) ? `${ALL_NUM[c]}${rv}` : m;
      });
    s = s.replace(new RegExp(`\\b(${NUM_PAT}) oh (${NUM_PAT}) (AM|PM)\\b`, 'g'),
      (m, h, mw, ap) => {
        const hv = ALL_NUM[h], mv = ALL_NUM[mw];
        return (hv >= 1 && hv <= 12 && mv >= 1 && mv <= 9)
          ? `${hv}:0${mv} ${ap}` : m;
      });
    s = s.replace(new RegExp(`\\b(${NUM_PAT}) (${NUM_PAT}) (AM|PM)\\b`, 'g'),
      (m, h, mw, ap) => {
        const hv = ALL_NUM[h], mv = ALL_NUM[mw];
        return (hv >= 1 && hv <= 12 && mv >= 10 && mv <= 59)
          ? `${hv}:${String(mv).padStart(2,'0')} ${ap}` : m;
      });
    s = s.replace(new RegExp(`\\b(${NUM_PAT}) (AM|PM)\\b`, 'g'),
      (m, h, ap) => {
        const hv = ALL_NUM[h];
        return (hv >= 1 && hv <= 12) ? `${hv} ${ap}` : m;
      });
    s = s.replace(/\b(\d{1,2}) (\d{2}) (AM|PM)\b/g,
      (_, h, m, ap) => `${h}:${m} ${ap}`);
    s = s.replace(new RegExp(`\\b(${NUM_PAT}) o'clock\\b`, 'g'),
      (m, h) => {
        const hv = ALL_NUM[h];
        return (hv >= 1 && hv <= 12) ? `${hv} o'clock` : m;
      });
    s = s.replace(new RegExp(`\\b(${ORD_PAT})\\b`, 'g'),
      (m) => String(DAY_ORD[m]));
    return s;
  };

  const fmtTime = (ts) => {
    if (!Number.isFinite(ts)) return '';
    const d = new Date(ts * 1000);
    return Number.isNaN(d.getTime()) ? '' : d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  };

  const resetUI = () => {
    finishTyping();
    cards.clear();
    messages.replaceChildren();
    conversationStatus.hidden = true;
    lastTs = 0;
    startupMessage = null;
    statsMsgs.clear();
    resetTraceGroup();
    pendingArtifacts = [];
    removeTyping();
    waiting = false;
    voiceBusy = false;
    syncButton();
  };

  const removeTyping = () => {
    typingEl?.remove();
    typingEl = null;
  };

  const showTyping = () => {
    removeTyping();
    typingEl = document.createElement('div');
    typingEl.className = 'typing';
    typingEl.innerHTML = '<span></span><span></span><span></span>';
    messages.appendChild(typingEl);
    scrollEnd();
  };

  const renderTrace = (ev) => {
    const wrap = document.createElement('div');
    const isReplan = ev.kind === 'plan' && ev.replan;
    wrap.className = `trace ${ev.kind}${isReplan ? ' replan' : ''}`;
    if (isReplan) {
      // Make it explicit the agent re-decided: the prior plan was superseded
      // (e.g. actions bundled after a web search are dropped and re-decided
      // from the findings), not a failure of the previous plan.
      wrap.title = 'Agent re-decided from new observations — the previous plan was superseded, not failed';
    }
    const label = document.createElement('span');
    label.className = 'label';
    label.textContent = isReplan ? 'replan' : ev.kind;
    wrap.appendChild(label);

    const body = document.createElement('span');
    const p = ev.payload || {};
    if (ev.kind === 'plan') {
      if (Array.isArray(p.actions)) {
        const names = p.actions.map(a => {
          const args = Array.isArray(a.args) ? a.args : [];
          return `${a.intent}(${args.map(JSON.stringify).join(', ')})`;
        });
        body.textContent = names.length
          ? names.join(' → ')
          : '(empty actions — falling through to stall)';
      } else if (typeof p.reply === 'string') {
        const truncated = p.reply.length > 200 ? p.reply.slice(0, 200) + '…' : p.reply;
        body.textContent = `reply: ${truncated}`;
      } else {
        body.textContent = JSON.stringify(p);
      }
    } else if (ev.kind === 'step') {
      const args = Array.isArray(p.args) ? p.args : [];
      body.textContent = `${p.intent}(${args.map(JSON.stringify).join(', ')})`;
    } else if (ev.kind === 'observation') {
      const r = naturalize(p.result || '');
      body.textContent = `${p.intent} → ${r.length > 180 ? r.slice(0, 180) + '…' : r}`;
    } else {
      body.textContent = JSON.stringify(p);
    }
    wrap.appendChild(body);
    return wrap;
  };

  const resetTraceGroup = () => {
    activeTraceGroup = null;
    activeTraceSummary = null;
    activeTraceCount = 0;
  };

  const ensureTraceGroup = () => {
    if (activeTraceGroup) return activeTraceGroup;
    activeTraceGroup = document.createElement('details');
    activeTraceGroup.className = 'trace-group';
    activeTraceSummary = document.createElement('summary');
    activeTraceSummary.textContent = 'trace';
    activeTraceGroup.appendChild(activeTraceSummary);
    if (alwaysDetail) activeTraceGroup.open = true;
    messages.appendChild(activeTraceGroup);
    return activeTraceGroup;
  };

  const updateTraceSummary = () => {
    if (!activeTraceSummary) return;
    activeTraceSummary.textContent = activeTraceCount === 1
      ? 'trace · 1 event'
      : `trace · ${activeTraceCount} events`;
  };

  // Finalise any in-flight typewriter immediately (show the full text).
  const finishTyping = () => { if (finishActive) finishActive(); };

  // Reveal voice responses progressively to roughly track speech (~165 wpm).
  // Text-chat responses are already complete and render immediately.
  const typeInto = (bubble, text) => {
    finishTyping();
    const words = text.trim().split(/\s+/).length || 1;
    const speechMs = (words / 165) * 60000;            // est. spoken duration
    const perChar = Math.min(60, Math.max(12, speechMs / text.length));
    let i = 0;
    const step = () => {
      i = Math.min(text.length, i + 1);
      bubble.textContent = text.slice(0, i);
      scrollEnd();
      if (i < text.length) {
        typingTimer = lifetime.setTimeout(step, perChar);
      } else {
        typingTimer = null;
        finishActive = null;
        // Reveal the formatted version once typing completes.
        bubble.innerHTML = renderRichText(text);
      }
    };
    finishActive = () => {
      if (typingTimer) { lifetime.clearTimeout(typingTimer); typingTimer = null; }
      bubble.innerHTML = renderRichText(text);
      finishActive = null;
    };
    step();
  };

  const fmtSecs = (s) => (s == null ? '—' : `${s.toFixed(2)}s`);

  // Build the monospace inference-stats block, adaptively (rows for stages
  // that didn't run this turn are omitted by the backend payload).
  const formatStats = (s) => {
    const L = ['Inference Stats', '-'.repeat(50)];
    L.push(`Total Response Time : ${fmtSecs(s.total)}`);
    const route = [...(s.model_route || [])];
    if (s.route === 'regex') route.push('Fast Commands');
    if (s.route === 'laya') route.push('Laya');
    if (route.length) L.push(`↳ Model route       : ${route.join(' → ')}`);
    if (s.stt)
      L.push(`↳ Audio Input (ASR) : ${fmtSecs(s.stt.seconds)} (${s.stt.model})`);
    if (s.retrieval) {
      const c = s.retrieval.chunks != null ? ` / ${s.retrieval.chunks} chunks` : '';
      L.push(`↳ Context Retrieval : ${fmtSecs(s.retrieval.seconds)} (${s.retrieval.model}${c})`);
    }
    if (s.llm) {
      const m = s.llm;
      L.push(`↳ LLM Generation    : ${fmtSecs(m.seconds)} (${m.model})`);
      if (m.prompt_profile) L.push(`  ├─ Prompt profile : ${m.prompt_profile}`);
      L.push(`  ├─ TTFT           : ${fmtSecs(m.ttft)}`);
      L.push(`  ├─ End-to-end output tokens/sec : ${m.tps != null ? m.tps.toFixed(1) + ' t/s' : '—'}`);
      if (m.decode_tps != null) L.push(`  ├─ Decode rate     : ${m.decode_tps.toFixed(1)} t/s`);
      L.push(`  ├─ Token Count    : ${m.prompt_tokens} prompt | ${m.output_tokens} output`);
      if (m.prompt_component_tokens_estimated) {
        const p = m.prompt_component_tokens_estimated;
        L.push(`  ├─ Prompt tokens (est.) : system/schema ${p.system_and_tool_schema ?? 0} | history ${p.conversation_history ?? 0} | user ${p.current_user ?? 0}`);
      }
      L.push(`  └─ Agent Loop     : ${m.calls} call${m.calls === 1 ? '' : 's'} | ${m.tools} tool${m.tools === 1 ? '' : 's'}`);
    }
    if (s.laya)
      L.push(`↳ Semantic Routing  : ${fmtSecs(s.laya.seconds)} (${s.laya.model})`);
    if (s.tts)
      L.push(`↳ Audio Output(TTS) : ${fmtSecs(s.tts.seconds)} (${s.tts.model})`);
    L.push('-'.repeat(50));
    if (s.vram)
      L.push(`VRAM Usage          : ${s.vram.used.toFixed(1)} GB / ${s.vram.total.toFixed(1)} GB`);
    if (s.ram)
      L.push(`RAM Usage           : ${s.ram.used.toFixed(1)} GB / ${s.ram.total.toFixed(1)} GB`);
    return L.join('\n');
  };

  // Tiny muted button (bottom-right of the meta row) + collapsible detail panel.
  const attachStats = (wrap, ev) => {
    const meta = wrap.querySelector('.meta');
    const btn = document.createElement('button');
    btn.className = 'stats-btn';
    btn.type = 'button';
    const panel = document.createElement('div');
    panel.className = alwaysDetail ? 'stats-panel' : 'stats-panel hidden';
    const entry = { stats: ev.stats, panel, btn };
    entry.refresh = () => {
      btn.textContent = fmtSecs(entry.stats.total);
      panel.textContent = formatStats(entry.stats);
    };
    statsMsgs.set(ev.ts, entry);
    entry.refresh();
    btn.addEventListener('click', () => {
      panel.classList.toggle('hidden');
      scrollEnd();
    });
    meta.appendChild(btn);
    wrap.appendChild(panel);
  };

  const appendMessage = (ev, live = false) => {
    // Ignore protocol events, including any retained in older server history.
    if (!ev || typeof ev.role !== 'string' || !ev.role) return;
    // Stats patch (e.g. TTS time, known only after playback): merge into the
    // already-rendered assistant message keyed by ref_ts. Handled before the
    // dedup guard since it carries its own later ts.
    if (ev.role === 'conversation_storage_error') {
      showConversationStatus('Warning: this conversation could not be saved to disk. Do not rely on it surviving a restart.');
      return;
    }
    if (ev.role === 'thinking') {
      onThinking(ev);
      return;
    }
    if (ev.role === 'stopped') {
      // A turn was stopped (dashboard button or voice). Snap any in-flight
      // typewriter to full, drop the typing indicator, and revert the button —
      // no answer bubble follows.
      finishTyping();
      removeTyping();
      waiting = false;
      voiceBusy = false;
      syncButton();
      return;
    }
    if (ev.role === 'stats') {
      const entry = statsMsgs.get(ev.ref_ts);
      if (entry && ev.patch) {
        Object.assign(entry.stats, ev.patch);
        entry.refresh();
      }
      return;
    }
    if (ev.role === 'conversation_title') {
      if (ev.conversation_id === conversationId) {
        chatTitle.textContent = ev.title;
        onSelectionChange(conversationId, conversationId);
      }
      return;
    }
    if (!['assistant', 'user', 'agent', 'context_reset'].includes(ev.role)) return;
    const isStartup = ev.role === 'assistant' && ev.source === 'startup';
    // The startup greeting is a permanent introduction, not a chronological
    // turn: history and SSE can arrive in either order, so never let its older
    // timestamp suppress it and keep its single bubble first.
    if (isStartup) {
      if (startupMessage) return;
    } else {
      if (ev.ts <= lastTs && lastTs > 0) return; // duplicate (history replay)
      lastTs = ev.ts;
    }
    finishTyping();  // a new event ends any prior turn's animation

    if (ev.role === 'context_reset') {
      const notice = document.createElement('p');
      notice.className = 'context-notice';
      notice.textContent = 'Working context reset.';
      messages.append(notice);
      scrollEnd();
      return;
    }

    if (ev.role === 'agent') {
      if (ev.kind === 'observation' && ev.payload?.artifact) pendingArtifacts.push(ev.payload.artifact);
      ensureTraceGroup();
      activeTraceGroup.appendChild(renderTrace(ev));
      activeTraceCount++;
      updateTraceSummary();
      scrollEnd();
      return;
    }

    if (ev.role === 'user') {
      if (ev.conversation_history_changed && ev.conversation_id === conversationId) {
        onSelectionChange(conversationId, conversationId);
      }
      resetTraceGroup();
      pendingArtifacts = [];
    }
    if (ev.role === 'assistant') removeTyping();

    const wrap = document.createElement('div');
    wrap.className = `msg ${ev.role}`;

    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    if (ev.source === 'learn' && ev.language) bubble.lang = ev.language;
    const text = ev.role === 'assistant' && ev.source !== 'learn'
      ? naturalize(String(ev.content ?? '')).replace(/<\|[^|>]+\|>/g, '').replace(BREEZE_AUDIO_TAG_RE, '').replace(/[ \t]{2,}/g, ' ').trim()
      : ev.content;
    const animate = ev.role === 'assistant' && ev.source === 'voice' && live && !!text;
    // Assistant text is rendered as safe Markdown (bold, lists, code); user
    // messages and everything else stay literal text.
    if (animate) bubble.textContent = '';
    else if (ev.role === 'assistant') bubble.innerHTML = renderRichText(text);
    else bubble.textContent = text;

    const meta = document.createElement('div');
    meta.className = 'meta';
    const tag = document.createElement('span');
    const source = typeof ev.source === 'string' && ev.source ? ev.source : 'system';
    tag.className = `tag ${source}`;
    tag.textContent = ev.input_mode === 'voice' && source === 'learn' ? 'Voice transcript' : source;
    meta.append(tag);
    if (ev.role === 'user' && ev.attachment?.filename) {
      const attached = document.createElement('span');
      attached.className = 'tag attachment-tag';
      attached.textContent = `Image: ${ev.attachment.filename}`;
      meta.append(attached);
    }
    if (ev.role === 'assistant' && ev.source === 'voice' && ev.tts_backend === 'higgs-gguf') {
      const credit = 'This audio was created with Boson AI\'s Higgs Audio — https://www.boson.ai/higgs-audio';
      const disclosure = document.createElement('span');
      disclosure.className = 'higgs-credit';
      disclosure.textContent = credit;
      meta.append(disclosure);
    }
    // Which satellite/room this turn came from — only worth a second pill
    // when there's something more specific to say than the source tag above
    // already does. A labelled satellite ("kitchen") or a chosen HA room
    // (server-side fallback to SatelliteSession.ha_area_name) is new
    // information; an unlabelled, no-room satellite isn't (voice/text
    // already says as much).
    if (ev.satellite_label) {
      const loc = document.createElement('span');
      loc.className = 'tag location';
      loc.textContent = ev.satellite_label;
      meta.append(loc);
    }
    const time = document.createElement('span');
    time.textContent = fmtTime(ev.ts);
    meta.append(time);

    if (ev.role === 'assistant' && text) {
      const learnBubble = ev.source === 'learn';
      // The lesson stream may connect after the transcript is restored.
      // Keep the control available to reveal when playback becomes possible.
      const play = document.createElement('button');
      play.className = 'msg-play';
      play.type = 'button';
      play.setAttribute('aria-label', 'Read this response aloud');
      play.title = 'Read aloud';
      const playIcon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      playIcon.setAttribute('viewBox', '0 0 24 24');
      playIcon.setAttribute('aria-hidden', 'true');
      const playPath = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      playPath.setAttribute('d', 'M8 5.5v13l10-6.5z');
      playIcon.append(playPath);
      play.append(playIcon);
      if (learnBubble) play.dataset.learn = ev.language ?? '';
      play.hidden = learnBubble ? !learningReplay.includes(ev.language) : practice;
      play.addEventListener('click', async () => {
        play.disabled = true;
        try {
          let body;
          if (learnBubble) {
            const session = getLearningSession?.();
            if (!session) throw new Error('this learning session has ended');
            body = { session, text, language: ev.language };
          } else {
            const satelliteId = await connectSpeaker();
            if (!satelliteId) throw new Error('speaker connection failed');
            body = { text, satellite_id: satelliteId };
          }
          const response = await fetch(learnBubble ? '/learn/replay' : '/replay', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          if (!response.ok) throw new Error(`replay request failed: ${response.status}`);
        } catch (err) {
          console.warn('replay failed', err);
        } finally {
          play.disabled = false;
        }
      });
      meta.append(play);
    }

    const artifacts = ev.role === 'assistant'
      ? renderArtifacts([...(ev.artifact ? [ev.artifact] : []), ...pendingArtifacts]) : [];
    if (artifacts.length) wrap.classList.add('has-artifacts');
    wrap.append(...artifacts, bubble, meta);
    if (ev.role === 'assistant') pendingArtifacts = [];
    if (isStartup) {
      messages.prepend(wrap);
      startupMessage = wrap;
    } else {
      messages.appendChild(wrap);
    }
    // The submit handler starts the thinking indicator before the SSE user
    // event arrives; move it after that user bubble rather than above it.
    if (ev.role === 'user' && typingEl) messages.appendChild(typingEl);
    if (ev.role === 'user') syncUndoTarget();
    if (ev.role === 'assistant' && ev.stats) attachStats(wrap, ev);
    if (animate) typeInto(bubble, text);
    scrollEnd();

    if (ev.role === 'assistant') {
      // Text turns end here; voice turns stay "busy" through TTS (cleared by
      // the /status poll once playback finishes) so the stop button can still
      // cut off speech.
      if (waiting) { waiting = false; input.focus(); }
      if (ev.source === 'text') voiceBusy = false;
      syncButton();
    }
  };

  // Replay availability follows the lesson state (stop, another tab taking
  // over, mic off), so re-check the buttons already in the transcript.
  const syncLearnReplay = () => {
    for (const btn of messages.querySelectorAll('.msg-play')) {
      btn.hidden = btn.hasAttribute('data-learn') ? !learningReplay.includes(btn.dataset.learn) : practice;
    }
  };

  const scrollEnd = () => {
    requestAnimationFrame(() => { chat.scrollTop = chat.scrollHeight; });
  };

  const setLive = (on) => {
    statusDot.classList.toggle('live', !!on);
    statusText.textContent = on ? 'Connected' : 'Reconnecting';
    statusText.parentElement.title = statusText.textContent;
  };

  const autosize = () => {
    input.style.height = 'auto';
    // scrollHeight excludes the textarea's 1px border, but box-sizing:
    // border-box means style.height includes it — without the +2 the box
    // comes up 2px short of the content on every resize (even one line),
    // which was tripping the overflow scrollbar prematurely.
    input.style.height = Math.min(input.scrollHeight + 2, 140) + 'px';
  };

  const showConversationStatus = (message) => {
    conversationStatus.hidden = false;
    conversationStatus.textContent = message;
    scrollEnd();
  };

  const loadHistory = (minimumRevision = null) => {
    if (minimumRevision !== null) {
      if (revision !== null && minimumRevision <= revision) return;
      requiredRevision = Math.max(requiredRevision, minimumRevision);
    }
    if (historySync) return historySync;
    historySync = (async () => {
      try {
        let state;
        let attempts = 0;
        do {
          const response = await fetch('/history?state=true', { signal: lifetime.signal, cache: 'no-store' });
          if (!response.ok) throw new Error(`status ${response.status}`);
          state = await response.json();
          if (lifetime.destroyed) return;
          // A switch can reach SSE before an earlier history request returns.
        } while (state.revision < requiredRevision && ++attempts < 3);
        if (state.revision < requiredRevision) throw new Error('Outdated transcript');
        if (revision !== null && state.revision !== revision) {
          if (pendingComposerText === null) {
            input.value = '';
            clearAttachment();
          }
          autosize();
        }
        resetUI();
        revision = state.revision;
        conversationId = state.conversation_id;
        chatTitle.textContent = state.title || 'New chat';
        onSelectionChange(state.active_id, state.conversation_id);
        for (const event of state.events) {
          if (event.role !== 'thinking') appendMessage(event);
        }
        syncLearnReplay();
        if (!state.persisted) appendMessage({ role: 'conversation_storage_error' });
        // An undo may have landed while this reload was in flight; the
        // transcript is current now, so hand the reverted text to the composer.
        restoreComposer();
      } catch (error) {
        if (!lifetime.destroyed) {
          console.warn('history failed', error);
          showConversationStatus('Could not load the transcript. Reconnecting…');
          reconnect();
        }
      } finally {
        historySync = null;
        if (resyncAfterHistory && !lifetime.destroyed) {
          resyncAfterHistory = false;
          loadHistory();
        } else {
          syncButton();
          const events = pendingEvents;
          pendingEvents = [];
          if (!lifetime.destroyed) {
            for (const event of events) {
              if (event.revision === revision) appendMessage(event, true);
            }
          }
        }
      }
    })();
    syncButton();
    return historySync;
  };

  const reconnect = () => {
    if (!stream) return;
    setLive(false);
    stream.close();
    stream = null;
    resyncAfterHistory = false;
    lifetime.setTimeout(startStream, 2000);
  };

  const startStream = () => {
    if (lifetime.destroyed) return;
    stream?.close();
    const es = stream = new EventSource(`/stream?state=true&tab=${tab}`);
    es.onopen = () => {
      if (stream !== es) return;
      setLive(true);
      requiredRevision = 0;
      streamHasOpened = true;
      onNotification?.();
      // The initial snapshot can predate the subscription. Fetch again after
      // connecting and keep live events queued until that snapshot is applied.
      if (historySync) resyncAfterHistory = true;
      else loadHistory();
      onHistoryChange();
      onExclusiveChange();
    };
    es.onmessage = (e) => {
      if (!e.data || stream !== es) return;
      try {
        const event = JSON.parse(e.data);
        if (event.role === 'notification') return onNotification?.(event);
        if (event.role === 'conversation_title' || event.conversation_history_changed) onHistoryChange();
        if (event.role === 'exclusive_changed') {
          onExclusiveChange();
        } else if (event.role === 'conversation_history_changed') {
          onHistoryChange();
        } else if (event.role === 'reset' || event.role === 'conversation_loaded') {
          loadHistory(event.revision);
          onHistoryChange();
        } else if (historySync || event.revision > revision) {
          pendingEvents.push(event);
          loadHistory(event.revision);
        } else if (event.revision === revision) {
          appendMessage(event, true);
        }
      } catch (err) { console.warn(err); }
    };
    es.onerror = () => { if (stream === es) reconnect(); };
  };

  lifetime.listen(input, 'input', autosize);
  lifetime.listen(attachmentAdd, 'click', () => {
    attachmentRevision = revision;
    attachmentFile.click();
  });
  lifetime.listen(attachmentFile, 'change', () => {
    const file = attachmentFile.files[0];
    attachmentFile.value = '';
    if (!file || attachmentRevision !== revision || attachmentAdd.disabled) return;
    if (file.size > 8 * 1024 * 1024) {
      showConversationStatus('The image is larger than 8 MiB.');
      return;
    }
    if (file.type && !['image/png', 'image/jpeg'].includes(file.type)) {
      showConversationStatus('Choose a PNG or JPEG image.');
      return;
    }
    clearAttachment();
    attachment = { file, previewUrl: URL.createObjectURL(file) };
    attachmentPreview.src = attachment.previewUrl;
    attachmentName.textContent = file.name;
    attachmentDraft.hidden = false;
    conversationStatus.hidden = true;
    input.focus();
  });
  lifetime.listen(attachmentRemove, 'click', () => {
    clearAttachment();
    attachmentAdd.focus();
  });
  lifetime.listen(input, 'keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit();
    }
  });

  const postChat = async (text, image = null, signal = undefined) => {
    const fields = { text, ...getChatContext(), conversation_revision: revision };
    let body = JSON.stringify(fields);
    let headers = { 'Content-Type': 'application/json' };
    if (image) {
      body = new FormData();
      for (const [key, value] of Object.entries(fields)) {
        if (value != null) body.append(key, value);
      }
      body.append('image', image.file);
      headers = undefined;
    }
    const response = await fetch('/chat', {
      method: 'POST', headers, body, signal,
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(typeof body.detail === 'string' ? body.detail : 'Could not send your message.');
    }
  };

  lifetime.listen(form, 'submit', async (e) => {
    e.preventDefault();
    if (locked) return;
    if (practice) {
      if (!practiceAvailable || !transcriptReady()) return;
      const text = input.value.trim();
      if (!text) return;
      input.value = '';
      autosize();
      const submittedRevision = revision;
      try {
        await submitPractice(text);
      } catch {
        if (revision === submittedRevision && !input.value) { input.value = text; autosize(); }
      }
      if (!input.disabled) input.focus();
      return;
    }
    // While working, the button is a stop button (and Enter stops too).
    if (waiting || voiceBusy) { doStop(); return; }
    if (!transcriptReady() || imageRequest) return;
    const text = input.value.trim();
    if (!text) return;
    const image = attachment;
    const controller = image ? new AbortController() : null;
    imageRequest = controller;
    conversationStatus.hidden = true;
    waiting = true;
    syncButton();
    input.value = '';
    autosize();
    showTyping();
    const submittedRevision = revision;
    try {
      await postChat(text, image, controller?.signal);
      if (image && image === attachment) clearAttachment();
    } catch (err) {
      if (lifetime.destroyed || submittedRevision !== revision) return;
      if (err.name !== 'AbortError') showConversationStatus(err.message);
      if (!input.value) { input.value = text; autosize(); }
      removeTyping();
      waiting = false;
      syncButton();
      input.focus();
    } finally {
      if (controller && imageRequest === controller) {
        imageRequest = null;
        syncButton();
      }
    }
  });
  // Reflect the configured preference onto every rendered turn.
  const applyDetailPref = () => {
    document.querySelectorAll('.trace-group').forEach(g => { g.open = alwaysDetail; });
    document.querySelectorAll('.stats-panel').forEach(p =>
      p.classList.toggle('hidden', !alwaysDetail));
  };
  applyDetailPref();

  async function submitCommand(text, button) {
    if (locked || practice || waiting || voiceBusy || !transcriptReady() || lifetime.destroyed) return;
    conversationStatus.hidden = true;
    button.disabled = true;
    waiting = true;
    syncButton();
    showTyping();
    const submittedRevision = revision;
    try {
      await postChat(text);
    } catch (err) {
      if (lifetime.destroyed || submittedRevision !== revision) return;
      showConversationStatus(err.message);
      removeTyping();
      waiting = false;
      syncButton();
    } finally { button.disabled = false; }
  }
  lifetime.listen(document, 'visibilitychange', finishTyping);
  const start = () => {
    loadHistory();
    startStream();
  };
  const destroy = () => {
    imageRequest?.abort();
    clearAttachment();
    lifetime.destroy();
    stream?.close();
    stream = null;
    finishTyping();
    removeTyping();
    cards.destroy();
    statsMsgs.clear();
  };
  const setVoiceBusy = busy => {
    if (busy !== voiceBusy) { voiceBusy = busy; syncButton(); }
  };

  return {
    start,
    destroy,
    setVoiceBusy,
    setImageAttachments(available, external) {
      if (canAttachImage === available && externalImages === external) return;
      canAttachImage = available;
      externalImages = external;
      syncButton();
    },
    setPractice({ learning, locked: unavailable, available, replay }) {
      practice = learning;
      learningReplay = replay;
      locked = unavailable;
      practiceAvailable = available;
      syncButton();
      syncLearnReplay();
    },
    isTextTurnActive: () => waiting,
    loadHistory,
    focusComposer: () => input.focus(),
    focusTranscript: () => chatTitle.focus({ preventScroll: true }),
    // Drop an unsent draft and attachments. A profile lock/switch must not
    // carry one person's half-written message into the next session.
    clearDraft() {
      input.value = '';
      clearAttachment();
      autosize();
    },
  };
}
