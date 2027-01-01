import { api, escapeHtml as esc } from './browser-utils.js';
import { createClipRecorder, micErrorMessage } from './mic-recorder.js';

/**
 * Voice ID enrolment wizard (plan Phase 4).
 *
 * Flow: intro → three prompt clips (one at a time, localised by the server)
 * → trial phrase → fresh PIN confirmation → atomic commit. Raw clips live in
 * memory only; the server keeps drafts in memory and purges them on commit,
 * cancel, lock, PIN reset and TTL expiry. The microphone is requested only
 * after **Start**, the caller's satellite streaming is paused while a clip
 * records (``onRecordingChange``), and every failure path (denied permission,
 * insecure origin, missing model, cancellation) leaves the profile usable.
 */

// Server sends machine reasons; the wizard phrases them (server-side prompt
// catalog localises the phrases themselves).
const REASON_MESSAGES = {
  too_short: 'That clip was too short — speak for a few more seconds.',
  too_long: 'That clip was too long — keep it under 12 seconds.',
  too_quiet: 'Too quiet — speak a little louder, closer to the microphone.',
  clipped: 'The recording was distorted — move a little further from the microphone.',
  inconsistent: 'That clip sounded different from the others — please record it again.',
};

export function createVoiceWizard({ onRecordingChange } = {}) {
  let panel = null;          // container element the wizard renders into
  let recorder = null;       // active clip recorder (null when idle)
  let micOpen = false;       // whether we hold the microphone
  let playbackUrl = null;    // object URL for the current playback blob
  let state = null;          // {language, prompts, trial, enrolled, stale}
  let enrolled = false;      // a usable reference already exists
  const clips = [null, null, null];   // Blobs, memory only — never stored
  let testResult = null;     // {passed, similarity, close_match}
  const reRecord = new Set(); // accepted clips the server flagged as weak

  // --- microphone / satellite coordination ---------------------------------

  function notify(active) {
    if (!onRecordingChange) return;
    try { onRecordingChange(active); } catch { /* caller problem must not wedge the wizard */ }
  }

  function setMic(active) {
    micOpen = active;
    notify(active);
  }

  function stopRecorder() {
    if (recorder) {
      recorder.cancel();
      recorder = null;
    }
    setMic(false);
  }

  function revokePlayback() {
    if (playbackUrl) {
      URL.revokeObjectURL(playbackUrl);
      playbackUrl = null;
    }
  }

  // --- rendering helpers ----------------------------------------------------

  function el(html) {
    const div = document.createElement('div');
    div.innerHTML = html.trim();
    return div.firstElementChild;
  }

  function render(node) {
    if (!panel) return;
    revokePlayback();
    panel.innerHTML = '';
    panel.appendChild(node);
  }

  function statusLine(text) {
    const p = document.createElement('p');
    p.className = 'voice-status';
    p.setAttribute('role', 'status');
    p.setAttribute('aria-live', 'polite');
    p.textContent = text || '';
    return p;
  }

  function progressDots(done, total) {
    const ol = document.createElement('ol');
    ol.className = 'voice-progress';
    for (let i = 0; i < total; i++) {
      const li = document.createElement('li');
      li.textContent = i < done ? '✓' : `${i + 1}`;
      li.className = i < done ? 'done' : (i === done ? 'current' : '');
      ol.appendChild(li);
    }
    return ol;
  }

  // --- intro ----------------------------------------------------------------

  async function open(container) {
    panel = container;
    // Refresh enrolment state from the server (the profile menu may be stale).
    try {
      const me = await api('/me');
      enrolled = !!(me.profile && me.profile.voice_enrolled);
    } catch {
      enrolled = false;
    }
    renderIntro();
  }

  function renderIntro() {
    stopRecorder();
    const wrap = el(`
      <div class="voice-wizard">
        <h3>Voice ID</h3>
        <p>Voice ID stores a numerical voice signature (an embedding) on this
           server — never your recording, and nothing is transcribed. It lets
           the assistant recognise your voice on shared microphones.</p>
        <p>Someone with a very similar voice may be confused with you. You can
           remove your Voice ID at any time; removal deletes the signature
           immediately.</p>
        <p class="voice-status" data-role="intro-status" role="status"></p>
      </div>
    `);
    const status = wrap.querySelector('[data-role="intro-status"]');
    if (enrolled) {
      status.textContent = 'Your Voice ID is active.';
      const replace = document.createElement('button');
      replace.className = 'primary';
      replace.textContent = 'Replace Voice ID';
      replace.addEventListener('click', startFlow);
      const remove = document.createElement('button');
      remove.textContent = 'Remove Voice ID';
      remove.addEventListener('click', removeEnrollment);
      wrap.append(replace, remove);
    } else {
      const start = document.createElement('button');
      start.className = 'primary';
      start.textContent = 'Start';
      start.addEventListener('click', startFlow);
      const later = document.createElement('button');
      later.textContent = 'Not now';
      later.addEventListener('click', () => renderIntro());
      wrap.append(start, later);
    }
    render(wrap);
  }

  // --- flow -------------------------------------------------------------------

  async function startFlow() {
    const wrap = el(`<div class="voice-wizard"><h3>Voice ID</h3>
      <p class="voice-status" role="status">Starting…</p></div>`);
    render(wrap);
    const status = wrap.querySelector('[role="status"]');
    try {
      state = await api('/me/voice-id/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ language: navigator.language || '' }),
      });
    } catch (err) {
      status.textContent = err.message || 'Could not start the wizard.';
      return;
    }
    enrolled = !!state.enrolled;
    if (state.stale) {
      status.textContent = 'Your Voice ID was built with an older model — please enrol again.';
    }
    clips.fill(null);
    testResult = null;
    reRecord.clear();
    renderClipStep(0);
  }

  function cancelFlow() {
    stopRecorder();
    api('/me/voice-id/cancel', { method: 'POST' }).catch(() => { /* best effort */ });
    renderIntro();
  }

  /** One recording step: prompt, level meter, Record/Stop, playback, upload. */
  function renderClipStep(index) {
    stopRecorder();
    const isTrial = index === 3;
    const prompt = isTrial ? state.trial : state.prompts[index];
    const doneCount = clips.filter(Boolean).length;

    const wrap = el(`
      <div class="voice-wizard">
        <h3>Voice ID</h3>
        ${isTrial ? '' : progressDots(doneCount, 3)}
        <p class="voice-prompt">${esc(prompt)}</p>
        ${isTrial ? '<p class="voice-hint">This trial phrase is checked but never stored in your reference.</p>' : ''}
        <div class="voice-meter" aria-hidden="true"><div class="voice-meter-fill"></div></div>
        <p class="voice-status" data-role="status" role="status" aria-live="polite"></p>
        <div data-role="actions"></div>
        <div data-role="review" hidden>
          <audio data-role="audio" preload="auto"></audio>
          <div data-role="review-actions"></div>
        </div>
        <button data-role="cancel" type="button">Cancel</button>
      </div>
    `);
    render(wrap);

    const status = wrap.querySelector('[data-role="status"]');
    const actions = wrap.querySelector('[data-role="actions"]');
    const review = wrap.querySelector('[data-role="review"]');
    const audio = wrap.querySelector('[data-role="audio"]');
    const reviewActions = wrap.querySelector('[data-role="review-actions"]');
    const meterFill = wrap.querySelector('.voice-meter-fill');
    wrap.querySelector('[data-role="cancel"]').addEventListener('click', cancelFlow);

    let blob = null;

    const setMeter = (rms) => {
      // 0.2 s frames; map RMS into a friendly 0..1 bar.
      const level = Math.max(0, Math.min(1, rms * 12));
      meterFill.style.width = `${Math.round(level * 100)}%`;
    };

    async function record() {
      status.textContent = 'Starting microphone…';
      let rec;
      try {
        rec = await createClipRecorder({ onLevel: setMeter });
      } catch (err) {
        status.textContent = micErrorMessage(err);
        return;
      }
      recorder = rec;
      setMic(true);
      status.textContent = 'Recording… speak the phrase at normal distance.';
      recordBtn.disabled = true;
      stopBtn.disabled = false;
    }

    function showReview() {
      review.hidden = false;
      audio.src = playbackUrl;
      const play = document.createElement('button');
      play.type = 'button';
      play.textContent = 'Play';
      play.addEventListener('click', () => audio.play().catch(() => {}));
      const again = document.createElement('button');
      again.type = 'button';
      again.textContent = 'Record again';
      again.addEventListener('click', () => {
        review.hidden = true;
        revokePlayback();
        actions.hidden = false;
        status.textContent = '';
        meterFill.style.width = '0%';
        recordBtn.disabled = false;
        stopBtn.disabled = true;
      });
      const use = document.createElement('button');
      use.type = 'button';
      use.className = 'primary';
      use.textContent = isTrial ? 'Check this phrase' : 'Use this clip';
      use.addEventListener('click', () => submitClip(blob));
      reviewActions.replaceChildren(play, again, use);
    }

    function stopRecording() {
      if (!recorder) return;
      blob = recorder.stop();
      recorder = null;
      setMic(false);
      actions.hidden = true;
      status.textContent = `Recorded ${(blob.size / 1024).toFixed(0)} KB — listen, then use it.`;
      revokePlayback();
      playbackUrl = URL.createObjectURL(blob);
      showReview();
    }

    const recordBtn = document.createElement('button');
    recordBtn.type = 'button';
    recordBtn.className = 'primary';
    recordBtn.textContent = 'Record';
    recordBtn.addEventListener('click', record);
    const stopBtn = document.createElement('button');
    stopBtn.type = 'button';
    stopBtn.textContent = 'Stop';
    stopBtn.disabled = true;
    stopBtn.addEventListener('click', stopRecording);
    actions.replaceChildren(recordBtn, stopBtn);

    async function submitClip(clip) {
      status.textContent = 'Checking…';
      recordBtn.disabled = true;
      let res;
      try {
        const fd = new FormData();
        if (isTrial) {
          fd.append('file', clip, 'trial.wav');
          res = await api('/me/voice-id/test', { method: 'POST', body: fd });
        } else {
          fd.append('index', String(index));
          fd.append('file', clip, `clip_${index}.wav`);
          res = await api('/me/voice-id/sample', { method: 'POST', body: fd });
        }
      } catch (err) {
        status.textContent = err.message || 'Upload failed — try again.';
        recordBtn.disabled = false;
        return;
      }

      if (isTrial) {
        testResult = res;
        if (res.passed) {
          renderSaveStep();
        } else {
          status.textContent =
            `That didn't match your other clips (score ${(res.similarity ?? 0).toFixed(2)}). ` +
            'Try again in a quieter room, a little closer to the microphone.';
          review.hidden = true;
          actions.hidden = false;
          recordBtn.disabled = false;
          stopBtn.disabled = true;
        }
        return;
      }

      if (!res.accepted) {
        // Re-ask just the weak clip(s).
        const msgs = (res.reasons || []).map((r) => REASON_MESSAGES[r] || r);
        status.textContent = msgs.join(' ');
        review.hidden = true;
        actions.hidden = false;
        recordBtn.disabled = false;
        stopBtn.disabled = true;
        return;
      }

      clips[index] = clip;
      (res.record_again || []).forEach((i) => reRecord.add(i));
      if (reRecord.size) {
        const next = Math.min(...reRecord);
        status.textContent = `Clip ${next + 1} needs to be recorded again.`;
        renderClipStep(next);
        return;
      }
      if (index < 2) {
        renderClipStep(index + 1);
      } else {
        renderClipStep(3);
      }
    }
  }

  /** Fresh PIN confirmation, then atomic commit. */
  function renderSaveStep() {
    const wrap = el(`
      <div class="voice-wizard">
        <h3>Voice ID</h3>
        <p class="voice-status" role="status">Trial matched — your Voice ID is ready to save.</p>
        ${testResult?.close_match ? `
          <p class="voice-hint">Heads up: another enrolled voice sounds similar to
             these clips. You can still save, but recognition between you two may
             be less reliable.</p>` : ''}
        ${enrolled ? '<p class="voice-hint">Your previous Voice ID stays in use until you save this one.</p>' : ''}
        <label for="voice-pin">Enter your PIN to confirm</label>
        <input id="voice-pin" type="password" inputmode="numeric" pattern="[0-9]{6}" maxlength="6" autocomplete="off">
        <p class="voice-status error" data-role="error" hidden></p>
        <div data-role="actions">
          <button data-role="save" class="primary">Save Voice ID</button>
          <button data-role="cancel" type="button">Cancel</button>
        </div>
      </div>
    `);
    render(wrap);
    const pinInput = wrap.querySelector('#voice-pin');
    const error = wrap.querySelector('[data-role="error"]');
    const saveBtn = wrap.querySelector('[data-role="save"]');
    wrap.querySelector('[data-role="cancel"]').addEventListener('click', cancelFlow);
    pinInput.focus();

    saveBtn.addEventListener('click', async () => {
      error.hidden = true;
      if (!/^\d{6}$/.test(pinInput.value)) {
        error.textContent = 'PIN must be exactly 6 digits';
        error.hidden = false;
        return;
      }
      saveBtn.disabled = true;
      try {
        await api('/me/voice-id/commit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ pin: pinInput.value }),
        });
        enrolled = true;
        clips.fill(null);
        testResult = null;
        renderDone();
      } catch (err) {
        error.textContent = err.message || 'Could not save your Voice ID.';
        error.hidden = false;
        saveBtn.disabled = false;
      }
    });
    pinInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') saveBtn.click();
    });
  }

  function renderDone() {
    const wrap = el(`
      <div class="voice-wizard">
        <h3>Voice ID</h3>
        <p class="voice-status" role="status">Saved. Your voice signature is active on this server.</p>
        <p class="voice-hint">You can remove it any time from this screen.</p>
        <button data-role="done" class="primary">Done</button>
      </div>
    `);
    wrap.querySelector('[data-role="done"]').addEventListener('click', renderIntro);
    render(wrap);
  }

  async function removeEnrollment() {
    if (!window.confirm('Remove your Voice ID? The signature is deleted immediately; you can enrol again later.')) return;
    const wrap = el(`<div class="voice-wizard"><h3>Voice ID</h3>
      <p class="voice-status" role="status">Removing…</p></div>`);
    render(wrap);
    const status = wrap.querySelector('[role="status"]');
    try {
      await api('/me/voice-id', { method: 'DELETE' });
      enrolled = false;
      renderIntro();
    } catch (err) {
      status.textContent = err.message || 'Could not remove your Voice ID.';
      const back = document.createElement('button');
      back.textContent = '← Back';
      back.addEventListener('click', renderIntro);
      wrap.appendChild(back);
    }
  }

  /** Called when the profile panel closes: release the mic, keep the draft. */
  function close() {
    stopRecorder();
    revokePlayback();
  }

  return { open, close };
}
