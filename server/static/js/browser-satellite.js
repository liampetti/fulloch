import { createLifetime } from './browser-lifetime.js';

export function createBrowserSatellite({ onPlaybackChange = () => {}, onLearningDisconnect = () => {}, tab = '' }) {
  // The browser uses the satellite transport for full-duplex conversation
  // and speaker-only replay. Wake-word mode stays on dedicated satellites.
  // Protocol (binary = Float32 PCM; text = JSON control):
  //   browser → server:  Float32 chunks at 16 kHz mono
  //   server  → browser: {"type":"session","satellite_id":<str>} — sent once,
  //                      right after connect; lets this tab tell (via
  //                      /status's active_owner_id) whether a busy turn is
  //                      its own or another satellite's
  //   server  → browser: {"type":"tts_start","sr":<int>}
  //                      <binary Float32 chunks>
  //   browser → server:  {"type":"tts_credit","seconds":<float>}
  //                      {"type":"tts_end"} — all chunks sent; browser
  //                      playback may continue until `satPlayAt`
  //                      {"type":"tts_cancel"}  — barge-in: stop already-
  //                      scheduled playback immediately

  const lifetime = createLifetime();
  const satBtn = document.getElementById('satellite-btn');
  let satWs = null;
  let satConnecting = false;
  let connectionGeneration = 0;
  let resolveConnection = null;
  let satAudioCtx = null;
  let satMicStream = null;
  let satWorkletNode = null;
  let satPlayAt = 0;        // AudioContext scheduled-end time for TTS chunks
  let satTtsSr = 24000;     // sample rate announced by server in tts_start
  let satTtsActive = false; // false after cancel/end, so stale PCM is ignored
  let satScheduledSources = [];  // AudioBufferSourceNodes pending/playing, so tts_cancel can stop them
  let satSpeaking = false;
  let satPendingPcm = [];
  let satPendingSamples = 0;
  const SAT_PLAYBACK_BATCH_SECONDS = 0.24;
  // A mid-stream quiet gap is normal — synthesis can fall briefly behind
  // playback — so "playback ended" is only believed after tts_end (the
  // server's last-chunk marker) or a sustained silence.
  const SAT_PLAYBACK_QUIET_MS = 1500;
  let satStreamEnded = false;
  let satPlaybackQuietTimer = null;
  let satMicMuted = false;  // true during TTS playback — stops mic data to prevent echo
  let learningSession = null;
  let learningMic = true;
  let satMicResumeTimer = null;  // setTimeout handle for delayed unmute after satPlayAt
  let satHalfDuplex = true; // false when barge-in or Conversation mode keeps the mic live
  let satPlaybackOnly = false; // replay speaker connection; no microphone stream
  let mySatelliteId = null; // this tab's own id, from the "session" frame
  let satHeartbeatTimer = null;
  const SAT_HEARTBEAT_MS = 15000;
  // This capability is supplied only by a paired app's origin-scoped bridge.
  // Native code independently asks the user before capturing audio.
  const nativeVoice = window.FullochNativeVoice || null;
  const nativeSatelliteMode = document.getElementById('native-satellite-mode');
  let nativeActive = false;
  let nativeStarting = false;
  let nativeStopping = false;

  const SAT_AREA_KEY = 'sat_ha_area';
  let satHaArea = '';
  try { satHaArea = localStorage.getItem(SAT_AREA_KEY) || ''; } catch { /* Storage blocked. */ }
  let satAreaName = '';   // display name for the pill, resolved once areas load
  const satAreaPill = document.getElementById('sat-area-pill');
  const locationPicker = document.getElementById('location-picker');
  const locationStatus = document.getElementById('location-status');
  const locationChoices = document.getElementById('location-choices');

  const SAT_WORKLET = `
class ResampleTo16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this._ratio = sampleRate / 16000;
    this._buf = [];
    this._target = Math.round(16000 * 0.2);
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    const outLen = Math.floor(ch.length / this._ratio);
    for (let i = 0; i < outLen; i++) {
      const p = i * this._ratio;
      const lo = p | 0, hi = Math.min(lo + 1, ch.length - 1);
      this._buf.push(ch[lo] + (ch[hi] - ch[lo]) * (p - lo));
    }
    while (this._buf.length >= this._target) {
      const f32 = new Float32Array(this._buf.splice(0, this._target));
      this.port.postMessage(f32.buffer, [f32.buffer]);
    }
    return true;
  }
}
registerProcessor('fulloch-resample', ResampleTo16k);
`;

  const workletContexts = new WeakSet();
  const makeMicWorklet = async (context) => {
    if (!workletContexts.has(context)) {
      const url = URL.createObjectURL(new Blob([SAT_WORKLET], { type: 'application/javascript' }));
      try {
        await context.audioWorklet.addModule(url);
        workletContexts.add(context);
      } finally {
        URL.revokeObjectURL(url);
      }
    }
    return new AudioWorkletNode(context, 'fulloch-resample');
  };

  const syncSatBtn = () => {
    // The standalone document viewer reuses this module without the
    // dashboard chrome; its control elements may be absent.
    if (!satBtn) return;
    const active = nativeActive || nativeStarting || (!satPlaybackOnly && !!(satWs || satConnecting));
    satBtn.setAttribute('aria-pressed', String(active));
    satBtn.title = active ? 'Stop voice conversation' : 'Start voice conversation';
  };

  // Drive the character from scheduled audio, not tts_start/tts_end: generation
  // can start before any PCM arrives and end while queued audio is still playing.
  // The second argument tells the consumer whether the server has sent its last
  // chunk (tts_end). A quiet gap before that is a pause, not a finish — report
  // it only after a sustained silence so consumers never mistake synthesis lag
  // for the end of the reading.
  const satReportPlayback = (immediate = false) => {
    const speaking = !!satAudioCtx && satAudioCtx.state === 'running' && satScheduledSources.length > 0;
    if (satPlaybackQuietTimer !== null) {
      lifetime.clearTimeout(satPlaybackQuietTimer);
      satPlaybackQuietTimer = null;
    }
    if (speaking === satSpeaking) return;
    if (speaking) {
      satSpeaking = true;
      onPlaybackChange(true, satStreamEnded);
      return;
    }
    if (!satStreamEnded && !immediate) {
      satPlaybackQuietTimer = lifetime.setTimeout(() => {
        satPlaybackQuietTimer = null;
        const still = !!satAudioCtx && satAudioCtx.state === 'running' && satScheduledSources.length > 0;
        if (!still && satSpeaking) {
          satSpeaking = false;
          onPlaybackChange(false, satStreamEnded);
        }
      }, SAT_PLAYBACK_QUIET_MS);
      return;
    }
    satSpeaking = false;
    onPlaybackChange(false, satStreamEnded);
  };

  const satSchedulePendingPcm = () => {
    if (!satAudioCtx || !satPendingSamples) return;
    const buf = satAudioCtx.createBuffer(1, satPendingSamples, satTtsSr);
    const samples = buf.getChannelData(0);
    let offset = 0;
    for (const pcm of satPendingPcm) {
      samples.set(pcm, offset);
      offset += pcm.length;
    }
    satPendingPcm = [];
    satPendingSamples = 0;
    const src = satAudioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(satAudioCtx.destination);
    const now = satAudioCtx.currentTime;
    const start = Math.max(satPlayAt, now + 0.02);
    src.onended = () => {
      const i = satScheduledSources.indexOf(src);
      if (i !== -1) satScheduledSources.splice(i, 1);
      satReportPlayback();
    };
    satScheduledSources.push(src);
    src.start(start);
    satPlayAt = start + buf.duration;
    satReportPlayback();
  };

  const satScheduleChunk = (f32) => {
    satPendingPcm.push(f32);
    satPendingSamples += f32.length;
    if (satPendingSamples >= Math.ceil(satTtsSr * SAT_PLAYBACK_BATCH_SECONDS)) {
      satSchedulePendingPcm();
    }
  };

  // Barge-in: stop everything already scheduled/playing and reset playback
  // timing so the next turn's audio starts fresh instead of queuing behind
  // the cut-off reply.
  const satCancelPlayback = () => {
    for (const src of satScheduledSources) {
      try { src.stop(); } catch (_) { /* already ended */ }
    }
    satScheduledSources = [];
    satPendingPcm = [];
    satPendingSamples = 0;
    satTtsActive = false;
    satPlayAt = satAudioCtx ? satAudioCtx.currentTime : 0;
    // A cancel is definitive: consumers must hear "not playing" at once.
    satReportPlayback(true);
  };

  const satMuteMicForPlayback = () => {
    if (satMicResumeTimer !== null) {
      lifetime.clearTimeout(satMicResumeTimer);
      satMicResumeTimer = null;
    }
    if (satHalfDuplex) satMicMuted = true;
  };

  const satUnmuteMicAfterPlayback = () => {
    if (!satHalfDuplex) {
      satMicMuted = false;
      return;
    }
    // Wait until all scheduled TTS audio has actually finished playing
    // (satPlayAt is the AudioContext time of the last chunk's end), then
    // unmute. tts_end only means the server finished sending chunks — the
    // browser may still be playing them for several more seconds.
    const delayMs = satAudioCtx ? Math.max(0, satPlayAt - satAudioCtx.currentTime) * 1000 + 100 : 0;
    satMicResumeTimer = lifetime.setTimeout(() => {
      satMicResumeTimer = null;
      satMicMuted = false;
    }, delayMs);
  };

  const satDisconnect = () => {
    connectionGeneration++;
    satConnecting = false;
    resolveConnection?.(false);
    resolveConnection = null;
    satCancelPlayback();
    if (satHeartbeatTimer !== null) { lifetime.clearInterval(satHeartbeatTimer); satHeartbeatTimer = null; }
    if (satWorkletNode) {
      satWorkletNode.port.onmessage = null;
      satWorkletNode.port.close();
      try { satWorkletNode.disconnect(); } catch(_) {}
      satWorkletNode = null;
    }
    if (satMicStream) { satMicStream.getTracks().forEach(t => t.stop()); satMicStream = null; }
    if (satWs) { try { satWs.close(); } catch(_) {} satWs = null; }
    if (satAudioCtx) {
      satAudioCtx.onstatechange = null;
      try { satAudioCtx.close(); } catch(_) {}
      satAudioCtx = null;
    }
    satPlayAt = 0;
    satScheduledSources = [];
    satPendingPcm = [];
    satPendingSamples = 0;
    satTtsActive = false;
    satMicMuted = false;
    learningSession = null;
    learningMic = true;
    if (satMicResumeTimer !== null) { lifetime.clearTimeout(satMicResumeTimer); satMicResumeTimer = null; }
    if (satPlaybackQuietTimer !== null) { lifetime.clearTimeout(satPlaybackQuietTimer); satPlaybackQuietTimer = null; }
    satHalfDuplex = true;
    satPlaybackOnly = false;
    mySatelliteId = null;
    satStreamEnded = false;
    syncSatBtn();
  };

  const satConnect = async (playbackOnly = false, lesson = null) => {
    if (lifetime.destroyed) return false;
    if (nativeStopping || nativeStarting) return false;
    if (nativeActive && playbackOnly) return true;
    if (satConnecting) return false;
    if (satWs) {
      return satWs.readyState === WebSocket.OPEN && !!mySatelliteId;
    }
    satConnecting = true;
    const generation = ++connectionGeneration;
    const current = () => !lifetime.destroyed && generation === connectionGeneration;
    satPlaybackOnly = playbackOnly;
    learningSession = lesson;
    syncSatBtn();
    try {
    if (!playbackOnly) {
      // Safari only reliably unlocks an AudioContext when resume() is called
      // synchronously from the button gesture. Do this before awaiting the mic
      // permission prompt, otherwise iOS can leave audio suspended or routed to
      // its call/earpiece path until a later interaction.
      satAudioCtx = new AudioContext({ latencyHint: 'interactive' });
      satAudioCtx.onstatechange = () => satReportPlayback();
      const resumeAudio = satAudioCtx.resume().catch(() => {});
      try {
        // Pin the mic stream to mono and 16 kHz. Echo cancellation allows
        // hands-free barge-in; disable gain control as VAD runs server-side.
        //
        // No navigator.audioSession manipulation: previous versions let Safari
        // manage the audio session automatically, which correctly routes TTS
        // to the loudspeaker. Explicitly setting 'play-and-record' overrides
        // Safari's DefaultToSpeaker option and routes to the earpiece.
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            sampleRate: 16000,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: false,
          },
          video: false,
        });
        if (!current()) { stream.getTracks().forEach(track => track.stop()); return false; }
        satMicStream = stream;
      } catch (e) {
        if (!current()) return false;
        console.error('Satellite: mic access denied', e);
        if (!lesson) alert('Microphone access denied — check browser permissions.');
        satDisconnect();
        return false;
      }
      await resumeAudio;
      if (!current()) return false;
    } else {
      satAudioCtx = new AudioContext({ latencyHint: 'interactive' });
      satAudioCtx.onstatechange = () => satReportPlayback();
      // Replay is also user-initiated; unlock playback before opening the socket.
      await satAudioCtx.resume().catch(() => {});
      if (!current()) return false;
    }
    satPlayAt = 0;

    if (!playbackOnly) {
      const node = await makeMicWorklet(satAudioCtx);
      if (!current()) {
        node.port.close();
        node.disconnect();
        return false;
      }
      const src = satAudioCtx.createMediaStreamSource(satMicStream);
      satWorkletNode = node;
      src.connect(satWorkletNode);
    }

    // Open WebSocket
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const conversation = `conversation=${playbackOnly ? '0' : '1'}`;
    const area = satHaArea ? `&area=${encodeURIComponent(satHaArea)}` : '';
    // area_name carries the human-readable room name (already resolved client-side
    // from /ha/areas) so the server can show it as a location pill on this
    // satellite's turns — the server only knows the HA area_id otherwise, and
    // resolving it back to a display name isn't worth a second HA round-trip.
    const areaName = satHaArea && satAreaName ? `&area_name=${encodeURIComponent(satAreaName)}` : '';
    const learning = lesson ? `&learning=${encodeURIComponent(lesson)}` : '';
    const url = `${proto}://${location.host}/ws/satellite?${conversation}${area}${areaName}&tab=${tab}${learning}`;
    const ws = new WebSocket(url);
    satWs = ws;
    ws.binaryType = 'arraybuffer';
    let resolveConnected;
    const connected = new Promise(resolve => { resolveConnected = resolveConnection = resolve; });

    ws.onopen = () => {
      if (!current() || satWs !== ws) { ws.close(); resolveConnected(false); return; }
      satHeartbeatTimer = lifetime.setInterval(() => {
        if (satWs === ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'satellite.heartbeat' }));
        }
      }, SAT_HEARTBEAT_MS);
      syncSatBtn();
    };

    ws.onmessage = (e) => {
      if (!current() || satWs !== ws) return;
      if (typeof e.data === 'string') {
        try {
          const msg = JSON.parse(e.data);
          if (msg.type === 'session') {
            mySatelliteId = msg.satellite_id || null;
            satHalfDuplex = msg.half_duplex !== false;
            if (!mySatelliteId || (!playbackOnly && !msg.conversation_mode)) {
              satDisconnect();
              if (!lesson) alert('Voice conversation is unavailable.');
              return;
            }
            if (satWorkletNode) {
              satWorkletNode.port.onmessage = e => {
                if (ws.readyState === WebSocket.OPEN && !satMicMuted && learningMic) ws.send(e.data);
              };
            }
            resolveConnected(true);
          } else if (msg.type === 'audio_policy') {
            satHalfDuplex = msg.half_duplex !== false;
            if (satMicResumeTimer !== null) {
              lifetime.clearTimeout(satMicResumeTimer);
              satMicResumeTimer = null;
            }
            satMicMuted = satHalfDuplex && (satTtsActive || satSpeaking);
            if (satMicMuted && !satTtsActive) satUnmuteMicAfterPlayback();
          } else if (msg.type === 'error') {
            satDisconnect();
            if (!lesson) alert(msg.message || 'Voice connection unavailable.');
          } else if (msg.type === 'tts_start') {
            satTtsSr = msg.sr || 24000;
            satTtsActive = true;
            satStreamEnded = false;
            satPlayAt = satAudioCtx ? Math.max(satPlayAt, satAudioCtx.currentTime) : 0;
            satPendingPcm = [];
            satPendingSamples = 0;
            satMuteMicForPlayback();
          } else if (msg.type === 'tts_end' || msg.type === 'tts_cancel') {
            if (msg.type === 'tts_cancel') {
              satCancelPlayback();
            } else {
              // No more chunks will arrive: from here a quiet tail is a real
              // finish, not a synthesis-lag pause.
              satStreamEnded = true;
              satSchedulePendingPcm();
              satTtsActive = false;
            }
            satUnmuteMicAfterPlayback();
          }
        } catch(_) {}
      } else {
        // Binary Float32 PCM audio chunk from TTS
        if (satTtsActive) satScheduleChunk(new Float32Array(e.data));
      }
    };

    const detachSocket = () => {
      if (satWs === ws) {
        const failedLesson = learningSession;
        satDisconnect();
        if (failedLesson) onLearningDisconnect(failedLesson);
      }
    };
    ws.onerror = (e) => {
      console.error('Satellite WS error', e);
      detachSocket();
    };
    ws.onclose = () => {
      resolveConnected(false);
      // A just-closed replay socket must not tear down its replacement when
      // the user immediately enables Voice mode.
      detachSocket();
    };
    const sessionTimeout = lifetime.setTimeout(() => {
      if (!current()) return;
      satDisconnect();
      if (!playbackOnly && !lesson) alert('Could not connect the voice conversation.');
    }, 15000);
    try {
      return await connected;
    } finally {
      lifetime.clearTimeout(sessionTimeout);
    }
    } catch (error) {
      if (current()) {
        console.warn('Satellite connection failed', error);
        satDisconnect();
      }
      return false;
    } finally {
      if (current()) { satConnecting = false; resolveConnection = null; }
    }
  };

  const syncSatAreaPill = () => {
    if (!satAreaPill) return;
    satAreaPill.textContent = satAreaName || satHaArea || 'Not set';
  };

  const chooseArea = (id, name) => {
    locationPicker.close();
    if (satHaArea === id && satAreaName === name) return;
    satHaArea = id;
    satAreaName = name;
    try { localStorage.setItem(SAT_AREA_KEY, id); } catch { /* Keep the room for this page. */ }
    syncSatAreaPill();
    // The server binds the room at WebSocket connect.
    if (!satPlaybackOnly && satWs) {
      satDisconnect();
      satConnect();
    }
  };

  let areasRequest = null;
  const fetchHaAreas = () => {
    areasRequest ??= fetch('/ha/areas', { signal: lifetime.signal }).then(async response => {
      if (!response.ok) throw new Error(`status ${response.status}`);
      const { available, areas } = await response.json();
      return available && Array.isArray(areas) ? areas : [];
    }).finally(() => { areasRequest = null; });
    return areasRequest;
  };

  const resolveAreaName = areas => {
    satAreaName = areas.find(area => area.id === satHaArea)?.name || '';
    syncSatAreaPill();
  };

  if (satAreaPill) {
    lifetime.listen(satAreaPill, 'click', async () => {
      locationChoices.replaceChildren();
      locationStatus.textContent = 'Loading rooms…';
      locationPicker.showModal();
      let areas = [];
      try {
        areas = await fetchHaAreas();
        resolveAreaName(areas);
        locationStatus.textContent = areas.length ? '' : 'No Home Assistant rooms available.';
      } catch (_) {
        locationStatus.textContent = 'Could not load rooms.';
      }
      if (!locationPicker.open || lifetime.destroyed) return;
      const choices = [...areas, { id: '', name: 'No room' }].map(({ id, name }) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = name;
        if (id === satHaArea) button.setAttribute('aria-current', 'true');
        button.addEventListener('click', () => chooseArea(id, id ? name : ''));
        return button;
      });
      locationChoices.replaceChildren(...choices);
    });
  }

  if (nativeVoice) {
    nativeVoice.onmessage = (event) => {
      let message;
      try { message = JSON.parse(event.data); } catch (_) { return; }
      const state = message.state || '';
      if (state === 'capabilities') {
        nativeSatelliteMode.hidden = message.satellite !== true;
      }
      if (state.startsWith('connected:') && !nativeStopping) {
        mySatelliteId = state.slice('connected:'.length);
        nativeStarting = false;
        nativeActive = true;
        onPlaybackChange(false);
      } else if (state === 'speaking') {
        onPlaybackChange(true);
      } else if (state === 'connected') {
        onPlaybackChange(false);
      } else if (state === 'conversation_failed') {
        stopNative();
        alert('Conversation mode is unavailable.');
      } else if (state === 'stopped') {
        nativeStarting = false;
        nativeActive = false;
        nativeStopping = false;
        mySatelliteId = null;
        onPlaybackChange(false);
      }
      syncSatBtn();
    };
    nativeVoice.postMessage(JSON.stringify({ action: 'capabilities' }));
    lifetime.listen(nativeSatelliteMode, 'click', async () => {
      nativeSatelliteMode.disabled = true;
      try {
        const [areas, remote] = await Promise.all([
          fetchHaAreas().catch(() => []),
          fetch('/status', { signal: lifetime.signal }).then(async response =>
            response.ok && !!(await response.json()).remote_llm).catch(() => false),
        ]);
        if (lifetime.destroyed) return;
        // Native code validates every entry again; keep bridge messages bounded.
        const choices = areas.filter(a =>
          a && typeof a.id === 'string' && a.id.length <= 64 &&
          typeof a.name === 'string' && a.name.length <= 128
        ).slice(0, 1024);
        nativeVoice.postMessage(JSON.stringify({ action: 'satellite_start', remote, areas: choices }));
      } finally {
        nativeSatelliteMode.disabled = false;
      }
    });
  }

  function stopNative() {
    if (nativeStopping) return;
    nativeStopping = true;
    nativeVoice.postMessage(JSON.stringify({ action: 'stop' }));
  }

  const toggleNative = () => {
    if (nativeActive || nativeStarting || nativeStopping) { stopNative(); return; }
    if (satWs || satConnecting) satDisconnect();
    nativeStarting = true;
    syncSatBtn();
    nativeVoice.postMessage(JSON.stringify({
      action: 'start', conversation: true, area: satHaArea, area_name: satAreaName,
    }));
  };

  // The standalone document viewer reuses this module without the dashboard
  // chrome; its voice button may be absent.
  if (satBtn) {
    lifetime.listen(satBtn, 'click', () => {
      if (nativeVoice) { toggleNative(); return; }
      if (satWs || satConnecting) {
        const speakerOnly = satPlaybackOnly;
        satDisconnect();
        if (!speakerOnly) return;
      }
      satConnect();
    });
  }

  syncSatBtn();
  syncSatAreaPill();
  if (satHaArea) fetchHaAreas().then(resolveAreaName).catch(() => {});

  return {
    connect: satConnect,
    connectLearning(session) {
      if (learningSession !== session) satDisconnect();
      return satConnect(false, session);
    },
    disconnectLearning(session) {
      if (learningSession === session) satDisconnect();
    },
    setLearningMic(enabled) {
      if (!learningSession || !mySatelliteId || satWs?.readyState !== WebSocket.OPEN) return false;
      satWs.send(JSON.stringify({ type: 'learn.mic', muted: !enabled }));
      learningMic = enabled;
      satMicStream?.getAudioTracks().forEach(track => { track.enabled = enabled; });
      return true;
    },
    setMicPaused(paused) {
      // Pause browser mic streaming while another capture (the Voice ID
      // wizard) owns the microphone: suspend the audio graph so no samples
      // reach ASR, wakeword debugging, chat or TTS, and pin the tracks off
      // as a second layer. Native (non-browser) satellites cannot be paused
      // from here. Returns whether anything was paused.
      if (nativeVoice) return false;
      const tracks = satMicStream ? satMicStream.getAudioTracks() : [];
      tracks.forEach(track => { track.enabled = !paused; });
      if (satAudioCtx) {
        if (paused) satAudioCtx.suspend().catch(() => {});
        else satAudioCtx.resume().catch(() => {});
      }
      return tracks.length > 0 || !!satAudioCtx;
    },
    // Full teardown of this browser's satellite connection: closes the
    // WebSocket (which carries the profile session token), stops the mic
    // stream and playback. Profile lock/switch calls this so no audio,
    // transcript or identity survives into the next session; reconnecting
    // picks up the new profile cookie.
    disconnect: satDisconnect,
    get connected() { return !!satWs || satConnecting || (nativeVoice && (nativeActive || nativeStarting)); },
    get id() { return mySatelliteId; },
    get chatContext() { return { ha_area: satHaArea || null }; },
    destroy() {
      if (nativeVoice && (nativeActive || nativeStarting)) stopNative();
      if (nativeVoice) nativeVoice.onmessage = null;
      lifetime.destroy(); satDisconnect();
    } };
}
