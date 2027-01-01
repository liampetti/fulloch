/**
 * Shared 16 kHz mono microphone capture.
 *
 * Extracted from profiles.js so the Voice ID wizard (and anything else that
 * records short clips) uses one pipeline: mic → AudioWorklet resampler →
 * collected 16 kHz float frames → 16-bit PCM WAV blob. The browser
 * satellite keeps its own streaming worklet because it pushes frames to the
 * server instead of collecting them.
 */

// Resamples mic audio to 16 kHz mono float frames.
export const RESAMPLE_WORKLET = `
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

/** Wrap 16 kHz mono float samples as a 16-bit PCM WAV blob. */
export function encodeWav(samples, sampleRate = 16000) {
  const bytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + bytes);
  const view = new DataView(buffer);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  str(0, 'RIFF');
  view.setUint32(4, 36 + bytes, true);
  str(8, 'WAVE');
  str(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);          // PCM
  view.setUint16(22, 1, true);          // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  str(36, 'data');
  view.setUint32(40, bytes, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    off += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Open the microphone and collect one clip.
 *
 * @param {object} [opts]
 * @param {function} [opts.onLevel] called with the RMS of each 0.2 s frame
 *   (for the level meter) while recording.
 * @returns {Promise<{stop: function(): Blob, cancel: function(): void}>}
 *   ``stop()`` finishes the clip and returns its WAV blob; ``cancel()``
 *   throws the recording away and releases every track.
 */
export async function createClipRecorder({ onLevel } = {}) {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    const err = new Error('Microphone access needs a secure (HTTPS or localhost) page.');
    err.code = 'insecure';
    throw err;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false },
      video: false,
    });
  } catch (err) {
    err.code = err.name === 'NotAllowedError' ? 'denied'
      : err.name === 'NotFoundError' ? 'no-mic'
        : (err.code || 'failed');
    throw err;
  }

  const ctx = new AudioContext({ sampleRate: 16000 });
  await ctx.resume().catch(() => {});
  const url = URL.createObjectURL(new Blob([RESAMPLE_WORKLET], { type: 'application/javascript' }));
  let node;
  try {
    await ctx.audioWorklet.addModule(url);
    node = new AudioWorkletNode(ctx, 'fulloch-resample');
  } finally {
    URL.revokeObjectURL(url);
  }
  const source = ctx.createMediaStreamSource(stream);
  source.connect(node);

  const chunks = [];
  let closed = false;
  node.port.onmessage = (e) => {
    const frame = new Float32Array(e.data);
    chunks.push(frame);
    if (onLevel) {
      let sum = 0;
      for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
      onLevel(Math.sqrt(sum / Math.max(1, frame.length)));
    }
  };

  const teardown = () => {
    if (closed) return;
    closed = true;
    try { node.port.close(); } catch { /* already closed */ }
    try { source.disconnect(); node.disconnect(); } catch { /* detached */ }
    stream.getTracks().forEach((t) => t.stop());
    ctx.close().catch(() => {});
  };

  return {
    stop() {
      teardown();
      const total = chunks.reduce((n, c) => n + c.length, 0);
      const all = new Float32Array(total);
      let off = 0;
      for (const c of chunks) { all.set(c, off); off += c.length; }
      return encodeWav(all);
    },
    cancel() {
      teardown();
    },
  };
}

/** Human-readable message for a recorder failure; never blocks the profile. */
export function micErrorMessage(err) {
  switch (err?.code || err?.name) {
    case 'NotAllowedError':
    case 'denied':
      return 'Microphone access denied — allow the microphone in your browser settings and try again.';
    case 'NotFoundError':
    case 'no-mic':
      return 'No microphone found on this device.';
    case 'insecure':
      return 'Microphone access needs a secure (HTTPS or localhost) page.';
    case 'NotReadableError':
      return 'The microphone is busy — close other apps or tabs using it and try again.';
    default:
      return err?.message || 'Could not start the microphone.';
  }
}
