import { api, escapeHtml as esc } from './browser-utils.js';

const send = (path, body) => api(`/ha/music/${path}`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
});
const label = p => [p.name || p.player, p.room].filter(Boolean).join(' · ');
const options = players => players.map(p => `<option value="${esc(p.id)}">${esc(label(p))}</option>`).join('');
const clock = seconds => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
const minimizedKey = 'fulloch.now_playing_minimized';

const icons = {
  previous: '<path d="M5 5v14m14-14L8 12l11 7z" fill="currentColor"/>',
  skip: '<path d="M19 5v14M5 5l11 7-11 7z" fill="currentColor"/>',
  resume: '<path d="M7 5l12 7-12 7z" fill="currentColor"/>',
  pause: '<path d="M8 5v14m8-14v14" stroke-width="4"/>',
  shuffle: '<path d="M3 6h2c6 0 8 12 14 12h2m-3-3 3 3-3 3M3 18h2c2 0 3.5-1.4 5-3.4M14 9.4C15.5 7.4 17 6 19 6h2m-3-3 3 3-3 3"/>',
  queue: '<path d="M3 6h18M3 12h9M3 18h7m6-6 6 4-6 4z"/>',
  move: '<rect x="3" y="3" width="11" height="18" rx="2"/><circle cx="8.5" cy="14.5" r="2.5"/><path d="M8.5 7h.01M17 12h5m-3-3 3 3-3 3"/>',
  minimize: '<path d="M5 12h14"/>',
  volume: '<path d="M3 9h4l5-4v14l-5-4H3zM16 9a5 5 0 0 1 0 6m3-9a9 9 0 0 1 0 12"/>',
};

export function mediaControlIcon(action) {
  return `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[action]}</svg>`;
}

export async function musicControl(player, action) {
  await send('control', {player, action});
  document.dispatchEvent(new Event('music-changed'));
}

export function renderMusicChoices(data) {
  if (!Array.isArray(data.items) || !data.items.length || !Array.isArray(data.speakers) ||
      !/^[A-Za-z0-9_-]+$/.test(data.token)) return null;
  const card = document.createElement('section');
  card.className = 'artifact music-card';
  card.innerHTML = `<label>${data.choose_speaker ? 'Choose a speaker' : 'Play on'}
    <select aria-label="Music speaker"><option value="">Select speaker</option>${options(data.speakers)}</select></label>
    <div role="status"></div>`;
  const select = card.querySelector('select'), note = card.querySelector('[role=status]');
  select.value = data.selected || '';
  function sync() {
    card.querySelectorAll('button').forEach(button => { button.disabled = select.disabled || !select.value; });
  }
  select.onchange = sync;
  data.items.forEach((item, index) => {
    const row = document.createElement('div');
    row.className = 'music-item';
    const detail = [item.kind, item.artist, item.album, item.favorite && 'Favorite'].filter(Boolean).join(' · ');
    row.innerHTML = `<div class="media-copy"><strong>${esc(item.title)}</strong><span>${esc(detail)}</span></div>`;
    if (item.image) {
      const image = new Image();
      image.alt = '';
      image.loading = 'lazy';
      image.onerror = () => image.remove();
      image.src = `/ha/music/artwork/${data.token}/${index}`;
      row.prepend(image);
    }
    for (const action of data.enqueue ? ['queue'] : data.shuffle || data.choose_speaker ? ['play'] : ['play', 'queue']) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = action === 'play' ? 'primary' : '';
      button.textContent = action === 'play' ? (data.shuffle ? 'Shuffle' : 'Play') : (data.enqueue === 'next' ? 'Play next' : 'Queue');
      button.setAttribute('aria-label', `${button.textContent} ${item.title}`);
      button.onclick = async () => {
        select.disabled = true;
        sync();
        note.textContent = 'Sending…';
        try {
          const result = await send('select', { token: data.token, index, player: select.value, action });
          if (result.choices) card.replaceWith(renderMusicChoices(result.choices));
          else {
            note.textContent = result.message;
            document.dispatchEvent(new Event('music-changed'));
          }
        } catch (error) { note.textContent = error.message; }
        finally { select.disabled = false; sync(); }
      };
      row.append(button);
    }
    card.append(row);
  });
  sync();
  return card;
}

export function createNowPlaying(root, lifetime, sidebarToggle, closeMobileSidebar) {
  root.innerHTML = `<div class="music-bar">
    <div class="music-line">
      <div class="music-info">
        <div class="media-artwork" aria-hidden="true">♫</div>
        <div class="media-copy"><small></small><strong></strong><span></span></div>
        <select aria-label="Active speaker" hidden></select>
      </div>
      <div class="music-controls">
        <button data-action="previous" aria-label="Previous track" title="Previous track">${mediaControlIcon('previous')}</button>
        <button class="primary play-toggle"></button>
        <button data-action="skip" aria-label="Next track" title="Next track">${mediaControlIcon('skip')}</button>
        <button data-action="shuffle" aria-label="Shuffle" title="Shuffle">${mediaControlIcon('shuffle')}</button>
        <button data-action="queue" aria-label="Queue" title="Queue" aria-expanded="false">${mediaControlIcon('queue')}</button>
        <button data-action="move" aria-label="Move playback" title="Move playback" aria-expanded="false">${mediaControlIcon('move')}</button>
      </div>
      <button class="music-minimize" aria-label="Minimize now playing" title="Minimize now playing (playback continues)">${mediaControlIcon('minimize')}</button>
    </div>
    <div class="music-tools">
      <div class="music-progress"><progress aria-label="Playback progress"></progress><small></small></div>
      <label title="Volume">${mediaControlIcon('volume')}<input type="range" aria-label="Volume" min="0" max="100"><output></output></label>
    </div>
    <div class="music-move" hidden><select aria-label="Move playback to"></select>
      <button class="primary" data-action="transfer" disabled>Move</button></div>
    <div class="music-queue" hidden></div>
    <div role="status"></div>
  </div>`;
  const find = selector => root.querySelector(selector);
  const player = find('.music-line select'), move = find('.music-move'), destination = move.querySelector('select');
  const volume = find('input'), note = find('[role=status]'), queue = find('.music-queue');
  const action = key => find(`[data-action="${key}"]`);
  let players = [], current, reading = false, busy = false, revision = 0;
  let minimized = false;
  try { minimized = localStorage.getItem(minimizedKey) === '1'; } catch {}
  function toggle(key, panel, visible) {
    panel.hidden = !visible;
    action(key).setAttribute('aria-expanded', String(visible));
  }
  function syncVisibility() {
    root.hidden = !current || minimized;
    sidebarToggle.hidden = !current || !minimized;
  }
  function setMinimized(value) {
    minimized = value;
    try {
      if (value) localStorage.setItem(minimizedKey, '1');
      else localStorage.removeItem(minimizedKey);
    } catch { /* Keep the in-memory preference if storage is unavailable. */ }
    syncVisibility();
  }
  function update(p) {
    if (!p) { current = null; syncVisibility(); return; }
    const changed = current?.id !== p.id;
    const trackChanged = changed || p.title !== current.title || p.artist !== current.artist || p.album !== current.album;
    if (trackChanged) {
      const art = find('.media-artwork');
      art.textContent = '♫';
      if (/^\/media-artwork\/media_player\.\w+$/.test(p.artwork_url)) {
        const img = new Image();
        img.alt = '';
        img.onerror = () => img.remove();
        img.src = p.artwork_url;
        art.append(img);
      }
      note.textContent = '';
      toggle('queue', queue, false);
    }
    if (changed || JSON.stringify(p.destinations) !== JSON.stringify(current.destinations)) {
      toggle('move', move, false);
      destination.innerHTML = '<option value="">Choose a speaker</option>' + options(p.destinations);
      action('transfer').disabled = true;
    }
    current = p;
    syncVisibility();
    const active = p.state === 'playing';
    find('.media-copy small').textContent = `${active ? 'Now playing' : 'Paused'} · ${label(p)}`;
    find('.media-copy strong').textContent = p.title;
    find('.media-copy span').textContent = [p.artist, p.album].filter(Boolean).join(' · ');
    const primary = find('.play-toggle');
    const playback = active ? 'pause' : 'resume';
    if (primary.dataset.action !== playback) {
      primary.dataset.action = playback;
      primary.title = active ? 'Pause' : 'Resume';
      primary.setAttribute('aria-label', primary.title);
      primary.innerHTML = mediaControlIcon(playback);
    }
    action('shuffle').hidden = typeof p.shuffle !== 'boolean';
    action('shuffle').setAttribute('aria-pressed', String(!!p.shuffle));
    action('queue').hidden = !p.queue;
    if (!p.queue) toggle('queue', queue, false);
    action('move').hidden = !p.destinations.length;
    volume.parentElement.hidden = !Number.isFinite(p.volume);
    if (!volume.matches(':active') && document.activeElement !== volume) {
      volume.value = p.volume;
      find('output').value = `${p.volume}%`;
    }
    const progress = find('progress');
    progress.parentElement.hidden = !(p.duration > 0 && Number.isFinite(p.position));
    if (!progress.parentElement.hidden) {
      const delta = active && p.updated ? Math.max(0, (Date.now() - Date.parse(p.updated)) / 1000) : 0;
      progress.max = p.duration;
      progress.value = Math.min(p.duration, p.position + (delta || 0));
      progress.nextElementSibling.textContent = `${clock(progress.value)} / ${clock(p.duration)}`;
    }
  }
  async function refresh() {
    if (reading || busy || lifetime.destroyed || document.hidden) return;
    reading = true;
    const seq = revision;
    try {
      const result = await api('/ha/music/now', {signal: lifetime.signal});
      if (seq !== revision || lifetime.destroyed) return;
      const next = result.players || [];
      if (options(next) !== options(players)) player.innerHTML = options(next);
      players = next;
      player.hidden = players.length <= 1;
      const selected = players.find(p => p.id === current?.id) || players.find(p => p.state === 'playing') || players[0];
      if (selected) player.value = selected.id;
      update(selected);
    } catch { if (seq === revision) update(null); }
    finally { reading = false; }
  }
  async function run(key) {
    if (busy || !current) return;
    if (key === 'move') return toggle('move', move, move.hidden);
    if (key === 'queue' && !queue.hidden) return toggle('queue', queue, false);
    busy = true;
    revision++;
    root.setAttribute('aria-busy', 'true');
    player.disabled = true;
    note.textContent = '';
    try {
      if (key === 'queue') {
        const q = await api(`/ha/music/queue?player=${encodeURIComponent(current.id)}`);
        queue.textContent = `${q.count} in queue · Current: ${q.current || '—'} · Next: ${q.next || '—'}`;
        toggle('queue', queue, true);
        return;
      }
      const request = { action: key, player: current.id };
      if (key === 'shuffle') request.shuffle = !current.shuffle;
      if (key === 'volume') request.volume = Number(volume.value);
      if (key === 'transfer') request.destination = destination.value;
      await send('control', request);
      if (key === 'transfer') toggle('move', move, false);
    } catch (error) { note.textContent = error.message; }
    finally {
      busy = false;
      player.disabled = false;
      root.removeAttribute('aria-busy');
      if (key !== 'queue') lifetime.setTimeout(refresh, 400);
    }
  }
  lifetime.listen(find('.music-minimize'), 'click', () => {
    setMinimized(true);
    sidebarToggle.focus({ preventScroll: true });
  });
  lifetime.listen(root, 'click', e => {
    const button = e.target.closest('button[data-action]');
    if (button) run(button.dataset.action);
  });
  lifetime.listen(player, 'change', () => update(players.find(p => p.id === player.value)));
  lifetime.listen(destination, 'change', () => { action('transfer').disabled = !destination.value; });
  lifetime.listen(volume, 'input', () => { find('output').value = `${volume.value}%`; });
  lifetime.listen(volume, 'change', () => run('volume'));
  lifetime.listen(document, 'music-changed', refresh);
  lifetime.listen(sidebarToggle, 'click', () => {
    closeMobileSidebar();
    setMinimized(false);
    find('.music-minimize').focus({ preventScroll: true });
    refresh();
  });
  return { refresh };
}
