const $ = id => document.getElementById(id);

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function image(sticker, size) {
  const img = element('img');
  img.width = img.height = size;
  img.alt = '';
  img.src = sticker.asset || `/static/stickers/${sticker.id}.webp`;
  return img;
}

function stickerPreview(item, size) {
  const img = image(item, size);
  if (!item.earned) img.className = 'sticker-silhouette';
  return img;
}

function progress(item) {
  const body = element('div');
  body.append(element('strong', item.earned ? item.name : 'Mystery sticker'), element('small', item.requirement));
  if (item.earned) {
    const date = new Date(item.earned * 1000).toLocaleDateString();
    body.append(element('small', `Earned ${date}`, 'sticker-earned'));
  } else {
    const line = element('div', '', 'sticker-meter');
    const bar = element('progress');
    bar.setAttribute('aria-label', item.requirement);
    bar.max = item.target;
    bar.value = item.current;
    line.append(bar, element('span', `${item.current} / ${item.target}`));
    body.append(line);
  }
  return body;
}

export function createStickerBook({ post, sync }) {
  const dialog = $('sticker-book');
  const target = $('sticker-target');
  const detail = $('sticker-detail');
  const groups = $('sticker-groups');
  const notice = $('sticker-notice');
  const open = $('sticker-open');
  let lesson;
  let book;
  let request = 0;
  let selected;
  let summary;
  let celebrated = 0;
  let timeout;

  function select(item) {
    selected = item.id;
    for (const tile of groups.querySelectorAll('button')) {
      tile.setAttribute('aria-pressed', String(tile.dataset.id === item.id));
    }
    detail.replaceChildren(stickerPreview(item, 80), progress(item));
    if (item.earned) return;
    const pinned = book.pinned === item.id;
    const button = element('button', pinned ? 'Use auto goal' : 'Set as goal', 'satellite-action quiet');
    button.onclick = async () => {
      button.disabled = true;
      const language = target.value;
      try {
        await post('/learn/goal', { target: language, sticker: pinned ? null : item.id });
        sync();
        if (language === target.value && dialog.open && button.isConnected) {
          book.pinned = pinned ? null : item.id;
          select(item);
          detail.querySelector('button')?.focus();
        }
      } catch (error) {
        if (button.isConnected) {
          button.disabled = false;
          detail.append(element('small', error.message));
        }
      }
    };
    detail.append(button);
  }

  function draw() {
    const { count, total, rank, items, pinned } = book;
    const language = target.selectedOptions[0]?.text ?? target.value;
    $('sticker-count').textContent = `${rank} · ${count} / ${total}`;
    const focused = document.activeElement?.dataset.id;
    const fragment = document.createDocumentFragment();
    let group, grid;
    for (const [index, item] of items.entries()) {
      if (group !== item.group) {
        group = item.group;
        grid = element('div', '', 'sticker-grid');
        fragment.append(element('h3', group), grid);
      }
      const tile = element('button', '', item.earned ? 'earned' : 'locked');
      tile.dataset.id = item.id;
      tile.setAttribute('aria-label', item.earned ? `${item.name}, earned in ${language}` : `Locked sticker ${index + 1}`);
      tile.append(stickerPreview(item, 86));
      if (item.earned) tile.append(element('span', item.name), element('small', language));
      tile.onclick = () => select(item);
      grid.append(tile);
    }
    groups.replaceChildren(fragment);
    select(items.find(s => s.id === (selected || pinned)) || items[0]);
    if (focused) groups.querySelector(`[data-id="${focused}"]`)?.focus({ preventScroll: true });
  }

  async function load(reset = true) {
    const current = ++request;
    if (reset) {
      selected = null;
      $('sticker-count').textContent = '';
      detail.textContent = 'Loading stickers…';
      groups.replaceChildren();
      groups.scrollTop = 0;
    }
    try {
      const response = await fetch(`/learn/stickers?target=${target.value}`);
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (current !== request || !dialog.open) return;
      book = data;
      draw();
    } catch {
      if (current === request) detail.textContent = 'Could not load stickers. Reopen the book to try again.';
    }
  }

  function show(language) {
    target.value = language;
    dialog.showModal();
    load();
  }

  open.onclick = () => show(lesson.settings.target);
  $('sticker-browse').onclick = () => show($('learn-form').elements.target.value || 'en');
  $('sticker-close').onclick = () => dialog.close();
  target.onchange = () => load();

  function celebrate(awards) {
    clearTimeout(timeout);
    const chat = $('chat');
    const atEnd = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 40;
    const art = element('div', '', 'sticker-stack');
    for (const item of awards.slice(0, 3)) art.append(image(item, 52));
    const copy = element('div');
    copy.append(element('strong', `Earned: ${awards.map(s => s.name).join(' · ')}`),
      element('small', [...new Set(awards.map(s => s.reason))].join(' · ')));
    notice.replaceChildren(art, copy);
    if (atEnd) chat.scrollTop = chat.scrollHeight;
    timeout = setTimeout(() => notice.replaceChildren(), 6000);
  }

  function update(state, available, language) {
    if (!available && dialog.open) dialog.close();
    const data = available && state?.stickers;
    const changed = lesson?.session !== state?.session;
    if (changed || !data) {
      clearTimeout(timeout);
      notice.replaceChildren();
      celebrated = 0;
    }
    const refresh = dialog.open && data && state.settings.target === target.value &&
      state.turn_number !== lesson?.turn_number;
    lesson = state;
    $('sticker-progress').hidden = $('sticker-rank').hidden = !data;
    $('sticker-suggestion').hidden = !data?.suggested;
    if (!data) {
      summary = null;
      return;
    }
    if (refresh) load(false);
    if (state.session && state.unlocks?.length > celebrated) {
      celebrate(state.unlocks.slice(celebrated));
      celebrated = state.unlocks.length;
    }
    const key = JSON.stringify([language, data]);
    if (key === summary) return;
    summary = key;
    $('sticker-rank').textContent = data.rank;
    if (data.suggested) {
      $('sticker-suggestion').textContent = `Ready for a new challenge? Try ${data.suggested} in your next lesson.`;
    }
    const goal = $('sticker-goal');
    if (data.goal) goal.replaceChildren(stickerPreview(data.goal, 52), progress(data.goal));
    else goal.textContent = 'Collection complete!';
    $('sticker-recent').replaceChildren(...data.recent.map(item => {
      const img = image(item, 40);
      img.title = img.alt = item.name;
      return img;
    }));
    open.textContent = `${language} stickers · ${data.count} / ${data.total}`;
  }

  return { update, destroy() { clearTimeout(timeout); dialog.close(); } };
}
