import { createLifetime } from './browser-lifetime.js';

async function request(url, options) {
  const response = await fetch(url, { cache: 'no-store', ...options });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Please try again.');
  }
  return response.json();
}

export function createChatSidebar({ openView, navigate, loadTranscript, focusComposer, focusTranscript, syncExclusive }) {
  const lifetime = createLifetime();
  const $ = id => document.getElementById(id);
  const sidebar = $('sidebar');
  const workspace = $('workspace');
  const scrim = $('sidebar-scrim');
  const toggle = $('menu-toggle');
  const collapse = $('sidebar-collapse');
  const newChat = $('new-chat');
  const sidebarStatus = $('sidebar-status');
  const narrow = matchMedia('(max-width: 700px)');
  const searchToggle = $('search-toggle');
  const searchPanel = $('history-search-panel');
  const searchInput = $('history-search');
  let mobileOpen = false;
  let desktopOpen = true;
  let activeId = null;
  let changing = false;
  let locked = false;
  let query = '';

  function syncSidebar() {
    const open = narrow.matches ? mobileOpen : desktopOpen;
    const drawerOpen = narrow.matches && open;
    sidebar.classList.toggle('open', open);
    sidebar.inert = !open;
    scrim.classList.toggle('open', drawerOpen);
    workspace.inert = drawerOpen;
    toggle.setAttribute('aria-expanded', String(open));
  }

  function closeMobile() {
    closeSearch();
    mobileOpen = false;
    syncSidebar();
  }

  function dismissSidebar() {
    if (narrow.matches) closeMobile();
    else {
      closeSearch();
      desktopOpen = false;
      syncSidebar();
    }
    toggle.focus();
  }

  function closeSearch() {
    if (searchPanel.hidden) return;
    searchPanel.hidden = true;
    searchToggle.setAttribute('aria-expanded', 'false');
    searchInput.value = '';
    query = '';
    results.reset();
  }

  function setSelection(id) {
    activeId = id;
    for (const row of sidebar.querySelectorAll('[data-conversation]')) {
      const selected = row.dataset.conversation === id;
      row.classList.toggle('active', selected);
      const button = row.querySelector('.history-button');
      if (selected) button.setAttribute('aria-current', 'true');
      else button.removeAttribute('aria-current');
    }
  }

  async function changeConversation(url, options, status, errorLabel, focus) {
    if (changing || locked) return;
    changing = true;
    newChat.disabled = true;
    status.textContent = '';
    try {
      const change = await request(url, { ...options, signal: lifetime.signal });
      if (lifetime.destroyed) return;
      refresh();
      if (change.revision !== undefined) await loadTranscript(change.revision);
      await syncExclusive();
      if (lifetime.destroyed) return;
      if (focus && change.revision !== undefined) {
        closeMobile();
        openView('chat');
        focus();
      }
    } catch (error) {
      if (!lifetime.destroyed) status.textContent = `${errorLabel}: ${error.message}`;
    } finally {
      changing = false;
      newChat.disabled = locked;
    }
  }

  function makeRow(item, status, search) {
    const row = document.createElement('div');
    row.className = 'history-entry';
    row.dataset.conversation = item.id;
    const title = item.title || 'Conversation';
    const url = `/conversations/${encodeURIComponent(item.id)}`;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'history-button';
    button.title = title;
    button.setAttribute('aria-label', `Open ${title}`);
    const label = document.createElement('strong');
    label.textContent = title;
    if (item.learning) {
      const icon = document.createElement('span');
      icon.className = 'history-learn-icon';
      icon.innerHTML = '<svg aria-hidden="true"><use href="#i-learn"/></svg>';
      label.prepend(icon);
      button.setAttribute('aria-label', `Open language practice: ${title}`);
    }
    const date = document.createElement('small');
    date.textContent = new Date((item.last_query_at ?? item.created_at) * 1000)
      .toLocaleDateString([], { dateStyle: 'medium' });
    button.append(label, date);
    button.addEventListener('click', () => {
      changeConversation(`${url}/load`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ current: 'archive' }),
      }, status, 'Could not open chat', focusTranscript);
    });
    row.append(button);
    if (!search) {
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'history-delete';
      remove.title = 'Delete conversation';
      remove.setAttribute('aria-label', `Delete ${title}`);
      remove.innerHTML = '<svg aria-hidden="true"><use href="#i-trash"/></svg>';
      remove.addEventListener('click', () => {
        if (changing || !window.confirm(`Delete “${title}”?`)) return;
        historyList.focus({ preventScroll: true });
        changeConversation(url, { method: 'DELETE' }, status, 'Could not delete chat', focusComposer);
      });
      row.append(remove);
    }
    return row;
  }

  function paginate(list, rows, status, search = false) {
    const more = list.querySelector('.history-more');
    let generation = 0;
    let offset = 0;
    let loading = false;
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) load();
    }, { root: list, rootMargin: '0px 0px 40px 0px' });
    lifetime.signal.addEventListener('abort', () => observer.disconnect(), { once: true });

    async function load() {
      if (loading || offset === null || lifetime.destroyed) return;
      const version = generation;
      loading = true;
      observer.unobserve(more);
      more.hidden = true;
      status.textContent = 'Loading…';
      try {
        const data = search
          ? await request('/conversations/search', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query, offset }), signal: lifetime.signal,
          })
          : await request(`/conversations?offset=${offset}`, { signal: lifetime.signal });
        if (version !== generation || lifetime.destroyed) return;
        rows.append(...data.conversations.map(item => makeRow(item, search ? status : sidebarStatus, search)));
        setSelection(activeId);
        offset = data.next_offset;
        status.textContent = rows.childElementCount ? '' : search ? 'No matching conversations.' : 'No conversations yet.';
        more.textContent = 'Load more';
        more.hidden = offset === null;
        if (!more.hidden) observer.observe(more);
      } catch (error) {
        if (version !== generation || lifetime.destroyed) return;
        status.textContent = `Could not ${search ? 'search' : 'load'} conversations.`;
        more.textContent = 'Retry';
        more.hidden = false;
      } finally {
        if (version === generation) loading = false;
      }
    }

    lifetime.listen(more, 'click', load);
    return {
      load,
      reset() {
        generation++;
        loading = false;
        offset = 0;
        observer.unobserve(more);
        more.hidden = true;
        list.scrollTop = 0;
        rows.replaceChildren();
        status.textContent = '';
        if (search) list.hidden = !query;
      },
    };
  }

  const historyList = $('history-list');
  const historyStatus = $('history-status');
  const recent = paginate(historyList, $('history-rows'), historyStatus);
  const results = paginate($('history-search-results'), $('history-search-rows'), $('history-search-status'), true);

  function refresh() {
    recent.reset();
    recent.load();
    if (query) {
      results.reset();
      results.load();
    }
  }

  lifetime.listen(toggle, 'click', () => {
    if (narrow.matches) mobileOpen = true;
    else desktopOpen = true;
    syncSidebar();
    collapse.focus();
  });
  lifetime.listen(collapse, 'click', dismissSidebar);
  lifetime.listen(scrim, 'click', dismissSidebar);
  lifetime.listen(narrow, 'change', closeMobile);
  lifetime.listen(newChat, 'click', () => changeConversation('/conversations/new',
    { method: 'POST' }, sidebarStatus, 'Could not start a new chat', focusComposer));
  for (const button of sidebar.querySelectorAll('[data-view]')) {
    lifetime.listen(button, 'click', async () => {
      closeMobile();
      try {
        await navigate(button.dataset.view);
      } catch (error) {
        sidebarStatus.textContent = error.message;
        return;
      }
      if (narrow.matches) {
        if (button.dataset.view === 'chat') focusTranscript();
        else toggle.focus();
      }
    });
  }
  lifetime.listen($('native-satellite-mode'), 'click', () => {
    if (narrow.matches) dismissSidebar();
  });
  lifetime.listen(searchToggle, 'click', () => {
    if (searchPanel.hidden) {
      searchPanel.hidden = false;
      searchToggle.setAttribute('aria-expanded', 'true');
      searchInput.focus();
    } else {
      closeSearch();
    }
  });
  lifetime.listen($('history-search-form'), 'submit', event => {
    event.preventDefault();
    query = searchInput.value.trim();
    results.reset();
    if (query) results.load();
  });
  lifetime.listen(searchInput, 'input', () => {
    query = '';
    results.reset();
  });
  for (const type of ['click', 'focusin']) {
    lifetime.listen(document, type, event => {
      if (!searchPanel.contains(event.target) && !searchToggle.contains(event.target)) closeSearch();
    });
  }
  lifetime.listen(document, 'keydown', event => {
    if (event.key !== 'Escape' || document.querySelector('dialog[open]')) return;
    if (!searchPanel.hidden) {
      event.preventDefault();
      closeSearch();
      searchToggle.focus();
    } else if (mobileOpen) {
      dismissSidebar();
    }
  });
  syncSidebar();

  return {
    refresh, setSelection, closeMobile, destroy: lifetime.destroy,
    setLocked(value) {
      locked = value;
      newChat.disabled = value || changing;
      historyList.inert = value;
      searchToggle.disabled = value;
      if (value) closeSearch();
    },
  };
}
