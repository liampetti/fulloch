import { api, escapeHtml as esc } from './browser-utils.js';

/**
 * Profile creation, PIN login, and profile menu UI.
 *
 * Manages:
 * - Creating profiles (name + 6-digit PIN), operator-only
 * - PIN login for profile access
 * - Profile switching and locking
 *
 * The Voice ID wizard lives in ``voice-id.js`` and is composed in index.js
 * (it needs the satellite's mic-pause hook); this module only opens it from
 * the profile menu. All requests go through the shared ``api()`` helper,
 * which surfaces the server's ``detail`` message and HTTP status; the global
 * fetch wrapper only redirects on 401, and these endpoints must never 401 a
 * signed-in operator.
 */

export function createProfiles({ onProfileChange, voiceWizard } = {}) {
  let currentProfile = null;
  let isOperator = false;

  /**
   * Show profile creation form (operator session required server-side).
   */
  function showCreateProfile(container) {
    const form = document.createElement('div');
    form.className = 'profile-form';
    form.innerHTML = `
      <h3>Create profile</h3>
      <label for="profile-name">Name</label>
      <input id="profile-name" type="text" maxlength="50" autocomplete="off" required>

      <label for="profile-pin">PIN (6 digits)</label>
      <input id="profile-pin" type="password" inputmode="numeric" pattern="[0-9]{6}" maxlength="6" required>

      <label for="profile-pin2">Confirm PIN</label>
      <input id="profile-pin2" type="password" inputmode="numeric" pattern="[0-9]{6}" maxlength="6" required>

      <details>
        <summary>Use existing data (optional)</summary>
        <label for="profile-vault">Vault path</label>
        <input id="profile-vault" type="text" placeholder="/path/to/vault" autocomplete="off">
        <button id="profile-vault-check" type="button">Check directory</button>
        <p id="profile-vault-status" role="status"></p>
      </details>
      
      <button id="profile-create" class="primary">Create profile</button>
      <p id="profile-error" class="error" hidden></p>
    `;
    container.innerHTML = '';
    container.appendChild(form);

    const vaultInput = form.querySelector('#profile-vault');
    const vaultStatus = form.querySelector('#profile-vault-status');
    form.querySelector('#profile-vault-check').addEventListener('click', async () => {
      vaultStatus.textContent = 'Checking…';
      vaultStatus.className = '';
      try {
        const result = await api('/profiles/vault/check', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: vaultInput.value.trim() }),
        });
        if (result.ok && result.writable) {
          vaultStatus.textContent = result.exists
            ? `Ready: ${result.path} (read/write)`
            : `Ready: ${result.path} (will be created)`;
        } else {
          vaultStatus.textContent = result.error || 'Not usable';
          vaultStatus.className = 'error-text';
        }
      } catch (err) {
        vaultStatus.textContent = err.message || 'Check failed';
        vaultStatus.className = 'error-text';
      }
    });

    form.querySelector('#profile-create').addEventListener('click', async () => {
      const name = form.querySelector('#profile-name').value.trim();
      const pin = form.querySelector('#profile-pin').value;
      const pin2 = form.querySelector('#profile-pin2').value;
      const vault = form.querySelector('#profile-vault').value.trim();

      const error = form.querySelector('#profile-error');
      error.hidden = true;

      if (!name) { error.textContent = 'Name is required'; error.hidden = false; return; }
      if (!/^\d{6}$/.test(pin)) { error.textContent = 'PIN must be exactly 6 digits'; error.hidden = false; return; }
      if (pin !== pin2) { error.textContent = 'PINs do not match'; error.hidden = false; return; }

      try {
        await api('/profiles', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, pin, vault_path: vault || null }),
        });
        showProfileMenu(container);
      } catch (err) {
        error.textContent = err.message || 'Failed to create profile';
        error.hidden = false;
      }
    });
  }

  /**
   * Show PIN login screen.
   */
  async function showLogin(container) {
    let profiles = [];
    try {
      const data = await api('/profiles');
      profiles = (data.profiles || []).filter((p) => p.enabled !== false);
    } catch (err) {
      container.innerHTML = `<p class="error">Could not load profiles: ${esc(err.message)}</p>`;
      return;
    }

    if (!profiles.length) {
      container.innerHTML = '<p>No profiles yet. Create one first.</p>';
      const btn = document.createElement('button');
      btn.className = 'primary';
      btn.textContent = 'Create profile';
      btn.addEventListener('click', () => showCreateProfile(container));
      container.appendChild(btn);
      return;
    }

    const form = document.createElement('div');
    form.className = 'profile-login';
    form.innerHTML = `
      <h3>Select profile</h3>
      <label for="profile-select">Who's speaking?</label>
      <select id="profile-select">
        ${profiles.map((p) => `<option value="${esc(p.user_id)}">${esc(p.name)}</option>`).join('')}
      </select>

      <label for="profile-pin-login">PIN</label>
      <input id="profile-pin-login" type="password" inputmode="numeric" pattern="[0-9]{6}" maxlength="6" required autofocus>

      <button id="profile-login" class="primary">Unlock</button>
      ${isOperator ? '<button id="profile-manage-login">Manage profiles &amp; vaults</button>' : ''}
      <p id="profile-login-error" class="error" hidden></p>
    `;
    container.innerHTML = '';
    container.appendChild(form);

    if (isOperator) {
      form.querySelector('#profile-manage-login').addEventListener('click', () => {
        showVaultManagement(container);
      });
    }

    const submit = async () => {
      const userId = form.querySelector('#profile-select').value;
      const pin = form.querySelector('#profile-pin-login').value;
      const error = form.querySelector('#profile-login-error');
      error.hidden = true;
      if (!/^\d{6}$/.test(pin)) { error.textContent = 'PIN must be exactly 6 digits'; error.hidden = false; return; }
      try {
        const data = await api('/auth/profile', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ user_id: userId, pin }),
        });
        currentProfile = { user_id: data.user_id, name: data.name };
        if (onProfileChange) onProfileChange(currentProfile);
        showProfileMenu(container);
      } catch (err) {
        error.textContent = err.status === 401 ? 'Invalid PIN' : (err.message || 'Login failed');
        error.hidden = false;
      }
    };

    form.querySelector('#profile-login').addEventListener('click', submit);
    form.querySelector('#profile-pin-login').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') submit();
    });
  }

  /**
   * Show the profile menu (voice ID, lock, switch, create).
   */
  function showProfileMenu(container) {
    if (!currentProfile) {
      showLogin(container);
      return;
    }

    const menu = document.createElement('div');
    menu.className = 'profile-menu';
    const operatorSection = isOperator
      ? '<button id="profile-manage">Manage profiles &amp; vaults</button>'
      : '';
    menu.innerHTML = `
      <h3>${esc(currentProfile.name)}</h3>

      <button id="profile-voice">Set up voice ID</button>
      <label class="profile-consent" for="profile-shared-mic">
        <input id="profile-shared-mic" type="checkbox"${currentProfile.allow_shared_mic ? ' checked' : ''}>
        <span>Allow Voice ID on shared microphones</span>
      </label>
      <p class="profile-consent-hint">When a satellite is set to recognise speakers and
         this browser is locked, your enrolled voice can still match you to your profile.
         Turn this off to be excluded from matching right away.</p>
      <button id="profile-change-pin">Change PIN</button>
      <button id="profile-lock">Lock</button>
      <button id="profile-switch">Switch profile</button>
      ${operatorSection}
    `;
    container.innerHTML = '';
    container.appendChild(menu);

    if (isOperator) {
      menu.querySelector('#profile-manage').addEventListener('click', () => {
        showVaultManagement(container);
      });
    }

    // Shared-mic Voice ID consent (Phase 5). The toggle is the person's own
    // privacy switch: granting lets an opted-in shared satellite match their
    // enrolled voice when this browser is locked; revoking excludes them from
    // matching on the very next turn. The server is the authority, so the
    // switch position is re-synced from a fresh /me (a minimal login payload
    // must not show the wrong state).
    const sharedMicToggle = menu.querySelector('#profile-shared-mic');
    const consentHint = menu.querySelector('.profile-consent-hint');
    sharedMicToggle.addEventListener('change', async () => {
      const enabled = sharedMicToggle.checked;
      sharedMicToggle.disabled = true;
      try {
        await api(`/profiles/${encodeURIComponent(currentProfile.user_id)}/shared-mic-consent`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled }),
        });
        currentProfile.allow_shared_mic = enabled;
        consentHint.textContent = enabled
          ? 'Your voice can match you on satellites that recognise speakers.'
          : 'You are excluded from shared-microphone matching.';
      } catch (err) {
        // Server refused: put the switch back and explain.
        sharedMicToggle.checked = !enabled;
        consentHint.textContent = err.message || 'Could not update this setting.';
      } finally {
        sharedMicToggle.disabled = false;
      }
    });
    api('/me').then((data) => {
      const profile = data && data.profile;
      if (profile && currentProfile && profile.user_id === currentProfile.user_id) {
        currentProfile = profile;
        sharedMicToggle.checked = !!profile.allow_shared_mic;
      }
    }).catch(() => { /* keep the rendered state */ });

    menu.querySelector('#profile-voice').addEventListener('click', async () => {
      if (!voiceWizard) return;
      // The wizard renders into the panel; a back button returns to the menu.
      voiceWizard.open(container);
      const back = document.createElement('button');
      back.textContent = '← Back to profile';
      back.addEventListener('click', () => {
        voiceWizard.close();
        showProfileMenu(container);
      });
      menu.parentNode.insertBefore(back, menu);
    });

    menu.querySelector('#profile-change-pin').addEventListener('click', () => {
      showChangePin(container, currentProfile.user_id);
    });

    menu.querySelector('#profile-lock').addEventListener('click', async () => {
      if (voiceWizard) voiceWizard.close();
      try {
        await api('/auth/lock', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      } catch { /* locking locally anyway */ }
      currentProfile = null;
      if (onProfileChange) onProfileChange(null);
      showLogin(container);
    });

    menu.querySelector('#profile-switch').addEventListener('click', async () => {
      if (voiceWizard) voiceWizard.close();
      try {
        // Lock the outgoing session first: revoking it server-side (and
        // ending any Learn reservation through the same hook Lock uses) is
        // what makes switching safe on a shared browser — the next sign-in
        // must not inherit the old person's cookie or lesson.
        await api('/auth/lock', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      } catch { /* locking locally anyway */ }
      currentProfile = null;
      if (onProfileChange) onProfileChange(null);
      showLogin(container);
    });
  }

  /** Change PIN: current PIN + new PIN, twice. */
  function showChangePin(container, userId) {
    const form = document.createElement('div');
    form.className = 'profile-form';
    form.innerHTML = `
      <h3>Change PIN</h3>
      <label for="pin-current">Current PIN</label>
      <input id="pin-current" type="password" inputmode="numeric" pattern="[0-9]{6}" maxlength="6" required>

      <label for="pin-new">New PIN (6 digits)</label>
      <input id="pin-new" type="password" inputmode="numeric" pattern="[0-9]{6}" maxlength="6" required>

      <label for="pin-new2">Confirm new PIN</label>
      <input id="pin-new2" type="password" inputmode="numeric" pattern="[0-9]{6}" maxlength="6" required>

      <button id="pin-save" class="primary">Save</button>
      <p id="pin-error" class="error" hidden></p>
    `;
    container.innerHTML = '';
    container.appendChild(form);

    form.querySelector('#pin-save').addEventListener('click', async () => {
      const current = form.querySelector('#pin-current').value;
      const next = form.querySelector('#pin-new').value;
      const next2 = form.querySelector('#pin-new2').value;
      const error = form.querySelector('#pin-error');
      error.hidden = true;
      if (!/^\d{6}$/.test(current) || !/^\d{6}$/.test(next)) {
        error.textContent = 'PINs must be exactly 6 digits';
        error.hidden = false;
        return;
      }
      if (next !== next2) { error.textContent = 'New PINs do not match'; error.hidden = false; return; }
      try {
        await api(`/profiles/${encodeURIComponent(userId)}/pin`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ current_pin: current, new_pin: next }),
        });
        // The revision bump signed this session out; re-login.
        currentProfile = null;
        if (onProfileChange) onProfileChange(null);
        showLogin(container);
      } catch (err) {
        error.textContent = err.message || 'Could not change PIN';
        error.hidden = false;
      }
    });
  }

  /**
   * Operator-only vault management: list profiles with their bound vaults
   * and rebind (or unbind) a vault directory. Bound directories must pass
   * the same traversal/link/overlap checks as at creation time.
   */
  async function showVaultManagement(container) {
    let data;
    try {
      data = await api('/profiles/manage');
    } catch (err) {
      container.innerHTML = `<p class="error">Could not load profiles: ${esc(err.message)}</p>`;
      return;
    }
    const profiles = data.profiles || [];

    const form = document.createElement('div');
    form.className = 'profile-form';
    form.innerHTML = `
      <h3>People</h3>
      <p>Bind each person to their own directory. Rebinding signs that person
         out; their next request uses the new vault. Calendar and todo entity
         overrides are optional — leave them empty to use the shared household
         entities.</p>
      <div id="vault-list"></div>
      <p id="vault-msg" role="status"></p>
    `;
    container.innerHTML = '';
    container.appendChild(form);

    const list = form.querySelector('#vault-list');
    const msg = form.querySelector('#vault-msg');

    for (const p of profiles) {
      const row = document.createElement('div');
      row.className = 'vault-row';
      row.innerHTML = `
        <div class="vault-row-head">
          <strong>${esc(p.name)}</strong>
          <span class="vault-current">${esc(p.vault_path || 'no vault bound')}</span>
        </div>
        <label for="vault-input-${esc(p.user_id)}">New vault path</label>
        <input id="vault-input-${esc(p.user_id)}" type="text" placeholder="/path/to/vault" autocomplete="off" value="${esc(p.vault_path || '')}">
        <div class="vault-row-actions">
          <button type="button" data-act="check">Check</button>
          <button type="button" data-act="bind" class="primary">Bind</button>
          <button type="button" data-act="unbind">Unbind</button>
        </div>
        <label for="cal-input-${esc(p.user_id)}">Calendar entity</label>
        <input id="cal-input-${esc(p.user_id)}" data-field="calendar_entity" type="text" placeholder="e.g. calendar.alice (empty = shared)" autocomplete="off" value="${esc(p.calendar_entity || '')}">
        <label for="todo-input-${esc(p.user_id)}">Todo entity</label>
        <input id="todo-input-${esc(p.user_id)}" data-field="todo_entity" type="text" placeholder="e.g. todo.shopping_list (empty = shared)" autocomplete="off" value="${esc(p.todo_entity || '')}">
        <div class="vault-row-actions">
          <button type="button" data-act="save-entities">Save entities</button>
        </div>
        <p class="vault-row-status" role="status"></p>
      `;
      list.appendChild(row);

      const input = row.querySelector('input');
      const status = row.querySelector('.vault-row-status');

      const check = async () => {
        status.textContent = 'Checking…';
        status.className = 'vault-row-status';
        try {
          const result = await api('/profiles/vault/check', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path: input.value.trim() }),
          });
          if (result.ok && result.writable) {
            status.textContent = result.exists
              ? `Ready: ${result.path} (read/write)`
              : `Ready: ${result.path} (will be created)`;
          } else {
            status.textContent = result.error || 'Not usable';
            status.className = 'vault-row-status error-text';
          }
        } catch (err) {
          status.textContent = err.message || 'Check failed';
          status.className = 'vault-row-status error-text';
        }
      };

      row.querySelector('[data-act="check"]').addEventListener('click', check);

      row.querySelector('[data-act="bind"]').addEventListener('click', async () => {
        status.textContent = 'Binding…';
        status.className = 'vault-row-status';
        try {
          const result = await api(`/profiles/${encodeURIComponent(p.user_id)}/vault`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path: input.value.trim() }),
          });
          row.querySelector('.vault-current').textContent = result.vault || 'no vault bound';
          status.textContent = 'Vault bound.';
          msg.textContent = `${p.name} was signed out — the next request uses the new vault.`;
        } catch (err) {
          status.textContent = err.message || 'Binding failed';
          status.className = 'vault-row-status error-text';
        }
      });

      row.querySelector('[data-act="unbind"]').addEventListener('click', async () => {
        if (!window.confirm(`Unbind ${p.name}'s vault? Their facts and notes stay where they are; nothing is deleted.`)) return;
        try {
          await api(`/profiles/${encodeURIComponent(p.user_id)}/vault`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path: '' }),
          });
          row.querySelector('.vault-current').textContent = 'no vault bound';
          status.textContent = 'Vault unbound.';
        } catch (err) {
          status.textContent = err.message || 'Unbinding failed';
          status.className = 'vault-row-status error-text';
        }
      });

      row.querySelector('[data-act="save-entities"]').addEventListener('click', async () => {
        const cal = row.querySelector('[data-field="calendar_entity"]');
        const todo = row.querySelector('[data-field="todo_entity"]');
        status.textContent = 'Saving…';
        status.className = 'vault-row-status';
        try {
          await api(`/profiles/${encodeURIComponent(p.user_id)}/entity-overrides`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              calendar_entity: cal.value.trim(),
              todo_entity: todo.value.trim(),
            }),
          });
          cal.value = cal.value.trim();
          todo.value = todo.value.trim();
          status.textContent = 'Entities saved.';
        } catch (err) {
          status.textContent = err.message || 'Saving entities failed';
          status.className = 'vault-row-status error-text';
        }
      });
    }

    const back = document.createElement('button');
    back.textContent = '← Back to profile';
    back.addEventListener('click', () => showProfileMenu(container));
    container.insertBefore(back, container.firstChild);
  }

  /**
   * Load the current profile session (null when nobody is signed in).
   * Returns the /me payload: { household, profile, operator }.
   */
  async function loadCurrentProfile() {
    try {
      const data = await api('/me');
      currentProfile = data.profile || null;
      isOperator = !!data.operator;
      return data;
    } catch {
      currentProfile = null;
      isOperator = false;
      return { household: false, profile: null, operator: false };
    }
  }

  return {
    showCreateProfile,
    showLogin,
    showProfileMenu,
    showVaultManagement,
    loadCurrentProfile,
    getCurrentProfile: () => currentProfile,
  };
}