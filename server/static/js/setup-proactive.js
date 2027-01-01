import { escapeHtml as esc } from './setup-models.js';

const permissions = {
  allow_web: {
    label: 'Allow proactive internet access',
    help: 'Background reports may send searches off-device. Each saved web check also needs your approval.',
  },
  create_automations: {
    label: 'Allow Home Assistant automation, script and scene installation',
    help: 'Requires an HA admin token. Each installation still needs approval. Calendar and todo approvals are separate.',
  },
};

export function proactiveSettings(field) {
  const toggle = (key, label, help) => `
    <div><label class="checkbox-row">
      <input type="checkbox" data-path="proactive.${key}"${field(`proactive.${key}`) === true ? ' checked' : ''}>
      ${esc(label)}</label><p class="help">${esc(help)}</p></div>`;
  return `<div class="proactive-settings">
    ${toggle('enabled', 'Enable proactive investigations', 'When idle, Fulloch uses a local model to review Home Assistant data and, in single-user mode, notes and recent conversations. Restart after changing this setting.')}
    ${Object.entries(permissions).map(([key, {label, help}]) => toggle(key, label, help)).join('')}
  </div>`;
}

export function reviewProactiveChanges(updates) {
  for (const [key, {label, help}] of Object.entries(permissions)) {
    if (updates[`proactive.${key}`] === true && !window.confirm(`${label} for this installation?\n\n${help}`)) {
      return false;
    }
  }
  return true;
}
