export const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

/**
 * Fetch helper: throws Error(detail) with .status on non-2xx.
 * Shared by the profile and Voice ID wizard UIs so server ``detail``
 * messages surface verbatim.
 */
export async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let detail = `Request failed (${r.status})`;
    try {
      const data = await r.json();
      if (data && data.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } catch { /* non-JSON error body */ }
    const err = new Error(detail);
    err.status = r.status;
    throw err;
  }
  return r.status === 204 ? null : r.json();
}
