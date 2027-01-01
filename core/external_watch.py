"""Compare bounded search observations without following links or executing content."""

import hashlib
import re

from .url_utils import canonical_source_url

PRICE = re.compile(r"([£$€])\s*(\d{1,6}(?:,\d{3})*(?:\.\d{1,2})?)(?!\d|[.,]\d)")


def observe(row):
    from tools.search_web import SEARXNG_URL, serpapi_ready, web_search

    from .proactive import web_allowed

    if not (SEARXNG_URL or serpapi_ready()) or not web_allowed() or row.get("external") is not True:
        return None
    hits = web_search(row["question"], num_results=5)
    sources = {}
    for hit in hits[:5]:
        url = canonical_source_url(hit.get("url", ""))
        text = " ".join(str(hit.get("content") or "").split())[:300]
        if url and len(url) <= 500 and text:
            sources[url] = text
    if not sources:
        return None
    if currency := row.get("currency"):
        offers = [(float(price.replace(",", "")), url) for url, text in sources.items()
                  for sign, price in PRICE.findall(text) if sign == currency]
        if not offers:
            return None
        amount, url = min(offers)
        met = amount < row["below"] if row["below"] is not None else amount > row["above"]
        return str(met), f"Search snippet: {currency}{amount:.2f} · {url}", "Web search", met

    # Ranking and tracking parameters alone must not trigger an alert.
    fingerprints = {url: hashlib.sha256(text.casefold().encode()).hexdigest()
                    for url, text in sorted(sources.items())}
    previous = row.get("baseline") or {}
    changed = [url for url, digest in fingerprints.items() if previous.get(url) != digest]
    url = changed[0] if changed else next(iter(fingerprints))
    # Keep a bounded memory of temporarily missing hits. Their return alone
    # is not a new observation.
    remembered = {key: digest for key, digest in previous.items() if key not in fingerprints}
    recent = dict(list(remembered.items())[-10:])
    return {**recent, **fingerprints}, f"{sources[url]} · {url}", "Web search", bool(changed)
