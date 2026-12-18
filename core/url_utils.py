"""URL normalisation for user-entered config endpoints (HA, SearXNG, remote LLM).

Tidies what users type so a missing scheme or a stray trailing slash doesn't
break requests — e.g. "localhost:8123/" -> "http://localhost:8123". Stdlib-only
and import-light, so any module (tools or core) can use it.
"""

from ipaddress import ip_address, ip_network
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_LAN_NETWORKS = tuple(ip_network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))


def is_local_endpoint(url: str) -> bool:
    """Classify the configured host for display, without DNS on the status path."""
    host = (urlparse(normalize_url(url)).hostname or "").rstrip(".")
    try:
        address = ip_address(host)
    except ValueError:
        return bool(host) and (
            "." not in host or host == "host.docker.internal"
            or host.endswith((".localhost", ".local", ".lan", ".home.arpa"))
        )
    address = getattr(address, "ipv4_mapped", None) or address
    return address.is_loopback or address.is_link_local or any(address in net for net in _LAN_NETWORKS)


def canonical_source_url(url: str) -> str:
    """Normalise a public source identity without loading an optional tool."""
    try:
        parsed = urlparse(str(url or "").strip())
    except ValueError:
        return ""
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    tracking = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_"}
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.casefold().startswith(("utm_", "ref_")) and key.casefold() not in tracking
    ]
    return urlunparse((
        parsed.scheme.casefold(), parsed.netloc.casefold(), parsed.path.rstrip("/"),
        "", urlencode(sorted(query)), "",
    ))


def normalize_url(url, default_scheme: str = "http") -> str:
    """Add a scheme if one is missing and strip trailing slashes.

        "localhost:8123/"   -> "http://localhost:8123"
        "https://ha.local/" -> "https://ha.local"
        "" / None           -> "" (the caller supplies its own default)

    A bare host gets `default_scheme` (http — most self-hosted HA/SearXNG/LLM
    endpoints are plain HTTP on the LAN; users type https:// when they need it).
    """
    u = str(url).strip() if url else ""
    if not u:
        return ""
    if "://" not in u:
        u = f"{default_scheme}://{u}"
    return u.rstrip("/")
