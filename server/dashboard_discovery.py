"""Advertise the mobile dashboard over local DNS-SD."""

import asyncio
import ipaddress
import logging
import re
import socket
from collections.abc import Iterator
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
DISCOVERY_PATH = "/.well-known/fulloch"
SERVICE_TYPE = "_fulloch._tcp.local."
PRIVATE_IPV4 = tuple(ipaddress.ip_network(cidr) for cidr in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
))


def discovery_origin(value: str) -> tuple[str, str, int]:
    """Return the configured URL, host and port without changing its TLS name."""
    url = value.strip().removesuffix("/")
    parts = urlsplit(url)
    if (
        not parts.hostname or parts.scheme not in ("http", "https")
        or parts.username is not None or parts.path or parts.query or parts.fragment
        or any(ord(c) <= 32 or ord(c) >= 127 for c in url)
        or "?" in url or "#" in url
        or len(url) > 251  # DNS-SD TXT string also contains 'url='.
        or parts.port == 0
    ):
        raise ValueError("expected a complete HTTP or HTTPS origin")
    if parts.scheme == "http":
        ip = ipaddress.IPv4Address(parts.hostname)
        if not any(ip in network for network in PRIVATE_IPV4):
            raise ValueError("HTTP discovery needs the mobile listener's private IPv4 address")
    return url, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _listener_ips(host: str, port: int) -> Iterator[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        bound = ipaddress.ip_address(host)
    except ValueError:
        # A hostname passed to the listener can bind any of the resolved IPs.
        try:
            entries = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            return
        yield from (ipaddress.ip_address(entry[4][0]) for entry in entries)
        return
    if not bound.is_unspecified:
        yield bound
        return

    # A wildcard is not a usable URL. Prefer the address selected by the
    # default route; a UDP connect only selects a route and sends no packets.
    family, destination = (
        (socket.AF_INET, ("192.0.2.1", 9)) if bound.version == 4
        else (socket.AF_INET6, ("2001:db8::1", 9))
    )
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as route:
            route.connect(destination)
            preferred = ipaddress.ip_address(route.getsockname()[0])
    except OSError:
        pass
    else:
        yield preferred

    # An isolated LAN may have no default route. Find an address on a local
    # interface of the same family as the listener.
    import ifaddr

    for adapter in ifaddr.get_adapters():
        for address in adapter.ips:
            if address.is_IPv4 == (bound.version == 4):
                yield ipaddress.ip_address(address.ip if address.is_IPv4 else address.ip[0])


def _automatic_origin(
    https_listener: tuple[str, int] | None, mobile_http_listener: tuple[str, int] | None,
) -> tuple[str, ipaddress.IPv4Address | ipaddress.IPv6Address, int] | None:
    for scheme, listener in (("https", https_listener), ("http", mobile_http_listener)):
        if listener is None:
            continue
        host, port = listener
        if not 1 <= port <= 65535:
            continue
        for ip in _listener_ips(host, port):
            if ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_link_local:
                continue
            if scheme == "http" and not any(ip in network for network in PRIVATE_IPV4):
                continue
            authority = f"[{ip}]" if ip.version == 6 else str(ip)
            return f"{scheme}://{authority}:{port}", ip, port
    return None


def attach_dashboard_discovery(
    app, override_url: str | None = None, *,
    https_listener: tuple[str, int] | None = None,
    mobile_http_listener: tuple[str, int] | None = None,
) -> None:
    """Register at dashboard startup and release the announcement on shutdown."""
    announcement = None

    def publish():
        from zeroconf import InterfaceChoice, IPVersion, ServiceInfo, Zeroconf

        if override_url:
            url, host, port = discovery_origin(override_url)
            addresses = set()
            for result in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
                address = ipaddress.ip_address(result[4][0])
                if not (address.is_loopback or address.is_unspecified or address.is_multicast):
                    addresses.add(address.packed)
            if not addresses:
                raise ValueError("dashboard discovery URL needs a reachable address")
            interfaces = InterfaceChoice.All
            version = IPVersion.All
        else:
            automatic = _automatic_origin(https_listener, mobile_http_listener)
            if automatic is None:
                return None
            url, address, port = automatic
            addresses = {address.packed}
            interfaces = [str(address)]
            version = IPVersion.V4Only if address.version == 4 else IPVersion.V6Only
        host_label = re.sub(r"[^a-zA-Z0-9-]", "-", socket.gethostname()).strip("-")[:40] or "server"
        service = ServiceInfo(
            SERVICE_TYPE, f"Fulloch on {host_label}.{SERVICE_TYPE}",
            addresses=sorted(addresses), port=port, properties={"url": url},
            server=f"fulloch-{host_label}.local.",
        )
        zeroconf = Zeroconf(interfaces=interfaces, ip_version=version)
        try:
            zeroconf.register_service(service, allow_name_change=True)
        except BaseException:
            zeroconf.close()
            raise
        return zeroconf

    async def publish_in_background():
        try:
            return await asyncio.to_thread(publish)
        except Exception as error:  # noqa: BLE001 -- discovery must not stop the dashboard
            logger.warning("Could not advertise the Fulloch dashboard: %s", error)
            return None

    @app.on_event("startup")
    async def start_discovery() -> None:
        nonlocal announcement
        announcement = asyncio.create_task(publish_in_background())

    @app.on_event("shutdown")
    async def stop_discovery() -> None:
        if announcement is not None and (publisher := await announcement) is not None:
            await asyncio.to_thread(publisher.close)
