"""Opt-in, separate mobile HTTP listener."""

import fcntl
import logging
import os
import re
import socket
import stat
import threading
from pathlib import Path

import uvicorn

from .mobile_app_credentials import MobileAppCredentials
from .mobile_dashboard_gate import MobileDashboardGate
from .mobile_pairing_delivery import MobilePairingDelivery
from .mobile_pairing_http import MobileHttpDispatcher, create_mobile_pairing_app
from .mobile_pairing_transactions import MobilePairingTransactions

logger = logging.getLogger(__name__)
_STALE_CODE = re.compile(r"pairing-[0-9a-f]{32}\.txt\Z")


def _private_directory(directory: Path) -> int:
    directory.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    lock_fd = None
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError("mobile directory must be private and owned by the server user")
        lock_fd = os.open(
            "mobile-http.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=fd,
        )
        lock_info = os.fstat(lock_fd)
        if (
            not stat.S_ISREG(lock_info.st_mode) or lock_info.st_uid != os.geteuid()
            or lock_info.st_mode & 0o077 or lock_info.st_nlink != 1
        ):
            raise PermissionError("mobile lock must be a private regular file")
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in os.listdir(fd):
            if _STALE_CODE.fullmatch(name):
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid():
                    os.unlink(name, dir_fd=fd)
        return lock_fd
    except BaseException:
        if lock_fd is not None:
            os.close(lock_fd)
        raise
    finally:
        os.close(fd)


def build_mobile_http_app(dashboard, directory: Path, *, port: int, allow_loopback: bool = False):
    """Build the default-off mobile app after validating local configuration."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("invalid mobile HTTP port")
    lock_fd = _private_directory(directory)
    try:
        credentials = MobileAppCredentials(directory)
        transactions = MobilePairingTransactions(directory, allow_loopback=allow_loopback)
        delivery = MobilePairingDelivery(transactions, credentials)
        pairing = create_mobile_pairing_app(transactions, delivery)
        gated = MobileDashboardGate(dashboard, credentials, port=port)
        return MobileHttpDispatcher(pairing, gated), transactions, lock_fd
    except BaseException:
        os.close(lock_fd)
        raise


def start_mobile_http(dashboard, directory: Path, *, host: str, port: int, allow_loopback: bool = False):
    """Start a single worker with direct peer addresses; TLS is not used."""
    app, transactions, lock_fd = build_mobile_http_app(
        dashboard, directory, port=port, allow_loopback=allow_loopback,
    )
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen(2048)
        config = uvicorn.Config(
            app, host=host, port=port, log_level="warning", access_log=False,
            proxy_headers=False, ws_ping_interval=None,
        )
        server = uvicorn.Server(config)
        dashboard.state.mobile_management = (transactions, app.credentials)
    except BaseException:
        dashboard.state.mobile_management = None
        listener.close()
        transactions.close()
        os.close(lock_fd)
        raise

    def run():
        try:
            server.run(sockets=[listener])
        finally:
            dashboard.state.mobile_management = None
            transactions.close()
            listener.close()
            os.close(lock_fd)

    thread = threading.Thread(target=run, daemon=True, name="mobile-http")
    try:
        thread.start()
    except BaseException:
        dashboard.state.mobile_management = None
        listener.close()
        transactions.close()
        os.close(lock_fd)
        raise
    logger.warning("Mobile app HTTP enabled on %s:%s; traffic and credentials are unencrypted", host, port)
    return thread
