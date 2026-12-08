"""Configuration and single-worker safety for the opt-in mobile listener."""

import os
import socket

import pytest
from fastapi import FastAPI

from server.mobile_http_server import build_mobile_http_app, start_mobile_http


def test_rejects_invalid_ports(tmp_path):
    for port in (0, 65536, True, "8770"):
        with pytest.raises(ValueError):
            build_mobile_http_app(FastAPI(), tmp_path / "private", port=port)
    assert not (tmp_path / "private").exists()


def test_single_instance_and_stale_code_cleanup(tmp_path):
    directory = tmp_path / "private"
    directory.mkdir(mode=0o700)
    stale = directory / ("pairing-" + "a" * 32 + ".txt")
    stale.write_text("synthetic\n")
    unrelated = directory / "keep.txt"
    unrelated.write_text("keep\n")
    _app, transactions, lock_fd = build_mobile_http_app(
        FastAPI(), directory, port=8770,
    )
    try:
        assert not stale.exists()
        assert unrelated.read_text() == "keep\n"
        with pytest.raises(BlockingIOError):
            build_mobile_http_app(FastAPI(), directory, port=8770)
    finally:
        transactions.close()
        os.close(lock_fd)


def test_listener_bind_failure_releases_process_lock(tmp_path):
    directory = tmp_path / "private"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        with pytest.raises(OSError):
            start_mobile_http(
                FastAPI(), directory, host="127.0.0.1", port=port,
            )
        _app, transactions, lock_fd = build_mobile_http_app(
            FastAPI(), directory, port=port,
        )
        transactions.close()
        os.close(lock_fd)
