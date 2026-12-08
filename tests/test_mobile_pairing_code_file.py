"""Operator-file delivery tests, not PAKE or authorization tests."""

import os
import re
import stat

import pytest

from server.mobile_pairing_code_file import TemporaryPairingCode


class FakeTimer:
    def __init__(self, _delay, callback):
        self.callback = callback
        self.daemon = False
        self.cancelled = False

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True


@pytest.fixture
def private_dir(tmp_path):
    path = tmp_path / "pairing"
    path.mkdir(mode=0o700)
    return path


def test_private_six_digit_file_is_removed_on_close(private_dir):
    with TemporaryPairingCode(private_dir, timer_factory=FakeTimer) as code:
        path = private_dir / code.filename
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert re.fullmatch(rb"\d{6}\n", path.read_bytes())
        assert path.read_bytes().strip() == code.code()
        assert code.code().decode() not in repr(code)
    assert not path.exists()
    assert code.code() is None
    code.close()


def test_expiration_timer_cleans_up(private_dir):
    code = TemporaryPairingCode(private_dir, timer_factory=FakeTimer)
    path = private_dir / code.filename
    timer = code._timer
    timer.callback()
    assert not path.exists()
    assert code.code() is None
    assert timer.cancelled


def test_expired_code_is_not_returned_even_if_timer_has_not_fired(private_dir):
    now = [10.0]
    code = TemporaryPairingCode(private_dir, lifetime=10, clock=lambda: now[0], timer_factory=FakeTimer)
    path = private_dir / code.filename
    now[0] = 20.0
    assert code.code() is None
    assert not path.exists()


def test_rejects_public_and_symlink_directories(tmp_path, private_dir):
    public = tmp_path / "public"
    public.mkdir(mode=0o755)
    with pytest.raises(PermissionError):
        TemporaryPairingCode(public, timer_factory=FakeTimer)
    link = tmp_path / "link"
    link.symlink_to(private_dir, target_is_directory=True)
    with pytest.raises(OSError):
        TemporaryPairingCode(link, timer_factory=FakeTimer)


def test_replaced_file_is_not_deleted(private_dir):
    code = TemporaryPairingCode(private_dir, timer_factory=FakeTimer)
    path = private_dir / code.filename
    path.unlink()
    path.symlink_to("other-file")
    code.close()
    assert path.is_symlink()


def test_missing_file_and_duplicate_close_are_safe(private_dir):
    code = TemporaryPairingCode(private_dir, timer_factory=FakeTimer)
    os.unlink(private_dir / code.filename)
    code.close()
    code.close()


@pytest.mark.parametrize("lifetime", [0, 601, True, 1.5])
def test_rejects_invalid_lifetime(private_dir, lifetime):
    with pytest.raises(ValueError):
        TemporaryPairingCode(private_dir, lifetime=lifetime, timer_factory=FakeTimer)
