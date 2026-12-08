"""Tests for the isolated mobile credential registry, not end-to-end pairing."""

import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from server.mobile_app_credentials import MobileAppCredentials


def test_issue_restart_and_revoke(tmp_path):
    store = MobileAppCredentials(tmp_path)
    device, secret = store.issue(" Phone ")
    other, other_secret = store.issue("Tablet")
    assert store.authenticate(secret) == device
    assert (device, "Phone") in store.list_devices()
    assert secret.encode() not in (tmp_path / "mobile-apps.sqlite3").read_bytes()
    reopened = MobileAppCredentials(tmp_path)
    assert reopened.authenticate(secret) == device
    assert reopened.revoke(device)
    assert not store.revoke(device)
    assert store.authenticate(secret) is None
    assert store.authenticate(other_secret) == other


def test_bounded_across_concurrent_instances(tmp_path):
    stores = [MobileAppCredentials(tmp_path, capacity=3) for _ in range(8)]

    def issue(store):
        try:
            return store.issue("Phone")
        except OverflowError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(issue, stores))
    assert sum(result is not None for result in results) == 3
    assert len(stores[0].list_devices()) == 3


@pytest.mark.parametrize("label", ["", " ", "\nphone", "a" * 65, None])
def test_invalid_labels(tmp_path, label):
    with pytest.raises(ValueError):
        MobileAppCredentials(tmp_path).issue(label)


@pytest.mark.parametrize("token", ["", "a" * 43, "x" * 44, None, "🦆"])
def test_invalid_tokens(tmp_path, token):
    assert MobileAppCredentials(tmp_path).authenticate(token) is None


def test_private_database_and_unsafe_permissions(tmp_path):
    MobileAppCredentials(tmp_path)
    assert (tmp_path / "mobile-apps.sqlite3").stat().st_mode & 0o777 == 0o600
    os.chmod(tmp_path / "mobile-apps.sqlite3", 0o644)
    with pytest.raises(PermissionError):
        MobileAppCredentials(tmp_path)


def test_rejects_database_symlink(tmp_path):
    (tmp_path / "mobile-apps.sqlite3").symlink_to(tmp_path / "other")
    with pytest.raises(OSError):
        MobileAppCredentials(tmp_path)


def test_rejects_public_directory(tmp_path):
    tmp_path.chmod(0o755)
    with pytest.raises(PermissionError):
        MobileAppCredentials(tmp_path)


def test_satellite_grant_is_separate_revocable_and_bound_to_paired_app(tmp_path):
    store = MobileAppCredentials(tmp_path)
    phone, app_token = store.issue("Phone")
    other, other_app_token = store.issue("Other")
    assert not store.authenticate_satellite(phone, app_token)
    satellite_token = store.issue_satellite(phone)
    assert satellite_token and satellite_token != app_token
    assert store.authenticate_satellite(phone, satellite_token)
    assert not store.authenticate_satellite(other, satellite_token)
    assert satellite_token.encode() not in (tmp_path / "mobile-apps.sqlite3").read_bytes()
    assert MobileAppCredentials(tmp_path).authenticate_satellite(phone, satellite_token)
    replacement = store.issue_satellite(phone)
    assert replacement != satellite_token
    assert not store.authenticate_satellite(phone, satellite_token)
    assert store.authenticate_satellite(phone, replacement)
    assert store.revoke_satellite(phone)
    assert not store.authenticate_satellite(phone, replacement)
    assert store.authenticate(app_token) == phone
    replacement = store.issue_satellite(phone)
    assert store.revoke(phone)
    assert not store.authenticate_satellite(phone, replacement)
    assert store.issue_satellite(phone) is None
    assert store.authenticate(other_app_token) == other
