"""Operator commands exercise the isolated registry, not a live server."""

import json

from server.mobile_app_credentials import MobileAppCredentials
from server.mobile_apps_cli import main


def test_list_and_revoke(tmp_path, capsys):
    store = MobileAppCredentials(tmp_path)
    device, secret = store.issue("Phone")
    args = ["--directory", str(tmp_path)]
    assert main([*args, "list"]) == 0
    output = capsys.readouterr().out
    assert json.loads(output) == [{"id": device, "label": "Phone"}]
    assert secret not in output
    assert main([*args, "revoke", device]) == 0
    assert store.authenticate(secret) is None
    assert main([*args, "revoke", device]) == 1


def test_missing_registry_does_not_create_one(tmp_path, capsys):
    assert main(["--directory", str(tmp_path), "list"]) == 1
    assert "not found" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
