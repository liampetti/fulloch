"""Operator-only management for the mobile app credential registry.

Pairing and HTTP access are not yet connected. Invoke on the server with
``python -m server.mobile_apps_cli --directory PRIVATE_DIR list`` or ``revoke ID``.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .mobile_app_credentials import MobileAppCredentials


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage paired mobile app credentials")
    parser.add_argument("--directory", type=Path, required=True, help="private credential directory")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="list device IDs and labels")
    revoke = actions.add_parser("revoke", help="revoke a device ID")
    revoke.add_argument("device_id")
    args = parser.parse_args(argv)
    # Never create a new empty registry because of a mistyped operator path.
    if not (args.directory / "mobile-apps.sqlite3").is_file():
        print("Mobile app credential registry not found.", file=sys.stderr)
        return 1
    try:
        store = MobileAppCredentials(args.directory)
        if args.action == "list":
            print(json.dumps([{"id": device, "label": label} for device, label in store.list_devices()]))
            return 0
        if store.revoke(args.device_id):
            print("Device credential revoked.")
            return 0
        print("Device not found.", file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Cannot access mobile app registry: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
