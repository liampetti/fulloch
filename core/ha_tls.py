"""Home Assistant private CA configuration."""


def ha_ca_cert(config: dict) -> str | None:
    """Return the configured PEM CA bundle, without allowing verification to be disabled."""
    value = config.get("ca_cert")
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("home_assistant.ca_cert must be a path to a PEM CA certificate")
    return value.strip()
