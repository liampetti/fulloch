"""Local CA helper tests without touching the real data/certs directory."""

import importlib.util
from pathlib import Path


def _load_script():
    path = Path(__file__).parent.parent / "scripts" / "create_local_ca.py"
    spec = importlib.util.spec_from_file_location("create_local_ca", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_issues_dashboard_cert_signed_by_reusable_ca(tmp_path):
    from datetime import timedelta

    from cryptography import x509

    script = _load_script()
    ca_path, cert_path, key_path = script.issue_certificates(
        tmp_path, ["fulloch.home"], ["192.168.1.20"], force=True
    )
    ca = x509.load_pem_x509_certificate(ca_path.read_bytes())
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    sans = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value

    assert key_path.is_file()
    cert.verify_directly_issued_by(ca)
    ca_ski = ca.extensions.get_extension_for_class(x509.SubjectKeyIdentifier).value
    leaf_aki = cert.extensions.get_extension_for_class(x509.AuthorityKeyIdentifier).value
    assert leaf_aki.key_identifier == ca_ski.digest
    assert cert.not_valid_after_utc - cert.not_valid_before_utc < timedelta(days=825)
    assert "fulloch.home" in sans.get_values_for_type(x509.DNSName)
    assert "192.168.1.20" in [str(ip) for ip in sans.get_values_for_type(x509.IPAddress)]


def test_repairs_legacy_ca_without_changing_its_key(tmp_path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization

    script = _load_script()
    ca_path, cert_path, _ = script.issue_certificates(tmp_path, [], [], force=True)
    ca = x509.load_pem_x509_certificate(ca_path.read_bytes())
    ca_key_path = tmp_path / script.CA_KEY_FILENAME
    original_key = ca_key_path.read_bytes()
    ca_key = serialization.load_pem_private_key(original_key, password=None)
    builder = (
        x509.CertificateBuilder()
        .subject_name(ca.subject)
        .issuer_name(ca.issuer)
        .public_key(ca.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(ca.not_valid_before_utc)
        .not_valid_after(ca.not_valid_after_utc)
    )
    for extension in ca.extensions:
        if not isinstance(extension.value, x509.SubjectKeyIdentifier):
            builder = builder.add_extension(extension.value, extension.critical)
    legacy_ca = builder.sign(ca_key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)
    ca_path.write_bytes(legacy_ca)

    script.issue_certificates(tmp_path, [], [], force=True)
    assert ca_path.read_bytes() == legacy_ca
    old_leaf = x509.load_pem_x509_certificate(cert_path.read_bytes())

    script.issue_certificates(tmp_path, [], [], force=True, repair_ca=True)
    repaired_ca_pem = ca_path.read_bytes()
    repaired_ca = x509.load_pem_x509_certificate(repaired_ca_pem)
    assert ca_key_path.read_bytes() == original_key
    assert repaired_ca.subject == ca.subject
    assert repaired_ca.not_valid_after_utc == ca.not_valid_after_utc
    assert repaired_ca.serial_number != x509.load_pem_x509_certificate(legacy_ca).serial_number
    repaired_ca.extensions.get_extension_for_class(x509.SubjectKeyIdentifier)
    repaired_ca.verify_directly_issued_by(repaired_ca)
    old_leaf.verify_directly_issued_by(repaired_ca)
    x509.load_pem_x509_certificate(cert_path.read_bytes()).verify_directly_issued_by(repaired_ca)

    script.issue_certificates(tmp_path, [], [], force=True, repair_ca=True)
    assert ca_path.read_bytes() == repaired_ca_pem


def test_refuses_to_overwrite_dashboard_cert_without_force(tmp_path):
    import pytest

    script = _load_script()
    script.issue_certificates(tmp_path, [], [], force=True)

    with pytest.raises(RuntimeError, match="--force"):
        script.issue_certificates(tmp_path, [], [], force=False)
