"""Offline checks for the Linux CrispASR release layout and native installer."""

import tarfile
from pathlib import Path
from urllib.error import HTTPError

import pytest

from scripts import fetch_crispasr_tts as fetch


def test_arm64_retries_only_failed_helper(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fetch.platform, "machine", lambda: "aarch64")
    delays = []
    monkeypatch.setattr(fetch.time, "sleep", delays.append)
    downloads = []

    def download(url, target):
        downloads.append(target.name)
        if target.name == "crispasr-python-linux-arm64.tar.gz":
            with tarfile.open(target, "w:gz") as archive:
                archive.addfile(tarfile.TarInfo("crispasr-python-linux-arm64/crispasr/__init__.py"))
        elif target.name == "_session_extra.py" and downloads.count(target.name) == 1:
            raise HTTPError(url, 503, "Backend.max_conn reached", {}, None)
        else:
            target.write_text("# helper")

    monkeypatch.setattr(fetch.urllib.request, "urlretrieve", download)
    fetch.fetch_lib()
    assert downloads == [
        "crispasr-python-linux-arm64.tar.gz", "_session_extra.py", "_session_extra.py", "_utilities.py"
    ]
    assert delays == [2]
    assert fetch._current(fetch.LIB_DIR)


@pytest.mark.parametrize("status,expected_delays", [(404, []), (503, [2, 4, 8, 16])])
def test_download_propagates_failure(tmp_path, monkeypatch, status, expected_delays):
    delays = []
    monkeypatch.setattr(fetch.time, "sleep", delays.append)

    def fail(url, target):
        raise HTTPError(url, status, "unavailable", {}, None)

    monkeypatch.setattr(fetch.urllib.request, "urlretrieve", fail)
    with pytest.raises(HTTPError) as error:
        fetch._download("https://example.invalid/file", tmp_path / "file")
    assert error.value.code == status
    assert delays == expected_delays


def test_install_and_reuse_cuda_runtime(tmp_path, monkeypatch):
    docker = (Path(__file__).parents[1] / "Dockerfile").read_text()
    assert f"ARG CRISPASR_RELEASE_TAG={fetch.CRISPASR_RELEASE_TAG}" in docker
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fetch.platform, "machine", lambda: "x86_64")
    python = tmp_path / "crispasr-python-linux-x86_64" / "crispasr"
    python.mkdir(parents=True)
    for filename in ("__init__.py", "_binding.py", "libcrispasr_helpers.so"):
        (python / filename).touch()
    native = tmp_path / "libcrispasr-linux-x86_64-cuda" / "lib"
    native.mkdir(parents=True)
    for lib in ("libggml-cuda.so", "libcrispasr.so"):
        (native / f"{lib}.1").touch()
        (native / lib).symlink_to(f"{lib}.1")

    downloads = []

    def download(url, target):
        assert f"/{fetch.CRISPASR_RELEASE_TAG}/" in url
        downloads.append(target.name)
        if target.suffix == ".py":
            target.touch()
            return
        root = native.parent if target.name == fetch._CUDA_TARBALL else python.parent
        with tarfile.open(target, "w:gz") as archive:
            archive.add(root, arcname=root.name)

    monkeypatch.setattr(fetch.urllib.request, "urlretrieve", download)
    package = fetch.LIB_DIR_GPU / "crispasr"
    package.mkdir(parents=True)
    (package / "libggml-cuda.so.0").touch()  # pre-upgrade layout
    fetch.fetch_lib_gpu()
    fetch.fetch_lib_gpu()
    assert len(downloads) == 4
    assert not (package / "libggml-cuda.so.0").exists()
    assert (package / "libggml-cuda.so").is_symlink()
    assert (package / "libcrispasr.so").is_file()
    for module in ("__init__.py", "_binding.py", "_session_extra.py", "_utilities.py"):
        assert (package / module).is_file()
