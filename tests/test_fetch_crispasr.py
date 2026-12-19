"""Offline checks for the Linux CrispASR release layout and native installer."""

import tarfile
from pathlib import Path

from scripts import fetch_crispasr_tts as fetch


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
