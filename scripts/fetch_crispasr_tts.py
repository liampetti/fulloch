"""Download the CrispASR runtime and requested Qwen3-TTS GGUF models."""

import argparse
import logging
import platform
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fetch_crispasr_tts")

MODELS_ROOT = Path("data/models")
LIB_DIR = MODELS_ROOT / "crispasr-python"
LIB_DIR_GPU = MODELS_ROOT / "crispasr-python-cuda"

CRISPASR_RELEASE_TAG = "v0.8.61"
# Required imports omitted from the v0.8.61 Linux Python release archive.
_EXTRA_MODULES = ("_session_extra.py", "_utilities.py")
_ARCH_TARBALLS = {
    "x86_64": "crispasr-python-linux-x86_64.tar.gz",
    "amd64": "crispasr-python-linux-x86_64.tar.gz",
    "aarch64": "crispasr-python-linux-arm64.tar.gz",
    "arm64": "crispasr-python-linux-arm64.tar.gz",
}
_CUDA_TARBALL = "libcrispasr-linux-x86_64-cuda.tar.gz"

CODEC_REPO = "cstr/qwen3-tts-tokenizer-12hz-GGUF"
CODEC_FILE = "qwen3-tts-tokenizer-12hz.gguf"

# model key -> (talker repo, talker filename, dest dir)
TALKERS = {
    "1.7b": (
        "cstr/qwen3-tts-1.7b-base-GGUF",
        "qwen3-tts-12hz-1.7b-base-f16.gguf",
        MODELS_ROOT / "qwen3-tts-crispasr-gguf",
    ),
    "0.6b": (
        "cstr/qwen3-tts-0.6b-base-GGUF",
        "qwen3-tts-12hz-0.6b-base-q8_0.gguf",
        MODELS_ROOT / "qwen3-tts-crispasr-0.6b-gguf",
    ),
}


def _download(url: str, target: Path) -> None:
    """Retry just the affected GitHub asset, before publishing the staged runtime."""
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, target)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
            if attempt == 4:
                raise
            delay = 2 ** (attempt + 1)
            logger.warning("Downloading %s failed (%s); retrying in %ds", url, exc, delay)
            time.sleep(delay)


def _current(root: Path) -> bool:
    marker = root / ".release"
    return (marker.is_file() and marker.read_text().strip() == CRISPASR_RELEASE_TAG
            and all((root / "crispasr" / module).is_file() for module in _EXTRA_MODULES))


def fetch_lib(force: bool = False):
    if not force and _current(LIB_DIR) and (LIB_DIR / "crispasr" / "__init__.py").is_file():
        logger.info("SKIP crispasr Python runtime (exists): %s", LIB_DIR)
        return
    machine = platform.machine().lower()
    tarball = _ARCH_TARBALLS.get(machine)
    if tarball is None:
        raise RuntimeError(
            f"No known CrispASR Python release for platform.machine()={machine!r}; "
            f"known: {sorted(_ARCH_TARBALLS)}"
        )
    url = (
        f"https://github.com/CrispStrobe/CrispASR/releases/download/"
        f"{CRISPASR_RELEASE_TAG}/{tarball}"
    )
    logger.info("Downloading %s …", url)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        archive = tmp / tarball
        _download(url, archive)
        with tarfile.open(archive) as tf:
            tf.extractall(tmp, filter="data")
        # Release tarball is a single top-level dir (crispasr-python-linux-*/crispasr/…);
        # flatten so LIB_DIR/crispasr/__init__.py is the final layout.
        extracted = next(p for p in tmp.iterdir() if p.is_dir() and p.name.startswith("crispasr-python"))
        for module in _EXTRA_MODULES:
            _download(
                f"https://raw.githubusercontent.com/CrispStrobe/CrispASR/{CRISPASR_RELEASE_TAG}/python/crispasr/{module}",
                extracted / "crispasr" / module,
            )
        LIB_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(LIB_DIR, ignore_errors=True)
        shutil.move(str(extracted), str(LIB_DIR))
        (LIB_DIR / ".release").write_text(CRISPASR_RELEASE_TAG)
    logger.info("CrispASR Python runtime -> %s", LIB_DIR)


def fetch_lib_gpu(force: bool = False):
    """Assemble the CUDA runtime from the Python binding and CUDA native libraries."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("Fulloch's CrispASR CUDA installer requires x86_64")
    fetch_lib(force=force)  # need its Python glue + libcrispasr_helpers.so
    dst = LIB_DIR_GPU / "crispasr"
    if not force and _current(LIB_DIR_GPU) and (dst / "libggml-cuda.so").is_file():
        logger.info("SKIP crispasr CUDA runtime (exists): %s", LIB_DIR_GPU)
        return

    url = (
        f"https://github.com/CrispStrobe/CrispASR/releases/download/"
        f"{CRISPASR_RELEASE_TAG}/{_CUDA_TARBALL}"
    )
    logger.info("Downloading %s …", url)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        archive = tmp / _CUDA_TARBALL
        _download(url, archive)
        with tarfile.open(archive) as tf:
            tf.extractall(tmp, filter="data")
        extracted = next(p for p in tmp.iterdir() if p.is_dir() and p.name.startswith("libcrispasr-linux"))

        # Mirror the image's lib/ layout, including the release's SONAME links.
        # Build in isolation so an interrupted download leaves the old runtime usable.
        package = tmp / "runtime" / "crispasr"
        shutil.copytree(extracted / "lib", package, symlinks=True)
        for name in ("_binding.py", "__init__.py", *_EXTRA_MODULES, "libcrispasr_helpers.so"):
            shutil.copy2(LIB_DIR / "crispasr" / name, package / name)
        shutil.rmtree(LIB_DIR_GPU, ignore_errors=True)
        shutil.move(str(package.parent), str(LIB_DIR_GPU))
        (LIB_DIR_GPU / ".release").write_text(CRISPASR_RELEASE_TAG)
    logger.info("CrispASR CUDA runtime -> %s", LIB_DIR_GPU)


def fetch_gguf(models: list, force: bool = False):
    from huggingface_hub import hf_hub_download

    # Download the shared codec once, into the first requested talker's dir,
    # then symlink it into any other requested talker dir(s).
    dest_dirs = [TALKERS[m][2] for m in models]
    dest_dirs[0].mkdir(parents=True, exist_ok=True)
    codec_master = dest_dirs[0] / CODEC_FILE
    if not codec_master.is_file() or force:
        logger.info("Downloading %s from %s …", CODEC_FILE, CODEC_REPO)
        hf_hub_download(repo_id=CODEC_REPO, filename=CODEC_FILE, local_dir=str(dest_dirs[0]))
    else:
        logger.info("SKIP %s (exists)", CODEC_FILE)
    for dest in dest_dirs[1:]:
        dest.mkdir(parents=True, exist_ok=True)
        link = dest / CODEC_FILE
        if not link.exists() and not link.is_symlink():
            link.symlink_to(Path("..") / dest_dirs[0].name / CODEC_FILE)

    for model in models:
        repo, filename, dest = TALKERS[model]
        dst = dest / filename
        if dst.is_file() and not force:
            logger.info("SKIP %s (exists)", filename)
            continue
        logger.info("Downloading %s from %s …", filename, repo)
        hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("1.7b", "0.6b", "both"), default="both")
    ap.add_argument("--gpu", action="store_true", help="also assemble the CUDA-enabled runtime")
    ap.add_argument("--runtime-only", action="store_true", help="skip TTS weights, e.g. for ASR")
    ap.add_argument("--force", action="store_true", help="re-fetch even if already present")
    args = ap.parse_args()
    models = list(TALKERS) if args.model == "both" else [args.model]

    if args.gpu:
        fetch_lib_gpu(force=args.force)
    else:
        fetch_lib(force=args.force)
    if args.runtime_only:
        return
    fetch_gguf(models, force=args.force)
    backend_ids = {"1.7b": "qwen-gguf", "0.6b": "qwen-gguf-small"}
    logger.info(
        "Done. Select backend %s (models.tts.backend) to use it%s.",
        " or ".join(backend_ids[m] for m in models),
        " with opts: {gpu: true} to use the CUDA runtime" if args.gpu else "",
    )


if __name__ == "__main__":
    main()
