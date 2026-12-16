"""Select local features or prepare the public Croatia release without a Hub account."""

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

REVISION = "a66f25b8010c402a14e3366324e12cb932f1237a"
ARCHIVE = "harbour-fl-croatia-v1.0.0.zip"
URL = f"https://huggingface.co/datasets/p-tenedero/harbour-fl-croatia/resolve/{REVISION}/{ARCHIVE}"
SHA256 = "0ba8f285e06fd88f69fb349c0638b09bafcd536e4c687c49a2b00a8da5b9d66e"
MANIFEST_SHA256 = "0ea341e9eb5e89d84f74cdc9be08fb041ebfc5ffef379118e64f60da9285fd1d"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "harbour-fl/datasets" / SHA256
LOCAL = Path(__file__).resolve().parents[1] / "data/prepared"


def verify(root):
    """Authenticate the manifest before trusting its paths and checksums on a cache hit."""
    manifest = (root / "preparation.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"Unexpected Croatia manifest in {root}")
    for name, expected in json.loads(manifest)["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Croatia checksum mismatch for {root / name}")


def download():
    """Publish only a complete, verified extraction on the same filesystem."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE.parent) as work:
        archive = Path(work) / ARCHIVE
        print(f"Downloading {ARCHIVE} from Hugging Face", flush=True)
        with urlopen(URL, timeout=60) as response, archive.open("wb") as target:
            shutil.copyfileobj(response, target)
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
                raise ValueError(f"SHA-256 mismatch for {ARCHIVE}")
        with zipfile.ZipFile(archive) as dataset:
            dataset.extractall(work)
        prepared = Path(work) / "prepared"
        verify(prepared)
        try:
            prepared.rename(CACHE)
        except OSError:
            if not CACHE.is_dir():
                raise
            verify(CACHE)


def resolve(*, demo=False):
    """Explicit overrides must be usable even when the public release is cached."""
    override = os.environ.get("HARBOUR_FL_DEMO_DATA") if demo else None
    override = override or os.environ.get("HARBOUR_FL_SOURCE_DATA")
    if override or LOCAL.exists() or LOCAL.is_symlink():
        root = Path(override or LOCAL).expanduser().resolve()
        # A link created by setup:data must follow a new release pin.
        managed = not override and LOCAL.is_symlink() and root.parent == CACHE.parent.resolve()
        if not managed and root != CACHE.resolve():
            if not (root / "preparation.json").is_file():
                raise FileNotFoundError(f"No preparation.json in {root}")
            return root
    if CACHE.exists():
        verify(CACHE)
    else:
        download()
    return CACHE.resolve()


if __name__ == "__main__":
    source = resolve()
    # The standalone Windows demo reads the cache directly without requiring symlink privileges.
    if os.name != "nt" and LOCAL.resolve() != source:
        LOCAL.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=LOCAL.parent) as work:
            link = Path(work) / "prepared"
            link.symlink_to(source, target_is_directory=True)
            link.replace(LOCAL)
    print(f"Prepared dataset: {source}")
