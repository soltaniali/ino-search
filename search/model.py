"""Explicit download only. Startup never touches the network."""

import hashlib
import urllib.request
from pathlib import Path

from .config import MODEL

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BASE = (
    f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}"
)
FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
}


def valid(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def ready(folder: Path) -> bool:
    return all(valid(folder / Path(name).name, sha) for name, sha in FILES.items())


def fetch() -> None:
    MODEL.mkdir(exist_ok=True)
    for name, sha in FILES.items():
        dest = MODEL / Path(name).name
        if not valid(dest, sha):
            part = dest.with_suffix(".part")
            with urllib.request.urlopen(f"{BASE}/{name}", timeout=120) as response:
                part.write_bytes(response.read())
            if not valid(part, sha):
                raise ValueError(f"{name} failed integrity check. Retry the download.")
            part.replace(dest)
        print(f"Verified {dest.name}")


if __name__ == "__main__":
    fetch()
