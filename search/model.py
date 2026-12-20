"""Explicit download only. Startup never touches the network."""

import hashlib
import urllib.request
from pathlib import Path

from .config import MODEL

REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
BASE = f"https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/{REVISION}"
WEIGHTS = "model_quint8_avx2.onnx"
FILES = {
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
    f"onnx/{WEIGHTS}": "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
}


def valid(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def ready(folder: Path) -> bool:
    return all(valid(folder / Path(name).name, sha) for name, sha in FILES.items())


def fetch() -> None:
    MODEL.mkdir(parents=True, exist_ok=True)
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
