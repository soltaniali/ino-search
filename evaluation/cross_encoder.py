"""Offline multilingual pair scoring. No model dependencies in the API."""

import shutil
import urllib.request
from time import perf_counter

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from search.config import MODEL
from search.model import valid

FOLDER = MODEL.parent / "cross-encoder"
REPO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REV = "1427fd652930e4ba29e8149678df786c240d8825"
WEIGHTS = "model_quint8_avx2.onnx"
FILES = {
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    f"onnx/{WEIGHTS}": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
}


def verify(download=False):
    for name, digest in FILES.items():
        dest = FOLDER / name.split("/")[-1]
        if valid(dest, digest):
            continue
        if not download:
            raise RuntimeError("Run python -m evaluation.cross_encoder first")
        FOLDER.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".part")
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true"
        with (
            urllib.request.urlopen(url, timeout=180) as response,
            part.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        if not valid(part, digest):
            raise ValueError(f"Hash mismatch for {name}")
        part.replace(dest)


class CrossEncoder:
    def __init__(self):
        verify()
        self.tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=192)
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>"
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(FOLDER / WEIGHTS), options, providers=["CPUExecutionProvider"]
        )
        self.times = []

    def score(self, query, documents):
        if not documents:
            return {}
        start = perf_counter()
        pairs = self.tokenizer.encode_batch(
            [(query, text) for text in documents.values()]
        )
        attrs = {
            "input_ids": "ids",
            "token_type_ids": "type_ids",
            "attention_mask": "attention_mask",
        }
        inputs = {
            x.name: np.array([getattr(p, attrs[x.name]) for p in pairs], dtype=np.int64)
            for x in self.session.get_inputs()
        }
        logits = self.session.run(None, inputs)[0].flatten()
        self.times.append(1000 * (perf_counter() - start))
        return dict(zip(documents, map(float, logits), strict=True))


if __name__ == "__main__":
    verify(download=True)
    print("Verified multilingual cross-encoder")
