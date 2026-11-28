"""ONNX encoder for the deployed, torch-free runtime.

The ingestion stage uses ``sentence-transformers`` locally. Serverless bundles
cannot carry torch (626 MB), so the query side uses the same
``all-MiniLM-L6-v2`` checkpoint exported to ONNX with an identical tokenize →
mean-pool → L2-normalize pipeline. The weights are bundled in
``model/all-MiniLM-L6-v2-onnx/``; nothing is downloaded at request time.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "model" / "all-MiniLM-L6-v2-onnx"
MAX_SEQ_LENGTH = 256


@lru_cache(maxsize=1)
def _load():
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_SEQ_LENGTH)
    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        raise RuntimeError("tokenizer has no [PAD] token")
    tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")

    session = ort.InferenceSession(
        str(MODEL_DIR / "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session, np


def encode(texts: list[str]) -> list[list[float]]:
    """Embed texts with mean pooling and L2 normalisation."""
    tokenizer, session, np = _load()
    encoded = tokenizer.encode_batch(texts)
    input_ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
    attention = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
    token_types = np.zeros_like(input_ids)

    hidden = session.run(
        None,
        {
            "input_ids": input_ids,
            "attention_mask": attention,
            "token_type_ids": token_types,
        },
    )[0]
    mask = attention[:, :, None]
    pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1, None)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    pooled = pooled / np.clip(norms, 1e-12, None)
    return [[float(value) for value in row] for row in pooled]


__all__ = ["encode"]
