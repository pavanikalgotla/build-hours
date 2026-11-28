"""Serverless-only bootstrap.

Vercel functions get a read-only project filesystem and a writable ``/tmp``.
The bundled Chroma index is copied to ``/tmp`` once per cold start, and traces
are written there too. On a local machine this module does nothing.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_READY = Path("/tmp/hdfc-mf-chroma/.ready")


def prepare() -> None:
    if not os.getenv("VERCEL"):
        return

    destination = Path("/tmp/hdfc-mf-chroma")
    if not _READY.exists():
        source = _ROOT / "data" / "chroma"
        if not source.exists():
            raise FileNotFoundError(f"Bundled Chroma index missing at {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination, dirs_exist_ok=True)
        _READY.touch()

    os.environ["HDFC_CHROMA_DIR"] = str(destination)
    os.environ.setdefault("HDFC_TRACES_DIR", "/tmp/hdfc-mf-traces")
    os.environ.setdefault("EMBEDDING_RUNTIME", "onnx")


prepare()
