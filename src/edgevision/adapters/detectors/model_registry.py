"""Model manifest and integrity check (REQ-SEC-002).

``models/manifest.json`` is written by ``scripts/export_onnx.py``. The runtime refuses to load a
model file that is missing from the manifest or whose SHA-256 does not match.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edgevision.domain.errors import ModelIntegrityError

MANIFEST_NAME = "manifest.json"
_BLOCK = 1 << 20


@dataclass(frozen=True, slots=True)
class ModelEntry:
    """One manifest entry; only the fields the runtime needs are typed."""

    file_name: str
    sha256: str
    size_bytes: int
    head: str
    imgsz: tuple[int, int]
    class_names: tuple[str, ...]
    precision: str
    license: str

    @classmethod
    def from_json(cls, file_name: str, data: dict[str, Any]) -> ModelEntry:
        try:
            height, width = (int(v) for v in data["imgsz"])
            return cls(
                file_name=file_name,
                sha256=str(data["sha256"]).lower(),
                size_bytes=int(data["bytes"]),
                head=str(data["head"]),
                imgsz=(height, width),
                class_names=tuple(str(n) for n in data["class_names"]),
                precision=str(data.get("precision", "fp32")),
                license=str(data["license"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelIntegrityError(f"manifest entry {file_name!r} is malformed: {exc}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(manifest_path: Path) -> dict[str, ModelEntry]:
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelIntegrityError(f"manifest not found: {manifest_path}") from exc
    except json.JSONDecodeError as exc:
        raise ModelIntegrityError(f"manifest is not valid JSON: {manifest_path}: {exc}") from exc
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict):
        raise ModelIntegrityError(f"manifest has no 'models' table: {manifest_path}")
    return {name: ModelEntry.from_json(name, entry) for name, entry in models.items()}


def verify_model(model_path: Path, manifest_path: Path | None = None) -> ModelEntry:
    """Return the manifest entry for ``model_path`` after checking its size and SHA-256."""
    manifest_path = manifest_path or model_path.parent / MANIFEST_NAME
    entries = load_manifest(manifest_path)
    entry = entries.get(model_path.name)
    if entry is None:
        raise ModelIntegrityError(f"{model_path.name} is not listed in {manifest_path}")
    if not model_path.is_file():
        raise ModelIntegrityError(f"model file not found: {model_path}")
    size = model_path.stat().st_size
    if size != entry.size_bytes:
        raise ModelIntegrityError(
            f"{model_path.name}: size {size} B does not match manifest {entry.size_bytes} B"
        )
    actual = sha256_file(model_path)
    if actual != entry.sha256:
        raise ModelIntegrityError(
            f"{model_path.name}: SHA-256 {actual} does not match manifest {entry.sha256}"
        )
    return entry
