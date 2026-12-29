"""Result folders that cannot exist without an environment manifest (REQ-REP-001).

``results/<UTC time>_<plan name>/`` holds ``manifest.json`` first, then everything else. Every
write checks that a complete manifest is already on disk; otherwise it raises
`ManifestMissingError` and writes nothing.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from edgevision.bench.env_manifest import dumps, missing_keys
from edgevision.domain.errors import EdgeVisionError

MANIFEST = "manifest.json"


class ManifestMissingError(EdgeVisionError):
    """A result was about to be written without a complete environment manifest."""


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-") or "run"


class ResultStore:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    @classmethod
    def create(cls, root: Path, name: str, manifest: dict[str, Any]) -> ResultStore:
        """New folder ``<root>/<UTC time>_<name>`` with the manifest written first."""
        missing = missing_keys(manifest)
        if missing:
            raise ManifestMissingError(f"manifest is missing {missing}; no result folder created")
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        folder = Path(root) / f"{stamp}_{_slug(name)}"
        suffix = 1
        while folder.exists():
            suffix += 1
            folder = Path(root) / f"{stamp}_{_slug(name)}_{suffix}"
        folder.mkdir(parents=True)
        (folder / MANIFEST).write_text(dumps(manifest), encoding="utf-8")
        return cls(folder)

    def manifest(self) -> dict[str, Any]:
        path = self.folder / MANIFEST
        if not path.is_file():
            raise ManifestMissingError(f"{self.folder} has no {MANIFEST}")
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        missing = missing_keys(data)
        if missing:
            raise ManifestMissingError(f"{path} is missing {missing}")
        return data

    def path(self, relative: str) -> Path:
        self.manifest()  # refuse to hand out paths in a folder without a manifest
        target = self.folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_json(self, relative: str, data: Any) -> Path:
        target = self.path(relative)
        target.write_text(json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")
        return target

    def read_json(self, relative: str) -> Any:
        return json.loads((self.folder / relative).read_text(encoding="utf-8"))

    def list(self, pattern: str) -> list[Path]:
        return sorted(self.folder.glob(pattern))
