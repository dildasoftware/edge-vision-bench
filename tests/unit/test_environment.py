"""Environment guards (plan §2.4 and risk register).

* Exactly one OpenCV distribution may be installed; mixing `opencv-python` and
  `opencv-python-headless` breaks the `cv2` module.
* Runtime code must not import heavy or network-related packages (plan §2.1, principle 6).
"""

from __future__ import annotations

import ast
import importlib.metadata
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "edgevision"

OPENCV_DISTRIBUTIONS = {
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
}
FORBIDDEN_RUNTIME_IMPORTS = {
    "ultralytics",
    "torch",
    "torchvision",
    "requests",
    "supervision",
    "trackers",
}


def _installed_distribution_names() -> set[str]:
    names: set[str] = set()
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            names.add(name.lower().replace("_", "-"))
    return names


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def test_exactly_one_opencv_distribution_is_installed() -> None:
    found = sorted(OPENCV_DISTRIBUTIONS & _installed_distribution_names())
    assert found == ["opencv-python-headless"], (
        f"expected only opencv-python-headless, found {found}; "
        "tools such as ultralytics belong in the separate tools environment"
    )


def test_runtime_code_does_not_import_forbidden_packages() -> None:
    offenders = [
        f"{path.relative_to(SRC)} imports {module}"
        for path in sorted(SRC.rglob("*.py"))
        for module in sorted(_top_level_imports(path) & FORBIDDEN_RUNTIME_IMPORTS)
    ]
    assert offenders == []
