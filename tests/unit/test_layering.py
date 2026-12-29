"""Dependency rule (plan §2.1, principle 1): inner layers never import outer layers.

domain  <- ports <- core / vision / pipeline / telemetry / rules <- adapters <- app

The app ring is the composition root and its drivers: bootstrap, headless, bench, api and cli.
`bench` drives real detectors and the real pipeline, so it sits in the app ring next to
`headless` (ADR-0009); only the CLI may import it.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "edgevision"


@dataclass(frozen=True)
class LayerRule:
    """What a layer may import.

    `allowed_internal` lists `edgevision.*` prefixes the layer may import; `None` means any
    internal module except those in `forbidden_internal`. `allowed_third_party` lists non-stdlib
    top-level packages; `None` means any.
    """

    allowed_internal: tuple[str, ...] | None
    forbidden_internal: tuple[str, ...] = ()
    allowed_third_party: frozenset[str] | None = None


OUTER = (
    "edgevision.adapters",
    "edgevision.api",
    "edgevision.cli",
    "edgevision.bootstrap",
    "edgevision.headless",
    "edgevision.bench",
)

RULES: dict[str, LayerRule] = {
    "domain": LayerRule(("edgevision.domain",), allowed_third_party=frozenset({"numpy"})),
    "ports": LayerRule(
        ("edgevision.domain", "edgevision.ports"), allowed_third_party=frozenset({"numpy"})
    ),
    "core": LayerRule(
        ("edgevision.domain", "edgevision.ports", "edgevision.core"),
        allowed_third_party=frozenset(),
    ),
    "vision": LayerRule(None, forbidden_internal=(*OUTER, "edgevision.pipeline")),
    "pipeline": LayerRule(None, forbidden_internal=OUTER),
    "telemetry": LayerRule(None, forbidden_internal=(*OUTER, "edgevision.pipeline")),
    "rules": LayerRule(None, forbidden_internal=(*OUTER, "edgevision.pipeline")),
    "adapters": LayerRule(
        None,
        forbidden_internal=(
            "edgevision.api",
            "edgevision.cli",
            "edgevision.pipeline",
            "edgevision.bench",
        ),
    ),
    "bench": LayerRule(None, forbidden_internal=("edgevision.api", "edgevision.cli")),
}


def _imports(path: Path) -> list[tuple[str, int]]:
    """Return (module, relative level) for every import statement in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((alias.name, 0) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append((node.module or "", node.level))
    return found


def _violations(layer: str, rule: LayerRule) -> list[str]:
    layer_dir = SRC / layer
    problems: list[str] = []
    for path in sorted(layer_dir.rglob("*.py")) if layer_dir.exists() else []:
        where = path.relative_to(SRC)
        for module, level in _imports(path):
            if level > 0:
                problems.append(f"{where}: relative import (use absolute imports)")
                continue
            top = module.split(".")[0]
            if top == "edgevision":
                if any(module.startswith(prefix) for prefix in rule.forbidden_internal):
                    problems.append(f"{where}: imports outer layer {module}")
                elif rule.allowed_internal is not None and not any(
                    module == prefix or module.startswith(prefix + ".")
                    for prefix in rule.allowed_internal
                ):
                    problems.append(f"{where}: imports {module}, not allowed in {layer}")
            elif (
                top not in sys.stdlib_module_names
                and rule.allowed_third_party is not None
                and top not in rule.allowed_third_party
            ):
                problems.append(f"{where}: imports third-party {top}, not allowed in {layer}")
    return problems


def test_every_layer_respects_the_dependency_rule() -> None:
    problems = [p for layer, rule in RULES.items() for p in _violations(layer, rule)]
    assert problems == []


def test_every_package_directory_has_a_rule() -> None:
    packages = {p.name for p in SRC.iterdir() if p.is_dir() and not p.name.startswith("__")}
    # api arrives in Sprint 7; it sits at the outer ring and gets its rule then.
    unruled = packages - set(RULES) - {"api"}
    assert unruled == set()
