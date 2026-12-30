"""REQ-REP-001: no benchmark result is written without a complete environment manifest."""

from __future__ import annotations

import getpass
import json
import platform
from pathlib import Path

import pytest

from edgevision.bench.env_manifest import REQUIRED_KEYS, collect_manifest, missing_keys
from edgevision.bench.results import ManifestMissingError, ResultStore

pytestmark = pytest.mark.req("REQ-REP-001")

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def manifest() -> dict[str, object]:
    return collect_manifest(REPO, plan={"name": "t"})


def test_collected_manifest_is_complete(manifest: dict[str, object]) -> None:
    assert missing_keys(manifest) == []
    assert set(REQUIRED_KEYS) <= manifest.keys()
    assert manifest["plan"] == {"name": "t"}
    cpu = manifest["cpu"]
    assert isinstance(cpu, dict)
    assert {"logical_cores", "physical_cores", "vnni", "avx_vnni", "avx512_vnni", "avx512",
            "flags"} <= cpu.keys()  # fmt: skip
    onnxruntime = manifest["onnxruntime"]
    assert isinstance(onnxruntime, dict)
    assert onnxruntime["version"]
    git = manifest["git"]
    assert isinstance(git, dict)
    assert {"commit", "dirty"} <= git.keys()


def test_manifest_holds_no_host_or_user_name(manifest: dict[str, object]) -> None:
    text = json.dumps(manifest)
    host = platform.node()
    if len(host) >= 4:
        assert host not in text
    try:
        user = getpass.getuser()
    except (KeyError, OSError):  # no user database entry in some containers
        user = ""
    if len(user) >= 4:
        assert f'"{user}"' not in text
        assert f"/{user}/" not in text
        assert f"\\\\{user}\\\\" not in text


@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_incomplete_manifest_creates_nothing(
    tmp_path: Path, manifest: dict[str, object], key: str
) -> None:
    broken = {k: v for k, v in manifest.items() if k != key}
    with pytest.raises(ManifestMissingError, match=key):
        ResultStore.create(tmp_path / "results", "plan", broken)
    assert not (tmp_path / "results").exists()


def test_manifest_is_written_first_and_checked_on_every_write(
    tmp_path: Path, manifest: dict[str, object]
) -> None:
    store = ResultStore.create(tmp_path, "my plan/1", manifest)
    assert store.folder.name.endswith("_my-plan-1")
    assert [p.name for p in store.folder.iterdir()] == ["manifest.json"]
    store.write_json("runs/micro/000.json", {"ok": True})
    assert store.read_json("runs/micro/000.json") == {"ok": True}

    (store.folder / "manifest.json").unlink()
    with pytest.raises(ManifestMissingError):
        store.write_json("runs/micro/001.json", {"ok": True})
    assert not (store.folder / "runs" / "micro" / "001.json").exists()

    (store.folder / "manifest.json").write_text(json.dumps({"os": {}}), encoding="utf-8")
    with pytest.raises(ManifestMissingError, match="missing"):
        store.path("report.md")


def test_two_runs_in_the_same_second_get_separate_folders(
    tmp_path: Path, manifest: dict[str, object]
) -> None:
    a = ResultStore.create(tmp_path, "same", manifest)
    b = ResultStore.create(tmp_path, "same", manifest)
    assert a.folder != b.folder


def test_vnni_is_unknown_rather_than_false_when_avx_vnni_cannot_be_read() -> None:
    """py-cpuinfo 9.0.0 cannot see AVX-VNNI; a missing check must not read as 'no VNNI'."""
    from edgevision.bench.env_manifest import _any_true

    assert _any_true(False, None) is None
    assert _any_true(False, True) is True
    assert _any_true(True, None) is True
    assert _any_true(False, False) is False
