"""Check immutable junction storage using inert review and compatibility fixtures."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from junctionrl.experiments.storage import lock_run
from junctionrl.import_bundle import make_bundle
from junctionrl.import_catalog import list_imports, load_import, save_import


def example(name="West", edge="A"):
    return make_bundle(name, f'\ufeff<net>\r\n<edge id="{edge}"/>\r\n</net>', "<routes/>", {})


@pytest.fixture(autouse=True)
def simulator(monkeypatch):
    fake = SimpleNamespace(
        review_import=Mock(return_value={"demand": {"mode": "fixed", "vehicles": 1}}),
        check_import=Mock(return_value={"ok": True, "seconds": 10, "vehicles": 1, "seed": 9}),
    )
    monkeypatch.setitem(sys.modules, "junctionrl.import_sumo", fake)
    return fake


def test_local_catalogue_preserves_labels_bytes_and_distinct_revisions(tmp_path, simulator):
    assert list_imports(tmp_path) == [] and not any(tmp_path.iterdir())
    original = example("../west: β")
    before = deepcopy(original)
    first = save_import(tmp_path, original)
    assert save_import(tmp_path, original) == first
    simulator.check_import.assert_called_once_with(original)
    assert original == before
    second = save_import(tmp_path, example("../west: β", "B"))
    assert second["sha256"] != first["sha256"]
    simulator.review_import.reset_mock()
    assert list_imports(tmp_path) == sorted([first, second], key=lambda row: row["sha256"])
    simulator.review_import.assert_not_called()
    assert load_import(tmp_path, first["sha256"]) == before
    assert simulator.check_import.call_count == 2
    assert [entry.name for entry in tmp_path.iterdir()] == ["imports"]


def test_reject_failed_check_and_incomplete_write(tmp_path, simulator, monkeypatch):
    source = example()
    simulator.check_import.return_value = {"ok": False}
    with pytest.raises(ValueError, match="compatibility"):
        save_import(tmp_path, source)
    assert list_imports(tmp_path) == []
    simulator.check_import.return_value = {"ok": True, "seconds": 10, "vehicles": 1, "seed": 9}
    original = Path.write_bytes

    def fail_receipt(path, data):
        if path.name == "receipt.json":
            raise OSError("Interrupted")
        return original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", fail_receipt)
        with pytest.raises(OSError, match="Interrupted"):
            save_import(tmp_path, source)
    assert list_imports(tmp_path) == []
    assert save_import(tmp_path, source)["sha256"] == source["sha256"]


@pytest.mark.parametrize("filename", ["bundle.json", "receipt.json"])
def test_tampering_blocks_load_and_overwrite(tmp_path, filename, simulator):
    original = example()
    digest = save_import(tmp_path, original)["sha256"]
    damaged = tmp_path / "imports" / digest / filename
    altered = damaged.read_bytes().replace(b"West", b"East")
    damaged.write_bytes(altered)
    with pytest.raises(ValueError, match="restore"):
        load_import(tmp_path, digest)
    with pytest.raises(ValueError, match="restore"):
        save_import(tmp_path, original)
    assert damaged.read_bytes() == altered
    simulator.check_import.assert_called_once()
    assert save_import(tmp_path, example("Other")) in list_imports(tmp_path)


def test_block_redirected_file_and_untrusted_digest(tmp_path, simulator):
    original = example()
    digest = save_import(tmp_path, original)["sha256"]
    for bad in (None, "../" + digest, digest.upper(), digest + ":stream"):
        with pytest.raises(ValueError, match="SHA256"):
            load_import(tmp_path, bad)
    path = tmp_path / "imports" / digest / "bundle.json"
    (tmp_path / "second-link").hardlink_to(path)
    with pytest.raises(ValueError, match="restore"):
        load_import(tmp_path, digest)
    assert list_imports(tmp_path) == []
    simulator.check_import.assert_called_once()


def test_conflicting_writer_cannot_start_a_second_check(tmp_path, simulator):
    (tmp_path / "imports").mkdir()
    with lock_run(tmp_path / "imports", initializing=True):
        with pytest.raises(ValueError, match="writing"):
            save_import(tmp_path, example())
    simulator.check_import.assert_not_called()
