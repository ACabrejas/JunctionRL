"""Verify portable import bytes and their approved meaning without launching a worker."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import pytest

from junctionrl.deployment import build_plan
from junctionrl.experiments.config import load_config
from junctionrl.import_bundle import make_bundle
from junctionrl.import_study import starter_config


_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "junctions"


def imported_config(mode="fixed"):
    """Build the same synthetic input for offline plan and operator tests."""
    network = (_EXAMPLE / "three.net.xml").read_text(encoding="utf-8-sig")
    network = "\ufeff" + network.replace("\n", "\r\n")
    settings = {}
    if mode == "fixed":
        routes = (_EXAMPLE / "three.rou.xml").read_text(encoding="utf-8-sig")
    elif mode == "generated":
        routes = None
        settings = json.loads((_EXAMPLE / "three-generated.json").read_text(encoding="utf-8"))
    else:
        raise ValueError(mode)
    bundle = make_bundle("Three-arm review", network, routes, settings)
    return starter_config(bundle)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    pytest.importorskip("yaml")

    def forbidden(*args, **kwargs):
        pytest.fail("Planning must not spawn a process or run a compatibility simulation")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr("junctionrl.import_sumo.check_import", forbidden)


@pytest.mark.parametrize("mode", ["fixed", "generated"])
def test_import_round_trip_preserves_original_sources_and_review(tmp_path, monkeypatch, mode):
    original = imported_config(mode)
    bundle = original["environment"]["imported"]
    assert bundle["netXml"].startswith("\ufeff") and "\r\n" in bundle["netXml"]
    assert (bundle["routesXml"] is None) == (mode == "generated")
    assert bundle["review"]["demand"]["mode"] == mode
    assert [s["phase"] for s in bundle["review"]["stages"]] == [0, 3, 6]
    monkeypatch.chdir(tmp_path)
    for target in ("batch", "slurm"):
        config = deepcopy(original)
        files = build_plan(config, target=target)
        assert config == original
        scheduler = "job.json" if target == "batch" else "job.sbatch"
        assert set(files) == {"plan.json", "config.yaml", "run.sh", scheduler}
        job = tmp_path / target
        job.mkdir()
        payload = files["config.yaml"].encode("utf-8")
        path = job / "config.yaml"
        path.write_bytes(payload)
        plan = json.loads(files["plan.json"])
        assert load_config(path) == plan["resolved"] == original
        recovered = plan["resolved"]["environment"]["imported"]
        assert recovered == bundle
        warnings = " ".join(plan["resources"]["warnings"])
        assert "transfer" in warnings
        assert ("repeat the same schedule" in warnings) == (mode == "fixed")
        assert plan["import_sha256"] == bundle["sha256"]
        assert plan["input_sha256"] == sha256(payload).hexdigest()
        assert sha256(files["plan.json"].encode("utf-8")).hexdigest() in files["run.sh"]
        for text in files.values():
            paths = text.replace("\\", "/")
            assert _EXAMPLE.as_posix() not in paths and tmp_path.as_posix() not in paths
            assert "three.net.xml" not in text and "three.rou.xml" not in text
            assert "transfer_sha256" not in text


@pytest.mark.parametrize("fault", ["source", "mapping", "path", "override"])
def test_reject_changed_or_incompatible_import_before_export(fault):
    config = imported_config()
    env = config["environment"]
    bundle = env["imported"]
    if fault == "source":
        bundle["routesXml"] += "\n"
    elif fault == "override":
        env["stage_indices"] = [0]
    else:
        if fault == "mapping":
            bundle["review"]["lanes"].reverse()
        else:
            bundle["networkPath"] = "../outside.net.xml"
        # Even a fresh digest cannot authenticate a false mapping or external path.
        del bundle["sha256"]
        wire = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        bundle["sha256"] = sha256(wire.encode("utf-8")).hexdigest()
    for target in ("batch", "slurm"):
        with pytest.raises(ValueError):
            build_plan(config, target=target)


def test_even_reviewed_comments_cannot_leak_local_source_paths():
    config = imported_config()
    env = config["environment"]
    bundle = env["imported"]
    network = bundle["netXml"] + r"<!-- original C:\private\junction.net.xml -->"
    env["imported"] = make_bundle(bundle["name"], network, bundle["routesXml"], bundle["settings"])
    assert env["imported"]["sha256"] != bundle["sha256"]
    for target in ("batch", "slurm"):
        with pytest.raises(ValueError, match="comments"):
            build_plan(config, target=target)
