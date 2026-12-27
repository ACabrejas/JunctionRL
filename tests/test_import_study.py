"""Public junction CLI and approved study contracts. SUMO execution belongs to acceptance."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from junctionrl import cli, study
from junctionrl.experiments.architecture import checkpoint_architecture
from junctionrl.experiments.config import normalize


EXAMPLES = Path(__file__).parents[1] / "examples/junctions"


def command(capsys, *args, error=False):
    try:
        cli.main(["junction", *map(str, args)])
    except SystemExit as exc:
        assert error and exc.code == 2
    else:
        assert not error
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("mode", ["generated", "fixed"])
def test_catalogue_to_portable_study(tmp_path, capsys, monkeypatch, mode):
    pytest.importorskip("sumolib")
    pytest.importorskip("yaml")
    from junctionrl import import_sumo

    checks = []
    def check(bundle):
        checks.append(bundle["sha256"])
        return dict(ok=True, seconds=30, seed=42, vehicles=1, routes_sha256="a" * 64)

    monkeypatch.setattr(import_sumo, "check_import", check)
    source = ["--network", EXAMPLES / "three.net.xml"]
    source += (["--settings", EXAMPLES / "three-generated.json"] if mode == "generated"
               else ["--routes", EXAMPLES / "three.rou.xml"])
    review = command(capsys, "review", *source)
    assert review["demand"]["mode"] == mode and not checks
    workspace = ["--workspace", tmp_path / "source"]
    saved = command(capsys, "save", *workspace, "--name", "Ramp 3", *source)
    digest = saved["sha256"]
    assert command(capsys, "list", *workspace) == [saved]
    output = tmp_path / "portable.json"
    command(capsys, "export", *workspace, "--sha256", digest, "--output", output)
    other = ["--workspace", tmp_path / "destination"]
    assert command(capsys, "import", *other, "--bundle", output) == saved
    assert checks == [digest, digest]
    config = command(capsys, "config", *other, "--sha256", digest)
    env = config["environment"]
    assert env["imported"] == json.loads(output.read_bytes())
    assert checkpoint_architecture(config)["import_sha256"] == digest
    assert normalize(config) == config
    request = dict(schemaVersion=1, target="local", metrics=["mean_queue_vehicles"], configs=[config])
    if mode == "generated":
        request["seedPolicy"] = {"mode": "automatic", "learners": 2}
        request["networkArchitectures"] = [[32, 32], [64, 64]]
    plan = study.preview(tmp_path / "study", request)
    assert plan["matchedArchitectures"] == (mode == "generated")
    assert all(p["exact"] for p in plan["networks"])
    assert any("same vehicle departures" in w["message"] for w in plan["warnings"]) == (mode == "fixed")
    assert plan["referenceControls"][0]["signalTiming"] == review["timing"]
    assert plan["referenceControls"][0]["fixedGreenSeconds"] == review["fixed_green_s"]
    for key, value in (("fixed_green_s", 9), ("stage_indices", [1, 0]), ("demand", "balanced")):
        with pytest.raises(ValueError, match="import"):
            normalize(dict(config, environment=dict(env, **{key: value})))
    altered = deepcopy(request)
    altered["configs"][0]["environment"]["imported"]["review"]["lanes"].reverse()
    with pytest.raises(ValueError, match="Variant"):
        study.run(tmp_path / "study", altered, plan["studyId"])
    assert not (tmp_path / "study/jobs").exists()


def test_junction_errors_are_machine_readable(tmp_path, capsys):
    bad = tmp_path / "duplicate.json"
    bad.write_text('{"version":1,"version":2}', encoding="utf8")
    reply = command(capsys, "import", "--workspace", tmp_path, "--bundle", bad, error=True)
    assert "duplicate" in reply["error"] and reply["schemaVersion"] == 1
