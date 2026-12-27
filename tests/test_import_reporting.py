"""Portable import evidence, without a simulator, trained learner or network parser."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from junctionrl import import_bundle
from junctionrl.import_sumo import route_provenance
from junctionrl.experiments import figures, reporting
from junctionrl.experiments.receipts import verify_report
from junctionrl.experiments.storage import manifest, read_json, validate_measurements, write_json
from test_sparse_reporting063 import _run


@pytest.fixture
def imported_run(tmp_path, monkeypatch):
    _run(tmp_path, {"mode": "final"}, [14])
    review = dict(tls="B:9", program="P-7", lanes=["third", "first", "second"],
                  stages=[{"phase": i} for i in (0, 3, 6)], stage_indices=[0, 2],
                  demand=dict(mode="fixed", vehicles=3))
    monkeypatch.setattr(import_bundle, "_review", lambda *_: review)
    monkeypatch.setattr(reporting, "network_summary", lambda _: {"summary_text": "Fixture"})
    monkeypatch.setattr(figures, "draw", lambda *_: [])
    bundle = import_bundle.make_bundle("River <west>", "<privateNetwork/>", "<routes>\r\n</routes>", {})
    document = read_json(tmp_path / "manifest.json")
    document["config"]["environment"] = dict(scenario="imported", imported=bundle, duration_s=60)
    write_json(tmp_path / "manifest.json", document)
    for phase in ("validation", "evaluation", "checkpoint-validation"):
        path = tmp_path / (phase + ".json")
        data = read_json(path)
        for pair in data["pairs"]:
            rows = ([pair["metrics"]] if "metrics" in pair else
                    [*pair["policies"].values(), *pair["baselines"].values()])
            for metrics in rows:
                metrics["routes_sha256"] = sha256(bundle["routesXml"].encode()).hexdigest()
                metrics["imported"] = route_provenance(bundle, pair["traffic_seed"], 60)
        write_json(path, data)
    return tmp_path


def test_utf8_manifest_fits_workbench_reader(imported_run):
    from junctionrl.gui.adapter import _run_manifest

    path = imported_run / "manifest.json"
    document = read_json(path)
    bundle = document["config"]["environment"]["imported"]
    xml = "<!--" + "é" * 700_000 + "--><privateNetwork/>"
    document["config"]["environment"]["imported"] = import_bundle.make_bundle(
        bundle["name"], xml, bundle["routesXml"], bundle["settings"])
    write_json(path, document)
    assert _run_manifest(imported_run) == document


def test_portable_report_preserves_order_and_explains_repeat(imported_run):
    run = imported_run
    config = manifest(run)["config"]
    output = reporting.report(run)
    verify_report(run)
    identity = output["importedJunction"]
    assert identity["lanes"] == ["third", "first", "second"]
    assert identity["sourcePhases"] == [0, 6] and identity["repeatedTraffic"]
    assert output["environment"]["imported"]["routesXml"] == "<routes>\r\n</routes>"
    assert "repeat the same supplied departures" in (run / "summary.md").read_text(encoding="utf8")
    assert "imported:" + identity["sha256"] in (run / "report.csv").read_text(encoding="utf8")
    html = (run / "report.html").read_text(encoding="utf8")
    assert "privateNetwork" not in html and "<west>" not in html
    data, _ = json.JSONDecoder().raw_decode(html.split("const experiment=", 1)[1])
    assert data["policies"][0]["importedJunction"] == identity
    identity["sourcePhases"].reverse()
    with pytest.raises(ValueError, match="Reported junction"):
        reporting.validate_summary(config, read_json(run / "evaluation.json"), output)


def test_consistent_but_unapproved_route_bytes_are_rejected(imported_run):
    config = manifest(imported_run)["config"]
    evaluation = read_json(imported_run / "evaluation.json")
    pair = evaluation["pairs"][0]
    pair["policies"]["15"]["imported"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Imported junction or demand"):
        validate_measurements(config, "evaluation", evaluation)
    pair["policies"]["15"]["imported"]["sha256"] = config["environment"]["imported"]["sha256"]
    for group in ("policies", "baselines"):
        for metrics in pair[group].values():
            metrics["routes_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="fixed SUMO route"):
        validate_measurements(config, "evaluation", evaluation)
    document = manifest(imported_run)
    document["config"]["environment"]["imported"]["netXml"] = "<changed/>"
    write_json(imported_run / "manifest.json", document)
    with pytest.raises(ValueError, match="SHA-256"):
        manifest(imported_run)


def test_generated_demand_is_not_labelled_as_fixed():
    review = dict(tls="U", program="P", lanes=["b", "a"], stages=[{"phase": 1}, {"phase": 4}],
                  stage_indices=[0, 1], demand=dict(mode="generated"))
    imported = dict(name="West", sha256="a" * 64, review=review)
    summary = reporting.junction_summary(dict(scenario="imported", imported=imported))
    assert summary["demandMode"] == "generated" and not summary["repeatedTraffic"]


def test_generated_measurements_bind_the_actual_seed_after_json_transfer(tmp_path):
    pytest.importorskip("sumolib")
    from junctionrl.import_routes import write_routes

    source = Path(__file__).parents[1] / "examples/junctions"
    bundle = import_bundle.make_bundle("Fork", (source / "three.net.xml").read_bytes(), None,
                                       read_json(source / "three-generated.json"))
    env = dict(scenario="imported", imported=json.loads(json.dumps(bundle, sort_keys=True)), duration_s=40)
    config = dict(environment=env, training={"policy_seeds": [21]}, validation={"traffic_seeds": [8]})
    path = tmp_path / "traffic.rou.xml"
    scheduled = write_routes(path, bundle, 8, 40)
    row = dict(scheduled=scheduled, routes_sha256=sha256(path.read_bytes()).hexdigest(),
               imported=route_provenance(bundle, 8, 40))
    validation = dict(phase="validation", checkpoints={"21": "final"},
                      pairs=[dict(traffic_seed=8, policies={"21": row}, baselines={})])
    assert validate_measurements(config, "validation", validation)
    row["imported"]["route_seed"] = 7
    with pytest.raises(ValueError, match="traffic seed 8"):
        validate_measurements(config, "validation", validation)
