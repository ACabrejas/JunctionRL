"""Relocated network evidence stays readable without restoring a model."""
from junctionrl.experiments.storage import read_json, write_json
from junctionrl.gui.adapter import load_catalog_entry
from junctionrl.gui.evidence import import_evidence
from test_batch_evidence import bundle, evidence_run  # noqa: F401


def test_optional_network_evidence_is_checked_in_its_own_section(bundle):
    archive, receipt, destination = bundle()
    root = import_evidence(archive, receipt, destination)
    legacy = load_catalog_entry(root)
    assert legacy["report"] and legacy["network"]["input_encoding"] == "raw"
    report = root / "report.json"
    write_json(report, dict(read_json(report), network={"net_arch": [17]}))
    run = load_catalog_entry(root)
    assert not run["report"] and run["final"] and run["trainingCount"] == 1
    assert any("Reported network differs" in e for e in run["errors"])
    state = next(root.glob("policies/*/checkpoints/*/state.json"))
    write_json(state, dict(read_json(state), architecture={"net_arch": [17]}))
    run = load_catalog_entry(root)
    assert any("Checkpoint architecture differs" in e for e in run["errors"])
    assert run["learner"]["checkpoint"] is None and not run["report"]
