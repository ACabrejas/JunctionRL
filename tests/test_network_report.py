"""Check the network and timing evidence in a report without training or loading a model."""
import json

import pytest

from junctionrl.experiments import figures, reporting
from junctionrl.experiments.architecture import checkpoint_architecture
from junctionrl.experiments.presets import get_preset
from junctionrl.experiments.receipts import verify_report
from junctionrl.experiments.storage import latest_checkpoint, read_json, write_json
from test_sparse_reporting063 import _run


def test_network_report_tracks_the_committed_configuration(tmp_path, monkeypatch):
    _run(tmp_path, {"mode": "final"}, [14])
    document = read_json(tmp_path / "manifest.json")
    config = document["config"]
    demo = get_preset("demo")
    config.update(environment=demo["environment"], algorithm=demo["algorithm"])
    options = {"net_arch": {"pi": [128, 64], "vf": [32]}, "activation_fn": "tanh", "ortho_init": False}
    config["algorithm"]["parameters"]["policy_kwargs"] = options
    document["runtime"] = {"packages": {"junctionrl": "test"}}
    write_json(tmp_path / "manifest.json", document)
    path, state = latest_checkpoint(tmp_path / "policies/15")
    state.update(training_elapsed_s=2.75, architecture=checkpoint_architecture(config))
    write_json(path / "state.json", state)
    monkeypatch.setattr(figures, "draw", lambda *_: [])
    result = reporting.report(tmp_path)
    verify_report(tmp_path)
    network = result["network"]
    assert network["requested"] == network["effective"] == options
    assert network["total_trainable_parameters"] > 0
    assert result["training_provenance"]["packages"] == document["runtime"]["packages"]
    assert result["policies"][0]["training_elapsed_s"] == 2.75
    html = (tmp_path / "report.html").read_text(encoding="utf8")
    data, _ = json.JSONDecoder().raw_decode(html.split("const experiment=", 1)[1])
    assert data["policies"][0]["network"] == network
    assert data["policies"][0]["resources"]["training_elapsed_s"] == 2.75
    summary = (tmp_path / "summary.md").read_text(encoding="utf8")
    assert "128" in summary and "tanh" in summary.lower()

    evaluation = read_json(tmp_path / "evaluation.json")
    network["requested"]["ortho_init"] = 0  # Python equality treats 0 and False as equivalent.
    with pytest.raises(ValueError, match="network"):
        reporting.validate_summary(config, evaluation, result)
    network["requested"]["ortho_init"] = False
    network["total_trainable_parameters"] += 1
    with pytest.raises(ValueError, match="network"):
        reporting.validate_summary(config, evaluation, result)
    del result["network"]  # Legacy reports have no network section.
    reporting.validate_summary(config, evaluation, result)
    state["architecture"]["policy_kwargs"]["net_arch"] = [8]
    write_json(path / "state.json", state)
    with pytest.raises(ValueError, match="Checkpoint architecture"):
        reporting.report(tmp_path)


def test_opaque_policy_retains_requested_settings_without_a_count():
    config = get_preset("demo")
    options = {"plugin_option": "<custom>"}
    config["algorithm"] = {"name": "external", "parameters": {"policy_kwargs": options}}
    network = reporting.network_summary(config)
    assert network["requested"] == options and network["effective"] is None
    assert network["total_trainable_parameters"] is None and network["reason"]
