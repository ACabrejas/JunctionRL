"""Offline Batch review and archive checks for the shared architecture comparison."""
from copy import deepcopy
import json
import subprocess

import pytest

from junctionrl import study
from junctionrl.deployment import budget, operator
from junctionrl.experiments.architecture import checkpoint_architecture
from junctionrl.experiments.presets import get_preset
from test_cloud04_evidence import ATTEMPT, RUN, _archive, _sweep_bundle
from test_deployment_operator import TARGET


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline review cannot start any worker or SDK process")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(operator, "_gcloud", forbidden)


def test_selected_architecture_owns_its_quote_and_attempt(tmp_path):
    yaml = pytest.importorskip("yaml")
    base = get_preset("demo")
    base["algorithm"]["parameters"]["policy_kwargs"] = {"activation_fn": "tanh"}
    base["training"].pop("recording", None)
    base["training"].update(policy_seeds=[17, 11], traffic_seeds=[101, 104, 106, 102, 105, 103])
    base["validation"].update(traffic_seeds=[37, 23], history=dict(mode="periodic", every_episodes=4))
    base["evaluation"]["traffic_seeds"] = [25, 24]
    shapes = [[32, 32], [64, 64], [128, 128], [128, 64, 32]]
    request = dict(schemaVersion=1, target="local", configs=[base],
                   networkArchitectures=shapes, metrics=["mean_queue_vehicles"])
    plan = study.preview(tmp_path, request)
    definition = plan["definition"]
    assert len(definition["variants"]) == len(shapes)

    def prepare(doc, slot):
        return study.batch(tmp_path, "prepare", dict(definition=doc, variant=slot, target=TARGET))

    def quote(receipt):
        budget.quote(tmp_path, review_sha256=receipt["review_sha256"], currency="EUR",
                     amount="1", assumptions="Synthetic estimate for this shape only")
        job = receipt["review"]["job_id"]
        current = study.batch(tmp_path, "current", dict(jobId=job))
        assert current["budget"]["allowed"]
        return current["budget"]["approval"]

    budget.configure(tmp_path, enabled=True, currency="EUR", limit="5")
    receipts = []
    for slot, widths in enumerate(shapes, 1):
        receipt = prepare(definition, slot)
        receipts.append(receipt)
        review = receipt["review"]
        assert review["definition_id"] == definition["definitionId"] and review["variant"] == slot
        files = review["files"]
        exported = json.loads(files["plan.json"])
        assert exported["network"] == plan["networks"][slot - 1]
        config = yaml.safe_load(files["config.yaml"])
        assert config == exported["resolved"] == definition["variants"][slot - 1]["config"]
        assert config["algorithm"]["parameters"]["policy_kwargs"] == dict(net_arch=widths, activation_fn="tanh")
        assert config["training"]["policy_seeds"] == [17, 11]
        for phase in ("training", "validation", "evaluation"):
            assert config[phase]["traffic_seeds"] == base[phase]["traffic_seeds"]
        assert config["validation"]["history"] == base["validation"]["history"]
        assert receipt["budget"]["estimated"] is None and receipt["budget"]["approval"] is None
        if slot == 1:
            first_token = quote(receipt)
    assert len({row["review"]["job_id"] for row in receipts}) == 4
    assert len({row["review"]["attempt"] for row in receipts}) == 4
    assert len({row["review"]["files"]["plan.json"] for row in receipts}) == 4
    last = receipts[-1]
    last_token = quote(last)
    assert last_token != first_token
    reopened = prepare(json.loads(json.dumps(definition)), 4)
    assert reopened["review_sha256"] == last["review_sha256"]
    assert reopened["budget"]["approval"] == last_token

    edited = deepcopy(request)
    edited["networkArchitectures"][-1] = [128, 64, 16]
    changed = study.preview(tmp_path, edited)["definition"]
    assert changed["definitionId"] != definition["definitionId"]
    fresh = prepare(changed, 4)
    assert fresh["budget"]["estimated"] is None and fresh["budget"]["approval"] is None
    assert quote(fresh) != last_token
    for row, stale in ((last, first_token), (fresh, last_token)):
        review = row["review"]
        with pytest.raises(ValueError, match="Approval"):
            study.batch(tmp_path, "submit", dict(jobId=review["job_id"], attemptId=review["attempt"],
                                                 approved_sha256=stale, live=True))
        assert not budget.reserved(tmp_path, row["review_sha256"])


def test_archive_rejects_one_mismatched_checkpoint_among_legacy_states():
    files, documents = _sweep_bundle()
    config = documents[RUN + "manifest.json"]["config"]
    state = next(value for key, value in documents.items() if key.endswith("/state.json"))
    state["architecture"] = checkpoint_architecture(config)
    operator.verify_archive(_archive(files, documents), files, ATTEMPT)
    state["architecture"]["policy_kwargs"] = {"net_arch": [32, 32]}
    with pytest.raises(ValueError, match="Checkpoint architecture"):
        operator.verify_archive(_archive(files, documents), files, ATTEMPT)


def test_architecture_report_matches_network_and_committed_training_time():
    from junctionrl.experiments.reporting import network_summary

    files, documents = _sweep_bundle()
    report = documents[RUN + "report.json"]
    report["network"] = network_summary(documents[RUN + "manifest.json"]["config"])
    policy = report["policies"][0]
    state = documents[RUN + f"policies/{policy['policy_seed']}/checkpoints/{policy['checkpoint']}/state.json"]
    state["training_elapsed_s"] = policy["training_elapsed_s"] = 12.5
    operator.verify_archive(_archive(files, documents), files, ATTEMPT)
    policy["training_elapsed_s"] = 1
    with pytest.raises(ValueError, match="training time"):
        operator.verify_archive(_archive(files, documents), files, ATTEMPT)
    policy["training_elapsed_s"] = state["training_elapsed_s"]
    report["network"]["total_trainable_parameters"] = 0
    with pytest.raises(ValueError, match="network"):
        operator.verify_archive(_archive(files, documents), files, ATTEMPT)
