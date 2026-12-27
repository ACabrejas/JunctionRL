"""Exercise public study evidence with synthetic local receipts."""

import pytest

from junctionrl.experiments.storage import read_json, write_json
from junctionrl.study_results import results
from test_study_results import _checkpoint_evidence, _job, _write_and_rehash


def test_result_exposes_admission_independently_of_selected_metric(tmp_path):
    job = _job(tmp_path, 1)
    root = tmp_path / "variant-1"
    path = root / "evaluation.json"
    evaluation = read_json(path)
    pair = evaluation["pairs"][0]
    pair["policies"]["33"].update(
        inserted=60, teleports=0,
        inserted_departure_delay_vehicle_seconds=13.5,
        signal_service={"observed_seconds": 108},
    )
    pair["baselines"]["fixed"].update(inserted=40, arrived=30)
    _write_and_rehash(path, evaluation)

    response = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert response["complete"]
    variant = response["variants"][0]
    assert list(response["units"]) == ["vehicle_time_loss_s"]
    first = variant["trafficAccounting"][0]
    assert first["trafficSeed"] == 24
    policy = first["policies"]["33"]
    assert policy["scheduled"] == 100
    assert policy["not_inserted"] == 40
    assert policy["inserted_without_arrival"] == 36
    assert policy["scheduled_without_arrival"] == 76
    assert policy["admission_fraction"] == 0.6
    assert policy["completion_fraction"] == 0.24
    assert policy["inserted_departure_delay_vehicle_seconds"] == 13.5
    assert policy["accrued_system_time_vehicle_seconds"] is None
    assert policy["signal_service"]["observed_seconds"] == 108
    assert first["baselines"]["fixed"]["completion_fraction"] == 0.3
    assert first["baselines"]["queue"]["arrived"] is None
    assert variant["checkpointValidation"]["status"] == "unavailable"


@pytest.mark.parametrize("phase, group, name, change", [
    ("evaluation", "policies", "33", {"inserted": True}),
    ("evaluation", "policies", "33", {"inserted": 99, "arrived": 100}),
    ("evaluation", "baselines", "fixed", {"inserted": 51.0}),
    ("evaluation", "baselines", "queue", {"inserted": 40, "arrived": 41}),
    ("validation", "policies", "33", {"arrived": 101}),
])
def test_contradictory_counts_fail_even_when_metric_unrelated(tmp_path, phase, group, name, change):
    job = _job(tmp_path, 1)
    root = tmp_path / "variant-1"
    path = root / f"{phase}.json"
    raw = read_json(path)
    raw["pairs"][0][group][name].update(change)
    _write_and_rehash(path, raw)

    response = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert not response["complete"]
    assert "Invalid admission evidence" in response["variants"][0]["exclusion"]


def test_versioned_receipt_preserves_held_out_when_checkpoint_rows_invalid(tmp_path):
    from junctionrl.experiments.receipts import verify_report
    from junctionrl.experiments.reporting import _differences, service_by_draw

    job = _job(tmp_path, 1)
    root = tmp_path / "variant-1"
    scores = _checkpoint_evidence(root)
    evaluation = read_json(root / "evaluation.json")
    report = read_json(root / "report.json")
    pairs = evaluation["pairs"]
    report.update(evidence_version=1, requested_episodes=6, independent_learner_seeds=3,
                  service_by_draw=service_by_draw(pairs), checkpoint_validation_rows=len(scores["pairs"]))
    for policy in report["policies"]:
        policy["paired_differences"] = {
            name: _differences(pairs, str(policy["policy_seed"]), name) for name in pairs[0]["baselines"]
        }
    write_json(root / "report.json", report)
    _write_and_rehash(root / "checkpoint-validation.json", scores, evidence_version=1)
    assert results(tmp_path, job, ["vehicle_time_loss_s"])["complete"]
    scores["pairs"].pop()
    _write_and_rehash(root / "checkpoint-validation.json", scores, evidence_version=1)
    with pytest.raises(ValueError):
        verify_report(root)
    response = results(tmp_path, job, ["vehicle_time_loss_s"])
    variant, = response["variants"]
    assert not response["complete"]
    assert variant["verified"] and variant["metrics"]["vehicle_time_loss_s"]
    assert variant["checkpointValidation"]["status"] == "invalid"
    assert variant["exclusion"] == variant["checkpointValidation"]["reason"]


@pytest.mark.parametrize("fault", [None, "missing", "foreign", "float", "route"])
def test_retained_checkpoint_validation_reconciles_rows_without_erasing_held_out(tmp_path, fault):
    job = _job(tmp_path)
    root = tmp_path / "variant-1"
    evidence = _checkpoint_evidence(root)
    if fault == "missing":
        # The versioned receipt test above removes a final row. Drop a prior draw here.
        evidence["pairs"].pop(0)
    elif fault == "foreign":
        evidence["pairs"][0]["checkpoint"] = "episode-000003-foreign"
    elif fault == "float":
        evidence["pairs"][0]["decisions"] = 36.0
    elif fault == "route":
        evidence["pairs"][0]["metrics"] = dict(evidence["pairs"][0]["metrics"], routes_sha256="a" * 64)
    _write_and_rehash(root / "checkpoint-validation.json", evidence)

    response = results(tmp_path, job, ["vehicle_time_loss_s"])
    first = response["variants"][0]
    assert first["verified"] and first["metrics"]["vehicle_time_loss_s"]
    if fault is None:
        assert first["checkpointValidation"] == dict(status="verified", rows=6)
        assert response["complete"] and response["comparisons"]
    else:
        assert first["checkpointValidation"]["status"] == "invalid"
        assert first["checkpointValidation"]["reason"]
        assert not response["complete"] and not response["comparisons"]
