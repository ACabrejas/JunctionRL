"""Checksummed reports must also have complete, consistent checkpoint scores."""
import pytest

from junctionrl.experiments.storage import read_json, write_json
from junctionrl.study_results import results

from test_study_results import _checkpoint_evidence, _job, _write_and_rehash


def _with_committed_history(folder):
    job = _job(folder, count=1)
    run = folder / "variant-1"
    for phase in ("validation", "evaluation"):
        path = run / f"{phase}.json"
        measurements = read_json(path)
        for draw in measurements["pairs"]:
            for group in ("policies", "baselines"):
                for row in draw[group].values():
                    row.setdefault("arrived", 20)
                    row["inserted"] = 99
        write_json(path, measurements)
    scores = _checkpoint_evidence(run, prior_episode=2, records=list(range(1, 7)))
    return job, run, scores


def test_complete_committed_validation_matrix(tmp_path):
    job, run, scores = _with_committed_history(tmp_path)
    _write_and_rehash(run / "checkpoint-validation.json", scores)
    output = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert output["complete"], output["variants"]


@pytest.mark.parametrize("fault", ["empty", "duplicate", "held-out", "wrong-decisions", "wrong-phase"])
def test_current_hashes_do_not_excuse_bad_checkpoint_scores(tmp_path, fault):
    job, run, scores = _with_committed_history(tmp_path)
    rows = scores["pairs"]
    if fault == "empty":
        rows.clear()
    elif fault == "duplicate":
        # Preserve cardinality so checking only the reported row count cannot pass.
        rows[-1] = rows[0].copy()
    elif fault == "held-out":
        rows[0]["traffic_seed"] = 24
    elif fault == "wrong-decisions":
        rows[0]["decisions"] += 1
    elif fault == "wrong-phase":
        scores["phase"] = "evaluation"
    _write_and_rehash(run / "checkpoint-validation.json", scores)
    output = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert not output["complete"]
    variant = output["variants"][0]
    assert variant["checkpointValidation"]["status"] == "invalid"
    assert variant["checkpointValidation"]["reason"]
    assert variant["verified"] and variant["metrics"]["vehicle_time_loss_s"]
    assert not output["comparisons"]


def test_report_summary_cannot_contradict_held_out_rows(tmp_path):
    job = _job(tmp_path, count=1)
    run = tmp_path / "variant-1"
    path = run / "report.json"
    report = read_json(path)
    evaluation = read_json(run / "evaluation.json")
    for draw in evaluation["pairs"]:
        for baseline in draw["baselines"].values():
            baseline["vehicle_time_loss_s"] = 5
    write_json(run / "evaluation.json", evaluation)
    for policy in report["policies"]:
        seed = str(policy["policy_seed"])
        loss = evaluation["pairs"][0]["policies"][seed]["vehicle_time_loss_s"]
        delta = loss - 5
        policy["paired_differences"] = {
            key: dict(scheduled=dict(pairs=2, mean_delta=0, min_delta=0, max_delta=0),
                      vehicle_time_loss_s=dict(pairs=2, mean_delta=delta, min_delta=delta, max_delta=delta))
            for key in ("fixed", "queue")
        }
    _write_and_rehash(path, report)
    assert results(tmp_path, job, ["vehicle_time_loss_s"])["complete"]
    report["policies"][0]["paired_differences"]["fixed"]["vehicle_time_loss_s"]["mean_delta"] = 999
    _write_and_rehash(path, report)
    output = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert not output["complete"]
    assert "summary disagrees" in output["variants"][0]["exclusion"]
