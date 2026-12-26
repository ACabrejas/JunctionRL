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
    _write_and_rehash(run / "checkpoint-validation.json", scores)
    return job, run


def test_complete_committed_validation_matrix(tmp_path):
    job, _ = _with_committed_history(tmp_path)
    output = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert output["complete"], output["variants"]


@pytest.mark.parametrize("fault", ["empty", "missing", "duplicate", "held-out",
                                   "wrong-decisions", "wrong-phase", "wrong-route"])
def test_current_hashes_do_not_excuse_bad_checkpoint_scores(tmp_path, fault):
    job, run = _with_committed_history(tmp_path)
    path = run / "checkpoint-validation.json"
    scores = read_json(path)
    rows = scores["pairs"]
    if fault == "empty":
        rows.clear()
    elif fault == "missing":
        rows.pop(0)
    elif fault == "duplicate":
        rows[-1] = rows[0].copy()
    elif fault == "held-out":
        rows[0]["traffic_seed"] = 24
    elif fault == "wrong-decisions":
        rows[0]["decisions"] += 1
    elif fault == "wrong-phase":
        scores["phase"] = "evaluation"
    elif fault == "wrong-route":
        rows[0]["metrics"]["routes_sha256"] = "f" * 64
    _write_and_rehash(path, scores)
    output = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert not output["complete"]
    variant = output["variants"][0]
    assert variant["checkpointValidation"]["status"] == "invalid"
    assert variant["checkpointValidation"]["reason"]
    assert variant["verified"] and variant["metrics"]["vehicle_time_loss_s"]
    assert not output["comparisons"]


def test_impossible_traffic_counts_in_unrequested_metric(tmp_path):
    job, run = _with_committed_history(tmp_path)
    path = run / "evaluation.json"
    data = read_json(path)
    next(iter(data["pairs"][0]["policies"].values()))["arrived"] = 100
    _write_and_rehash(path, data)
    output = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert not output["complete"]
    assert output["variants"][0]["exclusion"]


def test_report_summary_cannot_contradict_held_out_rows(tmp_path):
    job, run = _with_committed_history(tmp_path)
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
            key: dict(vehicle_time_loss_s=dict(pairs=2, mean_delta=delta, min_delta=delta, max_delta=delta))
            for key in ("fixed", "queue")
        }
    report["policies"][0]["paired_differences"]["fixed"]["vehicle_time_loss_s"]["mean_delta"] = 999
    _write_and_rehash(path, report)
    output = results(tmp_path, job, ["vehicle_time_loss_s"])
    assert not output["complete"]
    assert output["variants"][0]["exclusion"]
