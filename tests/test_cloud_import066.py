"""Exercise imported Batch consent and worker checks without a transfer or a simulator."""

from copy import deepcopy
import json
import subprocess

import pytest

from junctionrl.deployment import budget, build_plan, operator, readiness, study
from test_deployment_import066 import imported_config
from test_deployment_operator import FakeCloud, TARGET, approval


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected command, worker or provider access.")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(operator, "_gcloud", forbidden)
    monkeypatch.setattr(readiness, "active_account", forbidden)


def sweep_task(config, label):
    config = deepcopy(config)
    training = config["training"]
    counts = {"policies": len(training.pop("policy_seeds"))}
    for phase in ("training", "validation", "evaluation"):
        counts[phase] = len(config[phase].pop("traffic_seeds"))
    return dict(id=label, kind="train", config=config, seed_counts=counts)


@pytest.mark.parametrize("sweep", [False, True])
def test_attempt_consent_precedes_reservation_and_does_not_survive_retry(tmp_path, sweep):
    config = imported_config("generated")
    identity = config["environment"]["imported"]["sha256"]
    if sweep:
        config = dict(root="local", seed=42, tasks=[sweep_task(config, "first")])
    fake = FakeCloud()
    job = operator.BatchOperator(tmp_path / "job.sqlite", run=fake)
    first = job.prepare(config, **TARGET)
    review = first["review"]
    assert review["import_sha256"] == identity
    assert "transfer_sha256" not in json.dumps(first)
    token = approval(job, first)
    for wrong in (None, True, "f" * 64, first["review_sha256"]):
        with pytest.raises(ValueError, match="transfer"):
            job.submit(token, transfer_sha256=wrong)
    assert not fake.calls and not budget.reserved(tmp_path, first["review_sha256"])
    fake.state = "FAILED"
    failed = job.submit(token, transfer_sha256=identity)
    assert failed["transfer_sha256"] == identity
    assert fake.calls == ["stage", "submit", "describe"]
    assert json.loads(fake.staged["plan.json"])["import_sha256"] == identity
    retry = job.retry(review["attempt"])
    assert retry["review"]["import_sha256"] == identity and "transfer_sha256" not in retry
    fresh = approval(job, retry)
    with pytest.raises(ValueError, match="transfer"):
        job.submit(fresh)
    with pytest.raises(ValueError, match="Approval"):
        job.submit(token, transfer_sha256=identity)
    assert fake.calls.count("stage") == 1 and not budget.reserved(tmp_path, retry["review_sha256"])


def test_sweep_cannot_hide_another_source():
    tasks = [sweep_task(imported_config(mode), mode) for mode in ("generated", "fixed")]
    with pytest.raises(ValueError, match="separately"):
        build_plan(dict(root="local", seed=42, tasks=tasks), target="batch")


def test_study_transfer_authority_checked_before_account_access(tmp_path, monkeypatch):
    from junctionrl.gui import batch

    def current(server, action, data):
        assert action == "current"
        return dict(review=dict(attempt="jr-test", import_sha256="a" * 64, account_sha256="b" * 64),
                    budget=dict(allowed=True, approval="approved"))

    monkeypatch.setattr(batch, "dispatch", current)
    request = dict(jobId="example", attemptId="jr-test", approved_sha256="approved", live=True)
    with pytest.raises(ValueError, match="transfer"):
        study.dispatch(tmp_path, "submit", request)
    with pytest.raises(ValueError, match="transfer"):
        study.dispatch(tmp_path, "submit", dict(request, transfer_sha256="c" * 64))


def test_worker_checks_original_bundle_before_training(tmp_path, monkeypatch):
    from junctionrl import import_sumo

    config = imported_config("fixed")
    files = build_plan(config, target="slurm")
    monkeypatch.chdir(tmp_path)
    for name, text in files.items():
        (tmp_path / name).write_bytes(text.encode())
    # Execute only the generated Python guard, with the simulator check intercepted.
    source = files["run.sh"].split("<<'PY'\n")[1].split("\nPY\n")[0]
    observed = []
    monkeypatch.setattr(import_sumo, "check_import", lambda bundle: observed.append(bundle) or {"ok": False})
    with pytest.raises(SystemExit, match="compatibility"):
        exec(source, {})
    assert observed == [config["environment"]["imported"]]
    assert not (tmp_path / "results").exists()
    (tmp_path / "config.yaml").write_bytes(b"modified")
    with pytest.raises(SystemExit, match="Invalid deployment input"):
        exec(source, {})
    assert len(observed) == 1


def test_bound_study_carries_consent_once_and_replays_locally(tmp_path, monkeypatch):
    from junctionrl import study as client

    fake = FakeCloud()
    constructor = operator.BatchOperator
    monkeypatch.setattr(operator, "BatchOperator",
                        lambda path, **kwargs: constructor(path, **dict(kwargs, run=fake)))
    monkeypatch.setattr(readiness, "active_account", lambda: "reviewer@example.test")
    config = imported_config("fixed")
    plan = client.preview(tmp_path, dict(schemaVersion=1, target="local", configs=[config],
                                         metrics=["mean_queue_vehicles"]))
    receipt = client.batch(tmp_path, "prepare", dict(definition=plan["definition"], variant=1,
                                                     target=TARGET, live=True))
    review = receipt["review"]
    budget.configure(tmp_path, enabled=True, currency="EUR", limit="1")
    budget.quote(tmp_path, review_sha256=receipt["review_sha256"], currency="EUR", amount="1",
                 assumptions="Simulated worker and transfer only")
    current = client.batch(tmp_path, "current", dict(jobId=review["job_id"]))
    request = dict(jobId=review["job_id"], attemptId=review["attempt"], live=True,
                   approved_sha256=current["budget"]["approval"], transfer_sha256=review["import_sha256"])
    accepted = client.batch(tmp_path, "submit", request)
    assert accepted["transfer_sha256"] == config["environment"]["imported"]["sha256"]
    monkeypatch.setattr(readiness, "active_account", lambda: pytest.fail("Unexpected replay account read"))
    assert client.batch(tmp_path, "submit", request) == accepted
    assert fake.calls == ["stage", "submit", "describe"]
