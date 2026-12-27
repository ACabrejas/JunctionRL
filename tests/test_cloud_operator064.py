"""Exercise the live dispatch boundary with an entirely intercepted CLI."""
import json
import subprocess

import pytest

from junctionrl.deployment import budget, operator, readiness
from test_deployment import training
from test_deployment_operator import FakeCloud, TARGET, approval


ACCOUNT = "operator@example.test"


@pytest.fixture
def sdk(monkeypatch):
    fake = FakeCloud()
    fake.account = ACCOUNT
    fake.checked = []

    def check(target, *, workers):
        fake.checked.append((target, workers))
        return dict(target=target, account=fake.account, ready=True)

    def intercept(args, **options):
        assert args.pop(-3) == "--account=" + ACCOUNT
        return fake(args, **options)

    monkeypatch.setattr(operator, "_gcloud", lambda: "gcloud")
    monkeypatch.setattr(readiness, "active_account", lambda: fake.account)
    monkeypatch.setattr(readiness, "check", check)
    monkeypatch.setattr(subprocess, "run", intercept)
    return fake


def test_review_and_dispatch_pin_workers_deadline_and_identity(tmp_path, sdk):
    job = operator.BatchOperator(tmp_path / "job.sqlite")
    receipt = job.prepare(training(), **TARGET, account=ACCOUNT, workers=3,
                          resources={"wall_time_limit_seconds": 7200})
    assert ACCOUNT not in json.dumps(receipt)
    review = receipt["review"]
    assert review["account_sha256"] == operator.account_digest(ACCOUNT)
    spec = review["job"]["taskGroups"][0]["taskSpec"]
    assert spec["maxRunDuration"] == "7200s"
    assert spec["computeResource"]["cpuMilli"] == 3000
    assert "--workers 3" in review["files"]["run.sh"]
    plan = json.loads(review["files"]["plan.json"])
    assert plan["resources"]["workload"]["workers"] == 3
    assert plan["resources"]["wall_time_limit_seconds"] == 7200
    token = approval(job, receipt)
    assert not sdk.checked and not sdk.calls
    assert job.submit(token)["state"] == "RUNNING"
    assert sdk.checked == [(TARGET, 3)]
    assert sdk.calls == ["stage", "submit", "describe"]
    budget.configure(tmp_path, enabled=False, currency="EUR", limit="100")
    sdk.account = "other@example.test"
    with pytest.raises(ValueError, match="account"):
        job.refresh()
    sdk.account = ACCOUNT
    job.cancel(receipt["review"]["attempt"])
    assert sdk.calls[-2:] == ["cancel", "describe"]


@pytest.mark.parametrize("reason", ["unbound", "account", "target", "readiness", "revoked", "stale"])
def test_block_before_reservation(tmp_path, sdk, monkeypatch, reason):
    job = operator.BatchOperator(tmp_path / "job.sqlite")
    receipt = job.prepare(training(), **TARGET, account=None if reason == "unbound" else ACCOUNT)
    token = approval(job, receipt)
    if reason == "account":
        sdk.account = "other@example.test"
    if reason == "stale":
        token = "0" * 64

    def check(target, *, workers):
        assert reason in {"target", "readiness", "revoked"}
        if reason == "revoked":
            budget.configure(tmp_path, enabled=False, currency="EUR", limit="100")
        return dict(account=ACCOUNT, target={} if reason == "target" else target, ready=reason != "readiness")

    monkeypatch.setattr(readiness, "check", check)
    with pytest.raises(ValueError):
        job.submit(token)
    assert not sdk.calls and job.current()["state"] == "PREPARED"
    assert not budget.reserved(tmp_path, receipt["review_sha256"])


def test_changed_account_after_upload_keeps_commitment(tmp_path, sdk, monkeypatch):
    job = operator.BatchOperator(tmp_path / "job.sqlite")
    receipt = job.prepare(training(), **TARGET, account=ACCOUNT)
    monkeypatch.setattr(readiness, "active_account", lambda: "other@example.test" if sdk.calls else ACCOUNT)
    with pytest.raises(ValueError, match="account"):
        job.submit(approval(job, receipt))
    assert sdk.calls == ["stage"] and job.current()["state"] == "FAILED"
    assert budget.reserved(tmp_path, receipt["review_sha256"])


def test_rejected_cancellation_keeps_original_observation(tmp_path, sdk):
    job = operator.BatchOperator(tmp_path / "job.sqlite")
    receipt = job.prepare(training(), **TARGET, account=ACCOUNT)
    running = job.submit(approval(job, receipt))
    sdk.account = "other@example.test"
    with pytest.raises(ValueError, match="account"):
        job.cancel(receipt["review"]["attempt"])
    assert sdk.calls == ["stage", "submit", "describe"]
    assert job.current() == running
