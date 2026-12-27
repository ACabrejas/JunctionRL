"""Loopback-only session and approval checks. Never launch a provider command."""
from unittest.mock import Mock

import pytest

from junctionrl.deployment import operator, readiness
from test_batch_acceptance import TARGET, approval, ids, no_processes, quoted, session  # noqa: F401


SETTINGS = "X-JunctionRL-Settings-Session"
BATCH = "X-JunctionRL-Batch-Session"
USER = "operator@example.invalid"


@pytest.fixture
def identity(monkeypatch):
    account = Mock(return_value=USER)
    monkeypatch.setattr(readiness, "active_account", account)
    monkeypatch.setattr(readiness, "check", lambda target: dict(
        target=target, account=account(), checks=[], ready=True))
    return account


def settings(api, action, previous, status=200, **data):
    return api.request("/cloud/" + action, data, status=status, **{SETTINGS: previous["session"]})


def connect(api, target=TARGET):
    previous = api.request("/cloud/read", {})
    connected = settings(api, "connect", previous, target=target)
    assert connected["session"] != previous["session"] and connected["readiness"] is None
    ready = settings(api, "check", connected)
    assert ready["readiness"]["ready"]
    mode = api.request("/batch-capabilities")
    assert mode["account_sha256"] == operator.account_digest(ready["account"])
    api.headers[BATCH] = mode["session"]
    return ready


def test_offline_connect_and_restart(tmp_path, identity):
    with session(tmp_path, None) as forced:
        state = forced.request("/cloud/read", {})
        assert state["forcedOffline"]
        settings(forced, "connect", state, status=400, target=TARGET)
    with session(tmp_path, None, enabled=False) as api:
        state = api.request("/cloud/read", {})
        assert not state["connected"] and state["target"] is None
        assert not api.request("/batch-capabilities")["enabled"]
        api.request("/cloud/connect", {"target": TARGET}, status=409)
        settings(api, "connect", state, status=400, target=dict(TARGET, token="invalid"))
        identity.assert_not_called()
        ready = connect(api)
        assert not api.request("/budget/read", {})["enabled"]
        settings(api, "disconnect", state, status=409)
        assert USER not in (tmp_path / "batch-target.json").read_text()
        old = api.headers[BATCH]
    with session(tmp_path, None, enabled=False) as api:
        state = api.request("/cloud/read", {})
        assert not state["connected"] and not state["account"] and state["target"] == TARGET
        settings(api, "check", ready, status=409)
        api.request("/batch/list", {}, status=409, **{BATCH: old})
        assert identity.call_count == 2


def test_reconnect_cannot_revive_consent(tmp_path, identity, monkeypatch):
    with session(tmp_path, None, enabled=False) as api:
        ready = connect(api)
        fields = dict(definition=api.study(), variant=2, target=TARGET,
                      resources=dict(workers=1, wall_time_limit_seconds=3600))
        receipt = quoted(api, api.batch("prepare", **fields))
        first = approval(receipt)
        key = ids(receipt)
        original = api.headers[BATCH]
        assert receipt["review"]["account_sha256"] == operator.account_digest(USER)
        assert receipt["budget"]["allowed"] and first["approved_sha256"]
        changed = api.batch("prepare", **dict(fields, resources=dict(wall_time_limit_seconds=7200)))
        assert changed["review_sha256"] != receipt["review_sha256"]
        assert not changed["budget"]["allowed"]
        settings(api, "disconnect", ready)
        identity.return_value = "alternate@example.invalid"
        other = connect(api, dict(TARGET, project="alternate-study"))
        api.request("/batch/submit", first, status=409)
        settings(api, "disconnect", other)
        identity.return_value = USER
        ready = connect(api)
        api.request("/batch/submit", first, status=409, **{BATCH: original})
        api.request("/batch/submit", first, status=409)
        restored = api.batch("current", jobId=key["jobId"])
        assert restored["state"] == "PREPARED" and ids(restored) == key
        assert approval(restored) != first
        settings(api, "check", ready)
        api.headers[BATCH] = api.request("/batch-capabilities")["session"]
        api.request("/batch/submit", approval(restored), status=409)
        current = api.batch("current", jobId=key["jobId"])
        assert current["budget"]["committed"] == receipt["budget"]["committed"]
        submitted = []
        def submit(self, digest):
            assert self.budget()["approval"] == digest
            submitted.append(digest)
            return self.current()
        monkeypatch.setattr(operator.BatchOperator, "submit", submit)
        api.batch("submit", **approval(current))
        assert len(submitted) == 1
        identity.return_value = "changed@example.invalid"
        api.request("/batch/submit", approval(current), status=409)
        assert not api.request("/cloud/read", {})["connected"]
        assert len(submitted) == 1


def test_failed_readiness_revokes_session(tmp_path, identity, monkeypatch):
    with session(tmp_path, None, enabled=False) as api:
        ready = connect(api)
        monkeypatch.setattr(readiness, "check", lambda target: dict(
            target=target, account=USER, checks=[], ready=False))
        latest = settings(api, "check", ready)
        assert not latest["readiness"]["ready"]
        api.request("/batch/list", {}, status=409)
        api.headers[BATCH] = api.request("/batch-capabilities")["session"]
        api.request("/batch/prepare", dict(definition=api.study(), variant=1, target=TARGET), status=409)
        assert api.batch("list")["jobs"] == []


def test_interrupted_upload_requires_idle_current_journal(tmp_path, monkeypatch):
    from junctionrl.gui import batch
    staging = {"state": "STAGING"}
    latest = [staging]
    monkeypatch.setattr(batch, "_read", lambda path: (None, latest))
    assert not batch._staging_interrupted(tmp_path, staging)
    with batch._lease(tmp_path / "job.sqlite.lock") as acquired:
        assert acquired and not batch._staging_interrupted(tmp_path, staging)
    assert batch._staging_interrupted(tmp_path, staging)
    latest.append({"state": "SUBMISSION_UNKNOWN"})
    assert not batch._staging_interrupted(tmp_path, staging)
