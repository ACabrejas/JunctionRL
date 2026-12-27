"""Provider-free contract tests for the explicit Google Cloud preflight."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from junctionrl.deployment import readiness


ACCOUNT = "operator@example.invalid"
TARGET = dict(project="sample-project", region="europe-west2", bucket="test-bucket",
              service_account="worker@sample-project.iam.gserviceaccount.com",
              image="europe-west2-docker.pkg.dev/sample-project/workers/cpu@sha256:" + "a" * 64)


@pytest.fixture
def sdk(monkeypatch):
    for name in readiness._OVERRIDES:
        monkeypatch.delenv("CLOUDSDK_AUTH_" + name.upper(), raising=False)
    responses = {
        "auth": [{"account": ACCOUNT, "status": "ACTIVE"}],
        "config": {},
        "credential": "",
        "billing": {"projectId": TARGET["project"], "billingEnabled": True},
        "services": [{"config": {"name": service + ".googleapis.com"}}
                     for service in ["batch", "compute", "logging", "artifactregistry", "storage"]],
        "iam": {"email": TARGET["service_account"]},
        "storage": {"name": TARGET["bucket"]},
        "artifacts": {"image_summary": {"fully_qualified_digest": TARGET["image"]}},
        "regions": {"name": TARGET["region"], "status": "UP",
                    "quotas": [{"metric": "CPUS", "limit": 12, "usage": 8}]},
        "project-info": {"quotas": [{"metric": "NETWORKS", "limit": 5, "usage": 0}]},
    }
    calls = []

    def run(argv, **kwargs):
        assert kwargs == dict(check=True, capture_output=True, text=True, timeout=15)
        credential = argv[1:4] == ["config", "get", "auth/credential_file_override"]
        output = "--user-output-enabled" if credential else "--format=json"
        assert argv[0] == "gcloud" and argv[-2:] == ["--quiet", output]
        key = argv[2] if argv[1] == "compute" else argv[1]
        if key != "auth":
            assert "--account=" + ACCOUNT in argv
        if key not in ("auth", "config"):
            assert "--project=" + TARGET["project"] in argv
        calls.append(tuple(arg for arg in argv[1:] if not arg.startswith("--")))
        response = responses["credential" if credential else key]
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(stdout=response if credential else json.dumps(response), stderr="sensitive")

    return SimpleNamespace(run=run, responses=responses, calls=calls)


def test_explicit_inspection_only(sdk):
    result = readiness.check(TARGET, run=sdk.run, workers=3)
    assert result["ready"] and result["account"] == ACCOUNT and result["target"] == TARGET
    assert sdk.calls == [
        ("auth", "list"), ("config", "list", "auth/"),
        ("config", "get", "auth/credential_file_override"),
        ("billing", "projects", "describe", TARGET["project"]), ("services", "list"),
        ("iam", "service-accounts", "describe", TARGET["service_account"]),
        ("storage", "buckets", "describe", "gs://" + TARGET["bucket"]),
        ("artifacts", "docker", "images", "describe", TARGET["image"]),
        ("compute", "regions", "describe", TARGET["region"]),
        ("compute", "project-info", "describe"),
    ]
    unknown = {c["id"] for c in result["checks"] if c["status"] == "unknown"}
    assert {"iam", "storage", "runtime", "capacity", "credits"} <= unknown
    assert all(c["field"] and c["message"] and (c["status"] == "pass" or c["remedy"])
               for c in result["checks"])
    assert "sensitive" not in json.dumps(result)


@pytest.mark.parametrize("target", [dict(TARGET, project="--project=other"), dict(TARGET, bucket="x&y"),
                                    dict(TARGET, image="registry:tag"), dict(TARGET, extra="foo"), {}])
def test_untrusted_fields_never_reach_cli(sdk, target):
    with pytest.raises(ValueError):
        readiness.check(target, run=sdk.run)
    assert sdk.calls == []


def test_invalid_worker_count_never_reaches_cli(sdk):
    with pytest.raises(ValueError):
        readiness.check(TARGET, run=sdk.run, workers=True)
    assert sdk.calls == []


@pytest.mark.parametrize("name", ["access_token", "access_token_file", "impersonate_service_account",
                                  "credential_file_override", "disable_credentials"])
def test_override_cannot_change_effective_account(name, sdk, monkeypatch):
    sdk.responses["config"] = {"auth": {name: "sensitive"}}
    result = readiness.check(TARGET, run=sdk.run)
    assert not result["ready"] and result["account"] is None and len(sdk.calls) == 2
    assert "sensitive" not in json.dumps(result)
    monkeypatch.setenv("CLOUDSDK_AUTH_" + name.upper(), "sensitive")
    with pytest.raises(ValueError, match="overrides"):
        readiness.active_account(run=sdk.run)
    assert len(sdk.calls) == 2


@pytest.mark.parametrize("key,response", [
    ("auth", []), ("auth", [{"status": "ACTIVE", "account": "a&b@example.invalid"}]),
    ("auth", FileNotFoundError("sensitive")), ("config", None),
    ("billing", {"projectId": TARGET["project"], "billingEnabled": False}),
    ("billing", {"projectId": TARGET["project"], "billingEnabled": "false"}),
    ("services", [{"config": {"name": "compute.googleapis.com"}}]),
    ("iam", {"email": TARGET["service_account"], "disabled": True}),
    ("storage", subprocess.TimeoutExpired("sensitive", 15)),
    ("storage", subprocess.CalledProcessError(1, "sensitive", stderr="sensitive")),
    ("artifacts", {"image_summary": {"fully_qualified_digest": TARGET["image"], "digest": "wrong"}}),
    ("regions", {"name": TARGET["region"], "status": "UP", "quotas": []}),
    ("project-info", {"quotas": [{"metric": "CPUS_ALL_REGIONS", "usage": 1, "limit": 2}]}),
    ("project-info", {"quotas": [{"metric": "CPUS_ALL_REGIONS", "usage": -1, "limit": 8}]}),
])
def test_negative_or_unreadable_required_check_blocks_without_diagnostics(sdk, key, response):
    sdk.responses[key] = response
    result = readiness.check(TARGET, run=sdk.run)
    assert not result["ready"] and "sensitive" not in json.dumps(result)
    assert any(c["blocking"] and c["status"] != "pass" and c["remedy"] for c in result["checks"])


def test_e2_uses_shared_regional_pool_and_rounds_up_to_machine_size(sdk):
    result = readiness.check(TARGET, run=sdk.run, workers=5)
    assert not result["ready"]
    assert any(c["id"] == "region" and c["status"] == "fail" and "8 E2" in c["message"]
               for c in result["checks"])


@pytest.mark.parametrize("config", [
    {"credential_file_override": "sensitive"}, {"auth": {}, "access_token_file": "sensitive"},
    {"auth": []}, {"unexpected": {}},
])
def test_followup_rejects_unexpected_config_shape(sdk, config):
    sdk.responses["config"] = config
    result = readiness.check(TARGET, run=sdk.run)
    assert not result["ready"] and result["account"] is None and len(sdk.calls) == 2
    assert "sensitive" not in json.dumps(result)


@pytest.mark.parametrize("value", ["sensitive", subprocess.CalledProcessError(1, "sensitive"),
                                   subprocess.TimeoutExpired("sensitive", 15)])
def test_followup_separate_persistent_override_read(sdk, value):
    sdk.responses["credential"] = value
    result = readiness.check(TARGET, run=sdk.run)
    assert not result["ready"] and result["account"] is None and len(sdk.calls) == 3
    assert "sensitive" not in json.dumps(result)


@pytest.mark.parametrize("extra,expected", [
    ({}, True), ({"registry": "europe-west2-docker.pkg.dev", "repository": "workers"}, True),
    ({"digest": "sha256:" + "b" * 64}, False), ({"registry": "elsewhere.pkg.dev"}, False),
    ({"repository": "elsewhere"}, False), ({"name": "other"}, False),
    ({"fully_qualified_digest": TARGET["image"].replace("/cpu@", "/other@")}, False),
    ({"fully_qualified_digest": None}, False),
])
def test_followup_digest_only_and_conflicts(sdk, extra, expected):
    sdk.responses["artifacts"] = {"image_summary": {"digest": TARGET["image"].split("@")[1], **extra}}
    result = readiness.check(TARGET, run=sdk.run)
    assert result["ready"] is expected
    assert sdk.calls[2] == ("config", "get", "auth/credential_file_override")
    assert ("artifacts", "docker", "images", "describe", TARGET["image"]) in sdk.calls


def test_followup_missing_digest_stays_unknown(sdk):
    sdk.responses["artifacts"] = {"image_summary": {"repository": "workers"}}
    result = readiness.check(TARGET, run=sdk.run)
    assert not result["ready"]
    assert any(c["id"] == "image" and c["status"] == "unknown" for c in result["checks"])
