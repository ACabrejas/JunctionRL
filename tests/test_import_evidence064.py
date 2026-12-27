"""Offline worker provenance checks on synthetic archives, with no model loading."""

import json

import pytest

from junctionrl.deployment import evidence
from junctionrl.deployment.operator import verify_archive
from junctionrl.experiments.receipts import _REQUIRED
from test_cloud04_evidence import ATTEMPT, RUN, _archive, _sweep_bundle


@pytest.mark.parametrize("name", ["manifest", "validation", "checkpoint-validation", "evaluation"])
def test_declared_worker_version_matches_approved_plan(name):
    plan = {"junctionrl_version": "0.6.4"}
    documents = {f"task-first/run/{name}.json": {"runtime": {"packages": {"junctionrl": "0.6.4"}}}}
    evidence.check_worker_runtime(plan, "task-first/run/", documents)
    plan["junctionrl_version"] = "0.6.3"
    with pytest.raises(ValueError, match="Worker runtime"):
        evidence.check_worker_runtime(plan, "task-first/run/", documents)


def test_archived_episode_trace_matches_reviewed_traffic_even_with_fresh_checksums():
    files, documents = _sweep_bundle()
    training = documents[RUN + "manifest.json"]["config"]["training"]
    seed = training["policy_seeds"][0]
    key = RUN + f"policies/{seed}/checkpoints/episode-000002-abcd/state.json"
    rows = [dict(episode=i, traffic_seed=draw) for i, draw in enumerate(training["traffic_seeds"], 1)]
    documents[key]["episodes"] = rows
    verify_archive(_archive(files, documents), files, ATTEMPT)
    rows[1]["traffic_seed"] = rows[0]["traffic_seed"]
    with pytest.raises(ValueError, match="schedule at episode 2"):
        verify_archive(_archive(files, documents), files, ATTEMPT)


def test_repeat_wrap_and_rollout_overshoot_preserve_exact_seed_type_and_order():
    training = dict(traffic_seeds=[1, 17], episodes=2)
    rows = [dict(episode=i, traffic_seed=seed) for i, seed in enumerate([1, 17, 1], 1)]
    state = dict(completed_episodes=3, episodes=rows)
    evidence._check_episode_trace(training, state)
    rows[-1]["traffic_seed"] = True
    with pytest.raises(ValueError, match="episode 3"):
        evidence._check_episode_trace(training, state)
    del rows[-1]["traffic_seed"]
    with pytest.raises(ValueError, match="episode 3"):
        evidence._check_episode_trace(training, state)
    for row in rows:
        row.pop("traffic_seed", None)
    evidence._check_episode_trace(training, state)


@pytest.mark.parametrize(("fault", "reason"), [
    ("validation", "admission_fraction"), ("count", "validation count"), ("config", "Manifest differs"),
])
def test_worker_evidence_rejects_contradictions_with_fresh_checksums(fault, reason):
    files, documents = _sweep_bundle()
    if fault == "validation":
        pair = documents[RUN + "validation.json"]["pairs"][0]
        next(iter(pair["policies"].values()))["admission_fraction"] = 1
    elif fault == "count":
        documents[RUN + "report.json"]["checkpoint_validation_rows"] = 0
    else:
        # Change integer 1 into JSON true without mutating the shared sweep definition.
        manifest = json.loads(json.dumps(documents[RUN + "manifest.json"]))
        manifest["config"]["training"]["checkpoint_every_episodes"] = True
        documents[RUN + "manifest.json"] = manifest
    with pytest.raises(ValueError, match=reason):
        verify_archive(_archive(files, documents), files, ATTEMPT)


def test_receipt_requires_declared_evidence_version_and_all_comparison_hashes():
    hashes = dict.fromkeys(_REQUIRED, "a" * 64)
    receipt = dict(schema_version=1, evidence_version=1, sha256=hashes.copy())
    documents = {"report-checksums.json": receipt, "report.json": {}}
    with pytest.raises(ValueError, match="evidence version"):
        evidence.check_report_checksums("", documents, hashes)
    documents["report.json"]["evidence_version"] = 1
    hashes["comparison.csv"] = "b" * 64
    with pytest.raises(ValueError, match="Missing report checksums"):
        evidence.check_report_checksums("", documents, hashes)


def test_approved_package_version_checked_during_archive_import():
    files, documents = _sweep_bundle()
    expected = json.loads(files["plan.json"])["junctionrl_version"]
    evaluation = documents[RUN + "evaluation.json"]
    evaluation["runtime"] = dict(packages=dict(junctionrl=expected))
    verify_archive(_archive(files, documents), files, ATTEMPT)
    evaluation["runtime"]["packages"]["junctionrl"] = expected + ".different"
    with pytest.raises(ValueError, match="Worker runtime"):
        verify_archive(_archive(files, documents), files, ATTEMPT)
