"""Offline quote inputs and shared study adapter. Never start a worker or contact Google."""
from hashlib import sha256
import json
import subprocess

import pytest

from junctionrl.deployment import budget, study
from junctionrl.deployment.resources import review_resources, review_workload
from junctionrl.experiments.config import normalize
from junctionrl.experiments.presets import get_preset
from junctionrl.gui import batch


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected external command")
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr("junctionrl.deployment.operator._gcloud", forbidden)


@pytest.mark.parametrize("limit", [0, True, 1.5, "900", 1_209_601])
def test_duration_is_bounded_and_integral(limit):
    with pytest.raises(ValueError, match="limit"):
        review_resources("batch", 1, wall_time_limit_seconds=limit)


def test_batch_duration_does_not_extend_slurm():
    assert review_resources("slurm", 1)["wall_time_limit_seconds"] == 900
    with pytest.raises(ValueError, match="only for Batch"):
        review_resources("slurm", 1, wall_time_limit_seconds=901)
    for limit in (1, 1_209_600):
        review = review_resources("batch", 1, wall_time_limit_seconds=limit, estimated_wall_seconds=limit)
        assert any(f"{limit}-second" in message for message in review["warnings"])


def test_long_run_scratch_and_repeated_metadata_are_distinct_from_validation():
    config = get_preset("demo")
    config["training"].update(episodes=1500, checkpoint_every_episodes=5)
    config["validation"].update(history=dict(mode="periodic", every_episodes=50), traffic_seeds=[7, 8, 9])
    resources = review_resources("batch", 1, estimated_output_bytes=1_000_000_000, minimum_free_bytes=100,
                                 estimated_wall_seconds=10_068, wall_time_limit_seconds=14_400)
    assert not any("scheduler limit" in message for message in resources["warnings"])
    work = review_workload(normalize(config), resources)
    assert work["saved_checkpoints_per_learner"] == 300
    assert work["checkpoint_episode_rows_minimum"] == 225_750
    assert work["validation_pairs"] == 90 and work["additional_validation_pairs"] == 87
    assert work["estimated_scratch_bytes"] == 2_000_000_000 + (512 << 20)
    assert work["staged_scratch_bytes"] == 3_000_000_000 + (512 << 20)
    assert work["metadata_sensitivity_bytes"] == 564_375_000
    assert work["replay_files"] == 0
    risk = work["warnings"][0]
    for phrase in ("illustrative 2,500", "225,750", "64 MiB", "shorter matching pilot", "save frequency"):
        assert phrase in risk
    assert work["retrieval"] == dict(max_download_bytes=10**9, max_expanded_bytes=4 * 10**9,
                                     max_metadata_bytes=64 << 20, max_members=100_000)
    assert any("download limit" in message for message in work["warnings"])
    assert any("297 bytes" in message for message in work["warnings"])


def test_unknown_exposure_stays_unknown_and_workers_are_bounded():
    config = get_preset("demo")
    config["environment"] = dict(kind="single_cross", scenario="single_cross", duration_s=10, reward="queue_sum")
    config["training"].pop("recording", None)
    config["validation"]["history"] = dict(mode="all")
    config = normalize(config)
    work = review_workload(config, review_resources("batch", 1))
    for key in ("total_simulated_seconds", "validation_pairs", "estimated_scratch_bytes",
                "saved_checkpoints_per_learner", "checkpoint_episode_rows_minimum",
                "metadata_sensitivity_bytes", "staged_scratch_bytes", "training_calls"):
        assert work[key] is None
    with pytest.raises(ValueError, match="learner count"):
        review_workload(config, review_resources("batch", 2))


def test_agent_actions_are_explicit_and_replay_is_local(tmp_path, monkeypatch):
    calls = []

    def local(server, action, data):
        calls.append(action)
        assert server.batch_account is None
        return dict(review=dict(attempt="jr-test"), approved_sha256="accepted")

    monkeypatch.setattr(batch, "dispatch", local)
    for action in ("connect", "quote", "settings", "trust", "transport"):
        with pytest.raises(ValueError, match="Unsupported"):
            study.dispatch(tmp_path, action, {})
    for action in ("submit", "cancel", "refresh", "retrieve", "archives"):
        with pytest.raises(ValueError, match="live"):
            study.dispatch(tmp_path, action, dict(live=1))
    assert calls == []
    body = dict(jobId="job", attemptId="jr-test", approved_sha256="accepted", live=True)
    assert study.dispatch(tmp_path, "submit", body)["approved_sha256"] == "accepted"
    assert calls == ["current"]
    assert study.dispatch(tmp_path, "archives", dict(jobId="job", attemptId="jr-test", live=True))
    assert calls == ["current", "archives"]



def test_second_variant_quote_binds_exact_workload_and_duration(tmp_path, monkeypatch):
    from copy import deepcopy
    from junctionrl.gui.execution import canonical, capabilities
    from test_deployment_operator import TARGET

    yaml = pytest.importorskip("yaml")
    selected = get_preset("demo")
    selected["environment"]["decision_s"] = 6
    selected["training"].update(episodes=5, policy_seeds=[11, 29], checkpoint_every_episodes=1,
                                traffic_seeds=[101, 103, 105, 102, 104])
    selected["validation"].update(traffic_seeds=[23, 37], history=dict(mode="periodic", every_episodes=2))
    selected["evaluation"]["traffic_seeds"] = [25, 24]
    selected = normalize(selected)
    first = deepcopy(selected)
    first["environment"]["decision_s"] = 9
    content = dict(format="junctionrl.workbench.definition", version=1,
                   packageVersion=capabilities()["version"], configs=[first, selected])
    key = sha256(canonical(content).encode()).hexdigest()
    configs = content.pop("configs")
    definition = dict(content, definitionId=key, seedMode="explicit", execution="planning-only",
                      variants=[dict(config=config) for config in configs])
    resources = dict(workers=2, wall_time_limit_seconds=3600, estimated_wall_seconds=3000,
                     minimum_free_bytes=1200, estimated_output_bytes=10000)
    monkeypatch.setattr("junctionrl.deployment.readiness.active_account", lambda: "test@example.invalid")
    request = dict(target=TARGET, definition=definition, variant=2, resources=resources, live=True)
    receipt = study.dispatch(tmp_path, "prepare", request)
    review = receipt["review"]
    assert review["definition_id"] == key and review["variant"] == 2
    files = review["files"]
    assert yaml.safe_load(files["config.yaml"]) == selected
    plan = json.loads(files["plan.json"])
    assert plan["input_sha256"] == sha256(files["config.yaml"].encode()).hexdigest()
    assert sha256(files["plan.json"].encode()).hexdigest() in files["run.sh"]
    assert plan["resolved"] == selected and plan["workers"] == 2
    assert "train --config config.yaml --run results --workers 2" in files["run.sh"]
    work = plan["resources"]["workload"]
    assert work["saved_checkpoints_per_learner"] == 5 and work["learners"] == work["workers"] == 2
    assert work["validation_pairs"] == 12 and work["reused_final_pairs"] == 4
    assert work["additional_validation_pairs"] == work["evaluation_episodes"] == 8
    assert work["total_simulated_seconds"] == 30 * 108
    assert work["estimated_scratch_bytes"] == 20_000 + (512 << 20)
    assert not any("Retrieval risk" in message for message in work["warnings"])
    assert review["job"]["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "3600s"
    budget.configure(tmp_path, enabled=True, currency="EUR", limit="5")
    budget.quote(tmp_path, review_sha256=receipt["review_sha256"], amount="2", currency="EUR",
                 assumptions="Two workers, one hour including archive publication")
    current = study.dispatch(tmp_path, "current", dict(jobId=review["job_id"]))
    assert current["budget"]["estimated"] == "2" and current["budget"]["approval"]
    resources["wall_time_limit_seconds"] += 1
    changed = study.dispatch(tmp_path, "prepare", request)
    assert changed["review_sha256"] != receipt["review_sha256"]
    assert changed["budget"]["estimated"] is None and changed["budget"]["approval"] is None
    with pytest.raises(ValueError, match="Approval"):
        study.dispatch(tmp_path, "submit", dict(jobId=changed["review"]["job_id"], live=True,
                       attemptId=changed["review"]["attempt"], approved_sha256=current["budget"]["approval"]))


def test_unbound_review_cannot_submit_even_with_a_quote(tmp_path, monkeypatch):
    def current_only(server, action, data):
        assert action == "current"
        return dict(review=dict(attempt="jr-test"), budget=dict(allowed=True, approval="approval"))

    monkeypatch.setattr(batch, "dispatch", current_only)
    with pytest.raises(ValueError, match="Prepare again"):
        study.dispatch(tmp_path, "submit", dict(jobId="job", attemptId="jr-test",
                                              approved_sha256="approval", live=True))


def test_off_policy_replay_and_diagnostics_scale_with_learners_without_changing_plan():
    config = get_preset("demo")
    config["algorithm"] = dict(name="dqn", parameters=dict(buffer_size=100_000, train_freq=4))
    config["training"].update(episodes=500, checkpoint_every_episodes=10, policy_seeds=[3, 9, 15])
    config["training"].pop("recording", None)
    config = normalize(config)
    resources = review_resources("batch", 2, estimated_output_bytes=64_000_000, minimum_free_bytes=10**9)
    before = json.dumps([config, resources])
    work = review_workload(config, resources)
    assert before == json.dumps([config, resources])
    assert work["replay_files"] == 150
    assert work["training_calls"] == 3 * (500 * 12 // 4 - 128 // 4)
    assert work["checkpoint_episode_rows_minimum"] == 38_250
    assert work["estimated_scratch_bytes"] == 1_128_000_000
    assert work["staged_scratch_bytes"] == 1_192_000_000
    warnings = " ".join(work["warnings"])
    assert "replay buffer (150 files)" in warnings and "diagnostics.jsonl" in warnings
    assert "third copy" in warnings and "recording off" in warnings
    config["validation"]["history"] = dict(mode="all")
    all_scores = review_workload(config, resources)
    assert all_scores["validation_pairs"] > work["validation_pairs"]
    for key in ("metadata_sensitivity_bytes", "replay_files", "training_calls"):
        assert all_scores[key] == work[key]


def test_minimal_recording_prompts_measurement_without_small_run_metadata_alarm():
    config = get_preset("demo")
    config["training"]["recording"]["profile"] = "minimal"
    work = review_workload(normalize(config), review_resources("batch", 1))
    messages = " ".join(work["warnings"])
    assert "Minimal recording" in messages and "same reward" in messages
    assert "Retrieval risk" not in messages and work["replay_files"] == 0
