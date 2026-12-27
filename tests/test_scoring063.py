"""Synthetic model files and instrumented validation only. Never dispatch a simulator."""
from types import SimpleNamespace

import pytest

from junctionrl.experiments import runner, scoring
from junctionrl.experiments.presets import get_preset
from junctionrl.experiments.storage import model_digest, read_json, write_json


@pytest.fixture
def study(tmp_path, monkeypatch):
    config = get_preset("demo")
    config["training"].update(episodes=23, checkpoint_every_episodes=5, policy_seeds=[33, 9])
    config["validation"].update(traffic_seeds=[23, 19], history=dict(mode="periodic", every_episodes=10))
    config["algorithm"]["parameters"].update(n_steps=32, batch_size=16)
    current = dict(lane_occupancy_unit="fraction", packages={"junctionrl": "fixture"})
    final = {}
    for seed in config["training"]["policy_seeds"]:
        policy = tmp_path / "policies" / str(seed)
        history = []
        for episode, decisions in zip([5, 10, 16, 21, 24], [64, 128, 192, 256, 288], strict=True):
            name = f"episode-{episode:06}-abcd"
            history.append(name)
            path = policy / "checkpoints" / name
            path.mkdir(parents=True)
            (path / "model.zip").write_bytes(f"{seed}/{episode}".encode())
            write_json(path / "state.json", dict(completed_episodes=episode, decisions=decisions,
                       episodes=list(range(episode)), model_sha256=model_digest(path)))
        write_json(policy / "latest.json", dict(checkpoint=history[-1], history=history))
        final[seed] = path

    calls, loads = [], []

    def load(model, device):
        loads.append(model)
        return model.read_text()

    def measure(env, traffic, model):
        assert traffic in [23, 19]
        calls.append((model, traffic))
        return dict(scheduled=10, arrived=8, routes_sha256=f"{traffic:064x}", model=model)

    monkeypatch.setattr(runner, "ALGORITHMS", {"ppo": SimpleNamespace(load=load)})
    monkeypatch.setattr(runner, "learned_metrics", measure)
    monkeypatch.setattr(runner, "runtime", lambda: current)
    monkeypatch.setattr(scoring, "runtime", lambda: current)
    monkeypatch.setattr(runner, "train", lambda *_: pytest.fail("Unexpected training"))
    monkeypatch.setattr(runner, "baseline_metrics", lambda *_: pytest.fail("Unexpected evaluation"))

    def save():
        write_json(tmp_path / "manifest.json", dict(schema_version=1, config=config, runtime=current))

    save()
    return SimpleNamespace(run=tmp_path, config=config, runtime=current, calls=calls, loads=loads,
                           final=final, save=save, measure=measure)


@pytest.mark.parametrize(("history", "positions"), [
    (None, [5, 10, 16, 21, 24]),
    ({"mode": "all"}, [5, 10, 16, 21, 24]),
    ({"mode": "final"}, [24]),
    ({"mode": "periodic", "every_episodes": 10}, [10, 21, 24]),
])
def test_final_measured_once_and_history_uses_actual_positions(study, history, positions):
    validation = study.config["validation"]
    if history:
        validation["history"] = history
    else:
        del validation["history"]
    study.save()
    runner._measure(study.run, study.config, "validation", study.runtime)
    assert len(study.calls) == 4
    before = (study.run / "validation.json").read_bytes()
    assert scoring.preview_validation(study.run)["remaining"] == 4 * (len(positions) - 1)
    runner.validate_checkpoints(study.run)
    assert (study.run / "validation.json").read_bytes() == before
    rows = read_json(study.run / "checkpoint-validation.json")
    assert ("history" in rows) == ("selected_checkpoints" in rows) == bool(history)
    if history:
        assert rows["history"] == history
        for seed in ("33", "9"):
            assert rows["selected_checkpoints"][seed] == [f"episode-{n:06}-abcd" for n in positions]
    assert [(r["policy_seed"], r["completed_episodes"], r["traffic_seed"]) for r in rows["pairs"]] == [
        (seed, position, draw) for seed in [33, 9] for position in positions for draw in [23, 19]]
    assert len(study.calls) == len(set(study.calls)) == 4 * len(positions)
    assert len(study.loads) == 2 * len(positions)
    progress = scoring.score_progress(study.run)
    assert progress["state"] == "completed" and progress["reused"] == 4
    assert progress["completed"] == progress["total"] == len(study.calls)
    assert not (study.run / "evaluation.json").exists()


@pytest.mark.parametrize("phase", ["final", "history"])
def test_retry_only_missing_pairs_after_interruption(study, monkeypatch, phase):
    def final():
        runner._measure(study.run, study.config, "validation", study.runtime)

    if phase == "history":
        final()
    already = len(study.calls)

    def interrupt(*args):
        if len(study.calls) == already + 1:
            raise KeyboardInterrupt
        return study.measure(*args)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "learned_metrics", interrupt)
        with pytest.raises(KeyboardInterrupt):
            if phase == "history":
                runner.validate_checkpoints(study.run)
            else:
                final()
    progress = scoring.score_progress(study.run)
    assert progress["state"] == "failed" and progress["completed"] == already + 1
    assert progress["trafficSeed"] == 19 and progress["policySeed"] == 33
    assert progress["checkpointEpisode"] == (10 if phase == "history" else 24)
    assert scoring.preview_validation(study.run)["remaining"] == 12 - already - 1
    if phase == "final":
        final()
    runner.validate_checkpoints(study.run)
    assert len(study.calls) == len(set(study.calls)) == 12
    assert scoring.score_progress(study.run)["reused"] == (5 if phase == "history" else 4)
    runner.validate_checkpoints(study.run)
    assert len(study.calls) == 12 and scoring.score_progress(study.run)["reused"] == 12


@pytest.mark.parametrize("fault", ["missing", "model", "checksum", "swap"])
def test_fail_closed_on_model_or_receipt_drift(study, fault):
    runner._measure(study.run, study.config, "validation", study.runtime)
    first, second, *_ = (study.run / "validation-cache").glob("*/pairs/*.json")
    model = study.final[9] / "model.zip"
    if fault == "missing":
        model.unlink()
    elif fault == "model":
        model.write_bytes(b"changed")
    elif fault == "checksum":
        receipt = read_json(first)
        receipt["metrics"]["arrived"] -= 1
        write_json(first, receipt)
    else:
        first.write_bytes(second.read_bytes())
    assert not scoring.preview_validation(study.run)["ready"]
    with pytest.raises((OSError, ValueError)):
        runner.validate_checkpoints(study.run)
    assert len(study.calls) == 4 and len(study.loads) == 2


def test_change_of_runtime_or_manifest_prevents_reuse(study):
    runner._measure(study.run, study.config, "validation", study.runtime)
    assert scoring.preview_validation(study.run)["completed"] == 4
    study.runtime["platform"] = "different"
    assert scoring.preview_validation(study.run)["completed"] == 0
    del study.runtime["platform"]
    study.config["environment"]["decision_s"] = 3
    study.save()
    assert scoring.preview_validation(study.run)["completed"] == 0


def test_reopened_overlap_stops_before_validation(study):
    study.config["validation"]["traffic_seeds"] = study.config["evaluation"]["traffic_seeds"]
    study.save()
    assert "disjoint" in scoring.preview_validation(study.run)["reasons"][0]
    with pytest.raises(ValueError, match="disjoint"):
        runner.validate_checkpoints(study.run)
    assert not study.loads and not study.calls


def test_changed_model_blocks_resume_and_evaluation(study, monkeypatch):
    (study.final[9] / "model.zip").write_bytes(b"changed")
    monkeypatch.setattr(runner, "make_environment", lambda *_: pytest.fail("Unexpected environment"))
    with pytest.raises(ValueError, match="Model changed"):
        runner._measure(study.run, study.config, "evaluation", study.runtime)
    study.config["training"]["episodes"] = 25
    with pytest.raises(ValueError, match="Model changed"):
        runner._train_policy(study.run, study.config, 9, study.runtime)
    assert not study.loads and not study.calls


def test_failed_publication_keeps_pairs_but_does_not_claim_completion(study, monkeypatch):
    def fail(path, value):
        if path.name == "checkpoint-validation.json":
            raise OSError("write refused")
        write_json(path, value)

    runner._measure(study.run, study.config, "validation", study.runtime)
    with monkeypatch.context() as patch:
        patch.setattr(runner, "write_json", fail)
        with pytest.raises(OSError, match="write refused"):
            runner.validate_checkpoints(study.run)
    assert scoring.score_progress(study.run)["state"] == "pairs_complete"
    assert scoring.preview_validation(study.run)["remaining"] == 0
    runner.validate_checkpoints(study.run)
    assert scoring.score_progress(study.run)["state"] == "completed"
    assert len(study.calls) == 12
