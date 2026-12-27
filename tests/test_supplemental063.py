"""Synthetic retrospective scoring. No deserialization, training or SUMO calls."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import shutil

import pytest

from junctionrl import experiments
from junctionrl.experiments import scoring, supplemental
from junctionrl.experiments.presets import get_preset
from junctionrl.experiments.storage import read_json, write_json


@pytest.fixture
def saved(tmp_path, monkeypatch):
    config = get_preset("demo")
    config["validation"]["traffic_seeds"] = [23, 19]
    packages = {p: "1" for p in ("torch", "gymnasium", "stable-baselines3", "numpy", "libsumo")}
    runtime = dict(packages=packages, sumo_backend="libsumo", lane_occupancy_unit="fraction")
    monkeypatch.setattr(supplemental, "runtime", lambda: runtime)
    write_json(tmp_path / "manifest.json", dict(schema_version=1, config=config, runtime=runtime))
    for name in ("report.json", "evaluation.json", "validation.json", "checkpoint-validation.json"):
        (tmp_path / name).write_bytes(b"existing evidence")
    learner = tmp_path / "policies" / "11"
    history = []
    for count in (2, 4, 6):
        name = f"episode-{count:06}-f"
        history.append(name)
        path = learner / "checkpoints" / name
        path.mkdir(parents=True)
        model = f"synthetic {count}".encode()
        (path / "model.zip").write_bytes(model)
        write_json(path / "state.json", dict(episodes=list(range(count)), completed_episodes=count,
                   decisions=12 * count, runtime=runtime, model_sha256=sha256(model).hexdigest()))
    write_json(learner / "latest.json", dict(checkpoint=history[-1], history=history))
    calls = []

    def measure(env, traffic, model):
        calls.append((model, traffic))
        return dict(scheduled=10, arrived=5, routes_sha256=f"{traffic:064x}")

    loads = []
    def load(path, *, device):
        loads.append(Path(path))
        return Path(path).parent.name

    runner = SimpleNamespace(ALGORITHMS={"ppo": SimpleNamespace(load=load)}, learned_metrics=measure,
                             _device=lambda cfg: "cpu")
    monkeypatch.setattr(experiments, "runner", runner, raising=False)
    return SimpleNamespace(run=tmp_path, learner=learner, calls=calls, loads=loads, runner=runner,
                           runtime=runtime, last=path)


def test_legacy_occupancy_scale_blocks_only_affected_scores(saved):
    state_path = saved.last / "state.json"
    state = read_json(state_path)
    del state["runtime"]["lane_occupancy_unit"]
    write_json(state_path, state)
    selection = dict(policy_seed=11, latest=True)
    assert scoring.preview_scores(saved.run, selection)["ready"]

    path = saved.run / "manifest.json"
    document = read_json(path)
    document["config"]["training"]["recording"] = {"profile": "diagnostic"}
    write_json(path, document)
    preview = scoring.preview_scores(saved.run, selection)
    assert not preview["ready"] and any("occupancy scale" in reason for reason in preview["reasons"])
    assert not saved.loads


def test_preview_selection_and_denied_authority(saved):
    run = saved.run
    latest = dict(policy_seed=11, latest=True)
    plan = scoring.preview_scores(run, latest)
    assert plan["ready"] and plan["trustRequired"]
    assert plan["availableEpisodes"] == [2, 4, 6] and plan["selectedEpisodes"] == [6]
    assert plan["trafficSeeds"] == [23, 19]
    assert plan["remaining"] == plan["total"] == 2
    chosen = dict(policy_seed=11, episodes=[6, 2])
    assert scoring.preview_scores(run, chosen)["selectedEpisodes"] == [6, 2]
    assert not scoring.preview_scores(run, dict(policy_seed=11, episodes=[3]))["ready"]
    assert not (run / "supplemental").exists()
    with pytest.raises(ValueError, match="trust"):
        scoring.score_checkpoints(run, latest, approve=plan["requestId"], trust=1)
    with pytest.raises(ValueError, match="approval"):
        scoring.score_checkpoints(run, chosen, approve=plan["requestId"], trust=True)
    assert not saved.loads and not saved.calls


@pytest.mark.parametrize("selector", [
    {"latest": 1}, {"episodes": []}, {"episodes": [2, 2]}, {"episodes": [True]},
    {"start": 2, "end": 6, "stride": 0}, {"latest": True, "episodes": [2]},
    {"latest": True, "traffic_seeds": [24]}, {"latest": True, "policy_seed": True},
])
def test_invalid_selection_never_loads_a_model(saved, selector):
    with pytest.raises(ValueError):
        scoring.preview_scores(saved.run, {"policy_seed": 11, **selector})
    assert not saved.loads


@pytest.mark.parametrize("fault", ["version", "missing", "substitution", "changed-runtime", "manifest", "legacy"])
def test_model_and_runtime_invalidation(saved, fault):
    selection = dict(policy_seed=11, latest=True)
    model = saved.last / "model.zip"
    if fault == "legacy":
        state = read_json(saved.last / "state.json")
        del state["model_sha256"]
        write_json(saved.last / "state.json", state)
    key = scoring.preview_scores(saved.run, selection)["requestId"]
    if fault == "version":
        saved.runtime["packages"]["torch"] = "2"
    elif fault == "missing":
        model.unlink()
    elif fault == "changed-runtime":
        saved.runtime["python"] = "different"
    elif fault == "manifest":
        path = saved.run / "manifest.json"
        data = read_json(path)
        data["config"]["validation"]["traffic_seeds"].reverse()
        write_json(path, data)
    else:
        model.write_bytes(b"replacement")
    updated = scoring.preview_scores(saved.run, selection)
    if fault in ("version", "missing", "substitution"):
        assert not updated["ready"] and updated["reasons"]
    assert updated["requestId"] != key
    with pytest.raises(ValueError):
        scoring.score_checkpoints(saved.run, selection, approve=key, trust=True)
    assert not saved.loads


def test_score_recovery_originals_unchanged_and_offline_verification(saved, monkeypatch):
    run = saved.run
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    choice = dict(policy_seed=11, start=2, end=6, stride=2)
    preview = scoring.preview_scores(run, choice)
    assert preview["selectedEpisodes"] == [2, 6]
    key = preview["requestId"]
    real = saved.runner.learned_metrics

    def interrupt(*args):
        if saved.calls:
            raise KeyboardInterrupt
        return real(*args)

    saved.runner.learned_metrics = interrupt
    with pytest.raises(KeyboardInterrupt):
        scoring.score_checkpoints(run, choice, approve=key, trust=True)
    retry = scoring.preview_scores(run, choice)
    assert retry["requestId"] == key and retry["remaining"] == 3
    saved.runner.learned_metrics = real
    result = scoring.score_checkpoints(run, choice, approve=key, trust=True)
    assert [t for _, t in saved.calls] == [23, 19, 23, 19]
    assert [p["completed_episodes"] for p in result["pairs"]] == [2, 2, 6, 6]
    assert result["remaining"] == 0 and result["completed"] == 4
    assert all(p.read_bytes() == b for p, b in before.items())
    assert scoring.score_checkpoints(run, choice, approve=key, trust=True) == result
    assert len(saved.calls) == 4 and len(saved.loads) == 3
    monkeypatch.setattr(supplemental, "runtime", lambda: pytest.fail("Read invoked current runtime"))
    moved = run.parent / (run.name + "-copy")
    shutil.copytree(run, moved)
    assert scoring.read_scores(moved, key) == result
    output = moved / "supplemental" / key / "scores.json"
    forged = read_json(output)
    forged["pairs"][0]["metrics"]["arrived"] = 9
    write_json(output, forged)
    with pytest.raises(ValueError, match="disagree"):
        scoring.read_scores(moved, key)
    with pytest.raises(ValueError):
        scoring.read_scores(moved, "../" + key)


def test_refuse_linked_metadata_before_model_loading(saved):
    pointer = saved.learner / "latest.json"
    (saved.run / "alias").hardlink_to(pointer)
    with pytest.raises(ValueError, match="Unsafe"):
        scoring.preview_scores(saved.run, dict(policy_seed=11, latest=True))
    assert not saved.loads


@pytest.mark.parametrize("selector", [{"latest": True}, {"start": 2, "end": 6}, {"episodes": [4]}])
def test_completed_selection_survives_resumed_training(saved, selector):
    pointer = saved.learner / "latest.json"
    full = read_json(pointer)
    earlier = full["history"][:-1]
    write_json(pointer, dict(checkpoint=earlier[-1], history=earlier))
    choice = dict(policy_seed=11, **selector)
    key = scoring.preview_scores(saved.run, choice)["requestId"]
    result = scoring.score_checkpoints(saved.run, choice, approve=key, trust=True)
    assert result["availableEpisodes"] == [2, 4]
    write_json(pointer, full)
    assert scoring.read_scores(saved.run, key) == result
    plan = scoring.preview_scores(saved.run, choice)
    assert plan["ready"] and plan["availableEpisodes"] == [2, 4, 6]
    if "episodes" in selector:
        assert plan["requestId"] == key
        assert scoring.score_checkpoints(saved.run, choice, approve=key, trust=True) == result
    else:
        assert plan["requestId"] != key
        with pytest.raises(ValueError, match="approval"):
            scoring.score_checkpoints(saved.run, choice, approve=key, trust=True)
    assert len(saved.calls) == result["total"]


@pytest.mark.parametrize("fault", ["truncated", "changed", "history"])
def test_corrupt_publication_blocks_preview_and_retry(saved, fault):
    choice = dict(policy_seed=11, latest=True)
    key = scoring.preview_scores(saved.run, choice)["requestId"]
    result = scoring.score_checkpoints(saved.run, choice, approve=key, trust=True)
    output = saved.run / "supplemental" / key / "scores.json"
    if fault == "truncated":
        output.write_bytes(b"{")
    else:
        if fault == "changed":
            result["pairs"][0]["metrics"]["arrived"] += 1
        else:
            result["availableEpisodes"] = [4, 6]
        write_json(output, result)
    plan = scoring.preview_scores(saved.run, choice)
    assert not plan["ready"] and "Restore" in plan["reasons"][0]
    assert str(output) in plan["reasons"][0]
    with pytest.raises(ValueError, match="Restore"):
        scoring.score_checkpoints(saved.run, choice, approve=key, trust=True)
    assert len(saved.calls) == 2


def test_result_write_failure_does_not_publish_completed(saved, monkeypatch):
    choice = dict(policy_seed=11, latest=True)
    key = scoring.preview_scores(saved.run, choice)["requestId"]

    def fail_write(path, data):
        assert path.name == "scores.json"
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(supplemental, "write_json", fail_write)
        with pytest.raises(OSError, match="disk full"):
            scoring.score_checkpoints(saved.run, choice, approve=key, trust=True)
    assert scoring.score_progress(saved.run, key)["state"] == "pairs_complete"
    with monkeypatch.context() as patch:
        def fail_finish(*args):
            raise OSError("interrupted finish")

        patch.setattr(scoring, "finish_progress", fail_finish)
        with pytest.raises(OSError, match="interrupted finish"):
            scoring.score_checkpoints(saved.run, choice, approve=key, trust=True)
    assert scoring.read_scores(saved.run, key)["remaining"] == 0
    assert scoring.score_progress(saved.run, key)["state"] == "pairs_complete"
    scoring.score_checkpoints(saved.run, choice, approve=key, trust=True)
    assert scoring.score_progress(saved.run, key)["state"] == "completed"
    assert len(saved.calls) == 2
