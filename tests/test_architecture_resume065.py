"""Check portable architecture bindings with opaque model bytes and no learner or simulator."""
from types import SimpleNamespace

import pytest

from junctionrl.experiments import runner, scoring, storage, supplemental
from junctionrl.experiments.architecture import checkpoint_architecture
from junctionrl.experiments.presets import get_preset


@pytest.fixture
def saved(tmp_path, monkeypatch):
    config = get_preset("demo")
    config["training"].pop("recording", None)
    config["training"]["episodes"] = 4
    config["algorithm"]["parameters"]["policy_kwargs"] = dict(
        net_arch=dict(pi=[32, 16], vf=[64]), activation_fn="elu", ortho_init=False,
    )
    runtime = dict(lane_occupancy_unit="fraction", sumo_backend="libsumo",
                   packages=dict.fromkeys(["libsumo", "numpy", "gymnasium", "stable-baselines3", "torch"], "1"))
    monkeypatch.setattr(supplemental, "runtime", lambda: runtime)
    monkeypatch.setattr(scoring, "runtime", lambda: runtime)
    monkeypatch.setattr(runner, "runtime", lambda: runtime)
    monkeypatch.setattr(runner, "_continue", lambda *_: pytest.fail("Unexpected learner dispatch"))
    monkeypatch.setattr(runner, "ALGORITHMS", {})
    directory = storage.policy_directory(tmp_path, 11)
    env = SimpleNamespace(completed=0, episode_decisions=0)
    callback = runner.TrainingCheckpoints(directory, "ppo", config["training"], env, None, runtime, None,
                                          architecture=checkpoint_architecture(config))
    paths = []
    try:
        for count in (2, 4):
            env.completed = count
            callback.records = list(range(count))
            callback.model = SimpleNamespace(num_timesteps=count * 12, device="cpu",
                                             save=lambda path: path.write_bytes(b"opaque"))
            callback._save_if_due()
            path, state = storage.latest_checkpoint(directory)
            assert state["architecture"]["policy_kwargs"] == config["algorithm"]["parameters"]["policy_kwargs"]
            paths.append(path)
    finally:
        callback.diagnostics.close()
    storage.write_json(tmp_path / "manifest.json", dict(schema_version=1, config=config, runtime=runtime))
    return tmp_path, paths


@pytest.mark.parametrize("change", [
    {"net_arch": {"pi": [32, 16], "vf": [128]}},
    {"activation_fn": "tanh"},
    {"ortho_init": 0},  # JSON false and 0 compare equal as Python values.
])
def test_resume_rejects_changed_manifest_before_any_learner_starts(saved, change):
    run, _ = saved
    document = storage.manifest(run)
    config = document["config"]
    config["training"].update(policy_seeds=[99, 11], episodes=6)
    config["algorithm"]["parameters"]["policy_kwargs"].update(change)
    storage.write_json(run / "manifest.json", document)
    with pytest.raises(ValueError, match="architecture"):
        runner.resume(run, workers=2)
    assert not storage.policy_directory(run, 99).exists()


def test_complete_run_refuses_mismatch_before_loading_or_reusing_scores(saved):
    run, (_, final) = saved
    state = storage.read_json(final / "state.json")
    state["architecture"]["inputs"] = "raw"
    storage.write_json(final / "state.json", state)
    with pytest.raises(ValueError, match="architecture"):
        runner.evaluate(run)
    with pytest.raises(ValueError, match="architecture"):
        runner.validate_checkpoints(run)
    with pytest.raises(ValueError, match="architecture"):
        storage.select_checkpoint(run, storage.manifest(run)["config"])


def test_identical_policy_is_compatible_but_mismatched_provider_options_are_not(saved):
    run, (first, _) = saved
    config = storage.manifest(run)["config"]
    assert storage.select_checkpoint(run, config, checkpoint=first.name) == (first, 11)
    config["algorithm"]["parameters"]["policy_kwargs"]["share_features_extractor"] = False
    with pytest.raises(ValueError, match="architecture"):
        storage.select_checkpoint(run, config, checkpoint=first.name)


def test_retrospective_checks_only_selected_models_and_keeps_legacy_readable(saved, monkeypatch):
    run, (first, final) = saved
    state = storage.read_json(first / "state.json")
    state["architecture"]["name"] = "other"
    storage.write_json(first / "state.json", state)
    # Final-only validation is unaffected by an unselected historical model.
    assert scoring.preview_validation(run)["ready"]
    selection = dict(policy_seed=11, episodes=[2])
    refused = scoring.preview_scores(run, selection)
    assert not refused["ready"] and "architecture" in refused["reasons"][0]
    document = storage.manifest(run)
    document["config"]["validation"]["history"] = dict(mode="all")
    storage.write_json(run / "manifest.json", document)
    assert not scoring.preview_validation(run)["ready"]
    for checkpoint in (first, final):
        state = storage.read_json(checkpoint / "state.json")
        del state["architecture"]
        storage.write_json(checkpoint / "state.json", state)
    assert scoring.preview_validation(run)["ready"]
    assert scoring.preview_scores(run, selection)["ready"]
    monkeypatch.setattr(runner, "_continue", lambda run, config, workers: config)
    assert runner.resume(run) == document["config"]
