"""Shared save and score schedules, including rounded rollout boundaries."""

import pytest

from junctionrl.experiments.config import load_config, normalize
from junctionrl.experiments.presets import dump_config, get_preset
from junctionrl.experiments.validation_schedule import selected_indices


def test_new_demo_keeps_recovery_saves_and_legacy_plans_keep_every_score():
    demo = get_preset("demo")
    assert demo["validation"] == {"traffic_seeds": [23], "history": {"mode": "final"}}
    assert demo["training"]["checkpoint_every_episodes"] == 2
    assert selected_indices(demo["training"], demo["validation"]["history"], [2, 4, 6]) == [2]
    del demo["validation"]["history"]
    legacy = normalize(demo)
    assert legacy == demo
    for history in (None, {"mode": "all"}):
        assert selected_indices(legacy["training"], history, [2, 4, 6]) == [0, 1, 2]


@pytest.mark.parametrize("retained, selected", [
    ([5, 10, 15, 20, 23], [10, 20, 23]),
    ([7, 13, 19, 25], [13, 25]),  # model at 25 crosses the 20 threshold and final budget
    ([12, 24], [12, 24]),
    ([27], [27]),  # one rollout spans both thresholds
    ([4], [4]),  # a shorter variant can finish before its first regular save
    ([], []),
])
def test_periodic_uses_actual_models_and_includes_final_once(retained, selected):
    training = dict(checkpoint_every_episodes=5, episodes=23 if retained != [4] else 4)
    history = dict(mode="periodic", every_episodes=10)
    indices = selected_indices(training, history, iter(retained))
    assert [retained[index] for index in indices] == selected


def test_preset_override_and_yaml_roundtrip_keep_demand_splits(tmp_path):
    pytest.importorskip("yaml")
    history = dict(mode="periodic", every_episodes=50)
    config = get_preset("demo", dict(training=dict(episodes=1500, checkpoint_every_episodes=5),
                                     validation=dict(history=history, traffic_seeds=[23, 21, 19])))
    path = tmp_path / "periodic.yaml"
    path.write_text(dump_config(config), encoding="utf-8")
    assert load_config(path) == config
    assert config["validation"] == dict(history=history, traffic_seeds=[23, 21, 19])
    assert config["evaluation"]["traffic_seeds"] == [24, 25]
    retained = range(5, 1501, 5)
    assert selected_indices(config["training"], history, retained) == list(range(9, 300, 10))


@pytest.mark.parametrize("history", [
    None, False, "all", {}, {"mode": "unknown"}, {"mode": "all", "every_episodes": 2},
    {"mode": "final", "every_episodes": None}, {"mode": "periodic"}, {"mode": "all", "extra": 1},
    *[{"mode": "periodic", "every_episodes": n} for n in (True, 0, -2, 2.0, "2")],
])
def test_invalid_history_cannot_silently_change_selection(history):
    config = get_preset("demo")
    config["validation"]["history"] = history
    with pytest.raises(ValueError, match=r"validation\.history"):
        normalize(config)


def test_periodic_must_align_with_the_requested_save_interval():
    with pytest.raises(ValueError, match=r"validation\.history\.every_episodes.*training\.checkpoint_every_episodes"):
        get_preset("demo", {"validation": {"history": {"mode": "periodic", "every_episodes": 3}}})


def test_periodic_rejects_invalid_save_interval_in_saved_evidence():
    with pytest.raises(ValueError, match=r"training\.checkpoint_every_episodes"):
        selected_indices({"checkpoint_every_episodes": 0}, {"mode": "periodic", "every_episodes": 2}, [2])


@pytest.mark.parametrize("retained", [[0], [True], [2.0], [2, 2], [4, 2]])
def test_invalid_retained_counts_are_not_silently_sorted_or_coerced(retained):
    with pytest.raises(ValueError, match="strictly increasing"):
        selected_indices(dict(checkpoint_every_episodes=2), {"mode": "final"}, retained)
