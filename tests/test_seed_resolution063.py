"""Seed assignment checks before normalization or study approval."""
from copy import deepcopy

import pytest

from junctionrl.experiments.config import normalize
from junctionrl.experiments.presets import get_preset
from junctionrl.experiments.seeds import resolve_seeds
from junctionrl.sumo import MAX_SEED


def test_legacy_and_explicit_preserve_user_order_without_aliasing():
    config = get_preset("demo")
    config["training"].update(episodes=99, traffic_seeds=[90, 4, 45])
    for policy in (None, {"mode": "explicit"}):
        result, = resolve_seeds([config], policy)
        assert result == config
        result["training"]["traffic_seeds"].clear()
        assert config["training"]["traffic_seeds"] == [90, 4, 45]


def test_uneven_variants_and_repeated_resize_preserve_prefix_and_other_splits():
    policy = dict(mode="automatic", learners=3, validation=4, evaluation=6)
    small = get_preset("demo")
    small["training"].update(episodes=1, traffic_seeds=[MAX_SEED])
    large = deepcopy(small)
    large["training"].update(episodes=10_001, traffic_seeds=[MAX_SEED, 0])
    short, long = resolve_seeds([small, large], policy)
    assert short["training"]["episodes"] == 1
    assert long["training"]["episodes"] == 10_001
    full = long["training"]["traffic_seeds"]
    assert full == short["training"]["traffic_seeds"] and len(set(full)) == 10_001
    assert full[:3] == [MAX_SEED, 0, 1]
    assert short["training"]["policy_seeds"] == [11, 12, 13]
    assert len(short["validation"]["traffic_seeds"]) == 4
    assert len(short["evaluation"]["traffic_seeds"]) == 6
    assert normalize(long) == long
    shrunk, = resolve_seeds([short], policy)
    assert shrunk["training"]["traffic_seeds"] == [MAX_SEED]
    shrunk["training"]["episodes"] = 10_001
    assert resolve_seeds([shrunk], policy) == [long]
    assert small["training"]["traffic_seeds"] == [MAX_SEED]
    full.clear()
    assert len(short["training"]["traffic_seeds"]) == 10_001


def test_missing_anchors_and_range_input():
    config = get_preset("demo")
    del config["training"]["policy_seeds"], config["validation"], config["evaluation"]
    config["training"]["traffic_seeds"] = {"start": 24, "count": 2}
    resolved, = resolve_seeds([config], dict(mode="automatic", learners=2, validation=1, evaluation=3))
    assert resolved["training"]["traffic_seeds"] == list(range(24, 30))
    assert normalize(resolved) == resolved


def test_repeat_set_survives_resize_and_one_manual_replacement():
    draft = get_preset("demo")
    policy = dict(mode="repeat", repeat_every=10)
    draft["training"]["episodes"] = 1500
    resolved, = resolve_seeds([draft], policy)
    original = resolved["training"]["traffic_seeds"].copy()
    assert len(original) == 10 and original[:6] == list(range(101, 107))
    resolved["training"]["episodes"] = 1503
    resolved["training"]["traffic_seeds"][2] = 400
    resized, = resolve_seeds([resolved], policy)
    new = resized["training"]["traffic_seeds"]
    assert new == original[:2] + [400] + original[3:]
    assert [new[i % len(new)] for i in range(1500, 1503)] == [101, 102, 400]
    single, = resolve_seeds([resized], dict(mode="repeat", repeat_every=1))
    assert single["training"]["traffic_seeds"] == [101]


def test_tempe_only_uses_authorized_source_windows():
    config = get_preset("tempe_i744")
    config["training"].update(episodes=1500, traffic_seeds=[31, 30])
    assert resolve_seeds([config], dict(mode="automatic")) == [config]
    result, = resolve_seeds([config], dict(mode="repeat", repeat_every=1))
    assert result["training"]["traffic_seeds"] == [31]
    for policy in (dict(mode="automatic", validation=2), dict(mode="repeat", repeat_every=3)):
        with pytest.raises(ValueError, match="fixed source windows"):
            resolve_seeds([config], policy)
    with pytest.raises(ValueError, match="Tempe"):
        resolve_seeds([config, get_preset("demo")], dict(mode="automatic"))


@pytest.mark.parametrize("policy", [
    {}, {"mode": "other"}, {"mode": "explicit", "learners": 3},
    {"mode": "repeat"}, {"mode": "repeat", "repeat_every": True},
    {"mode": "automatic", "repeat_every": 3}, {"mode": "automatic", "learners": 2.5},
    {"mode": "automatic", "validation": 0}, {"mode": "automatic", "evaluation": 1_000_001},
])
def test_invalid_policy_is_not_silently_ignored(policy):
    with pytest.raises(ValueError):
        resolve_seeds([get_preset("demo")], policy)


def test_conflicting_variants_and_leaked_traffic_rejected_before_overwriting():
    first = get_preset("demo")
    second = deepcopy(first)
    second["training"]["traffic_seeds"].reverse()
    with pytest.raises(ValueError, match="position 1"):
        resolve_seeds([first, second], dict(mode="automatic"))
    first["evaluation"]["traffic_seeds"][1] = 23
    with pytest.raises(ValueError, match="position 2"):
        resolve_seeds([first], dict(mode="automatic"))
