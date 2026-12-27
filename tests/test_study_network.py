"""Study-level architecture controls without training or launching workers."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from junctionrl import study
from junctionrl.study_network import expand, matched
from junctionrl.study_results import _return_samples


def test_training_samples_preserve_endpoints_and_legacy_omissions():
    assert not _return_samples([1, 2, 3])
    assert not _return_samples([{"episode": 1}])
    rows = [{"episode": n, "return": -n} for n in range(1, 202)]
    trace = _return_samples(rows)
    assert len(trace) == 100
    assert trace[0] == {"episode": 1, "value": -1}
    assert trace[-1] == {"episode": 201, "value": -201}


def example():
    return json.loads((Path(__file__).parents[1] / "examples/configs/networks.json").read_text(encoding="utf8"))


def test_architecture_example_and_explicit_replay(tmp_path):
    pytest.importorskip("yaml")
    request = example()
    request["seedPolicy"] = {"mode": "automatic", "learners": 3}
    original = deepcopy(request)
    plan = study.preview(tmp_path, request)
    assert request == original
    assert plan["matchedArchitectures"]
    assert len(plan["networks"]) == len(plan["yamlDigests"]) == 4
    assert len(set(plan["yamlDigests"])) == 4
    assert all(row["total_trainable_parameters"] > 0 for row in plan["networks"])
    configs = [v["config"] for v in plan["definition"]["variants"]]
    for config, shape in zip(configs, request["networkArchitectures"], strict=True):
        assert config["algorithm"]["parameters"]["policy_kwargs"] == dict(net_arch=shape, activation_fn="tanh")
        assert len(config["training"]["policy_seeds"]) == 3
        assert study._seeds(config) == study._seeds(configs[0])
    replay = dict(request, configs=configs)
    del replay["networkArchitectures"], replay["seedPolicy"]
    assert study.preview(tmp_path, replay)["studyId"] == plan["studyId"]


def test_matching_accounts_for_effective_branches_and_other_factors():
    base = example()["configs"]
    variants = expand(base, [[32], {"pi": [32], "vf": [32]}])
    assert not matched(variants)
    variants[1]["algorithm"]["parameters"]["policy_kwargs"]["net_arch"]["vf"] = [16]
    assert matched(variants)
    for section, key, value in (("algorithm", "inputs", "raw"), ("training", "checkpoint_every_episodes", 37),
                                ("validation", "history", {"mode": "all"})):
        altered = deepcopy(variants)
        altered[1][section][key] = value
        assert not matched(altered)
    variants[1]["algorithm"]["parameters"]["gamma"] = 0.4
    assert not matched(variants)


def test_invalid_shortcut_never_discards_a_base_shape(tmp_path):
    request = example()
    base = request["configs"]
    for shapes in ([], [[64]], None, [[32], None], [[2]] * 7):
        with pytest.raises(ValueError, match="networkArchitectures"):
            expand(base, shapes)
    with pytest.raises(ValueError, match="one base"):
        expand(base * 2, [[64], [32]])
    with pytest.raises(ValueError, match="distinct"):
        study.preview(tmp_path, dict(request, networkArchitectures=[[64], {"pi": [64], "vf": [64]}]))
    base[0]["algorithm"]["parameters"]["policy_kwargs"]["net_arch"] = [128]
    with pytest.raises(ValueError, match="without net_arch"):
        expand(base, [[64], [32]])
