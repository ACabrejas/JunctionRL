"""Round-trip architecture settings through both offline CPU deployment targets."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from junctionrl.deployment import build_plan
from junctionrl.experiments.config import load_config, normalize
from junctionrl.experiments.network_preview import network_preview
from test_deployment import training


@pytest.mark.parametrize("learner,policy,extra", [
    ("ppo", None, "experiment"),
    ("ppo", {"normalize_images": False}, "experiment"),
    ("ppo", {"net_arch": None}, "experiment"),
    ("ppo", {"net_arch": [{"pi": [32], "vf": [64]}]}, "experiment"),
    ("ppo", {"net_arch": {"pi": [128, 64], "vf": [32]}, "activation_fn": "tanh",
             "ortho_init": False, "normalize_images": False}, "experiment"),
    ("dqn", {"net_arch": [128, 64, 32], "activation_fn": "elu"}, "experiment"),
    ("recurrent_ppo", {"net_arch": [64], "activation_fn": "silu", "ortho_init": True,
                       "lstm_hidden_size": 96, "n_lstm_layers": 2}, "advanced"),
])
def test_architecture_survives_offline_export(tmp_path, learner, policy, extra):
    yaml = pytest.importorskip("yaml")
    config = training()
    config["algorithm"]["name"] = learner
    parameters = config["algorithm"]["parameters"]
    if learner == "dqn":
        del parameters["n_steps"]
    if policy is not None:
        parameters["policy_kwargs"] = deepcopy(policy)
    config["training"].update(policy_seeds=[13, 11], traffic_seeds=[101, 103, 105, 102, 104, 106])
    config["validation"] = {"traffic_seeds": [37, 23], "history": {"mode": "periodic", "every_episodes": 4}}
    config["evaluation"]["traffic_seeds"] = [25, 24]

    original = deepcopy(config)
    reviewed = normalize(config)
    for phase in ("training", "validation", "evaluation"):
        assert reviewed[phase]["traffic_seeds"] == original[phase]["traffic_seeds"]
    assert reviewed["training"]["policy_seeds"] == [13, 11]
    assert reviewed["training"]["checkpoint_every_episodes"] == 2
    assert reviewed["validation"]["history"] == original["validation"]["history"]
    bundles = [build_plan(config, target=target) for target in ("batch", "slurm")]
    assert config == original
    assert bundles[0]["config.yaml"] == bundles[1]["config.yaml"]
    payload = bundles[0]["config.yaml"].encode("utf-8")
    assert yaml.safe_load(payload) == original
    path = tmp_path / "config.yaml"
    path.write_bytes(payload)
    assert load_config(path) == reviewed

    settings = reviewed["algorithm"]["parameters"]
    if policy is None:
        assert "policy_kwargs" not in settings
    else:
        assert settings["policy_kwargs"] == policy
    expected_network = network_preview(reviewed)
    input_digest = sha256(payload).hexdigest()
    for bundle in bundles:
        plan = json.loads(bundle["plan.json"])
        assert plan["resolved"] == reviewed
        assert plan["network"] == expected_network
        assert plan["required_extra"] == extra
        assert plan["input_sha256"] == input_digest
        assert sha256(bundle["plan.json"].encode("utf-8")).hexdigest() in bundle["run.sh"]
