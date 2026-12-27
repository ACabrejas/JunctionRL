"""Provider-independent policy architecture and portable validation contracts."""
from copy import deepcopy
import json

import pytest

from junctionrl.experiments.architecture import architecture_capabilities, architecture_settings, edit_architecture
from junctionrl.experiments.config import load_config, normalize
from junctionrl.experiments.presets import get_preset


def draft(name, **options):
    config = get_preset("demo")
    config["algorithm"] = dict(name=name, parameters=dict(policy_kwargs=options))
    return config


def test_capability_defaults_are_independent_and_never_inserted():
    caps = architecture_capabilities()
    assert len(caps) == 13
    assert {name for name, spec in caps.items() if spec["split"]} == {
        "ppo", "a2c", "trpo", "maskable_ppo", "recurrent_ppo"}
    for name, spec in caps.items():
        config = draft(name)
        config["algorithm"]["parameters"].clear()
        algorithm = normalize(config)["algorithm"]
        assert "policy_kwargs" not in algorithm["parameters"]
        assert architecture_settings(algorithm) == spec["defaults"]
        assert spec["defaults"]["net_arch"] == [64, 64]
        assert spec["defaults"]["activation_fn"] == ("tanh" if spec["split"] else "relu")
        assert spec["ortho"] == spec["split"]
        assert spec["recurrent"] == (name == "recurrent_ppo")
    caps["ppo"]["defaults"]["net_arch"].clear()
    assert architecture_capabilities()["ppo"]["defaults"]["net_arch"] == [64, 64]


@pytest.mark.parametrize(("shape", "expected"), [
    (None, [64, 64]), ([], []), ([128, 64], [128, 64]),
    ({"pi": [7]}, {"pi": [7], "vf": []}),
    ([{"vf": [4]}], {"pi": [], "vf": [4]}),
    ({"pi": [128, 64], "vf": [32]}, {"pi": [128, 64], "vf": [32]}),
])
def test_architecture_round_trip_without_legacy_rewrite(tmp_path, shape, expected):
    yaml = pytest.importorskip("yaml")
    doc = draft("ppo", net_arch=shape, activation_fn="leaky_relu", ortho_init=False)
    before = json.dumps(doc)
    path = tmp_path / "network.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    normalized = load_config(path)
    assert normalize(doc) == normalized and json.dumps(doc) == before
    algorithm = normalized["algorithm"]
    assert algorithm["parameters"]["policy_kwargs"]["net_arch"] == shape
    assert architecture_settings(algorithm) == dict(net_arch=expected, activation_fn="leaky_relu", ortho_init=False)


@pytest.mark.parametrize(("name", "options"), [
    ("ppo", dict(net_arch=[True])), ("ppo", dict(net_arch=[8.0])),
    ("ppo", dict(net_arch=[0])), ("ppo", dict(net_arch=[-1])),
    ("ppo", dict(net_arch=[[32]])), ("ppo", dict(net_arch="32,64")),
    ("ppo", dict(net_arch={"pi": [4], "value": []})), ("ppo", dict(net_arch=[{"pi": []}, 8])),
    ("ppo", dict(ortho_init=1)), ("ppo", dict(n_lstm_layers=1)),
    ("ppo", dict(activation_fn="torch.nn.ReLU")), ("ppo", dict(activation_fn={"eval": "relu"})),
    ("ppo", dict(features_extractor_class="custom:Module")), ("ppo", dict(optimizer_class="torch.optim.Adam")),
    ("recurrent_ppo", dict(lstm_hidden_size=0)), ("recurrent_ppo", dict(n_lstm_layers=False)),
    ("recurrent_ppo", dict(shared_lstm=True)), ("recurrent_ppo", dict(lstm_kwargs=dict(batch_first=True))),
    ("recurrent_ppo", dict(shared_lstm=True, enable_critic_lstm=False, share_features_extractor=False)),
    ("dqn", dict(net_arch={"pi": [16], "vf": [8]})), ("discrete_sac", dict(ortho_init=False)),
    ("dqn", dict(share_features_extractor=True)),
    ("qrdqn", dict(n_quantiles=True)), ("rainbow", dict(n_quantiles=8)),
])
def test_reject_incompatible_architecture_before_dispatch(name, options):
    config = draft(name, **options)
    original = deepcopy(config)
    with pytest.raises(ValueError, match="algorithm.parameters.policy_kwargs"):
        normalize(config)
    assert config == original


def test_reset_widths_independently_of_recurrent_controls_and_preserve_siblings():
    base = normalize(draft("recurrent_ppo", shared_lstm=True, enable_critic_lstm=False,
                           optimizer_kwargs={"eps": 1e-6}))["algorithm"]
    initial = deepcopy(base)
    overrides = dict(net_arch=dict(pi=[3], vf=[]), lstm_hidden_size=31, n_lstm_layers=2,
                     activation_fn="silu", ortho_init=False)
    changed = edit_architecture(base, overrides)
    assert architecture_settings(changed) == overrides
    reset = edit_architecture(changed, {"net_arch": None})
    assert architecture_settings(reset) == dict(overrides, net_arch=[64, 64])
    assert edit_architecture(changed, None) == base == initial
    reset["parameters"]["policy_kwargs"]["optimizer_kwargs"].clear()
    assert base == initial
    assert edit_architecture(edit_architecture({"name": "ppo", "parameters": {}},
                             {"activation_fn": "elu"}), None) == {"name": "ppo", "parameters": {}}
    with pytest.raises(ValueError, match="editor"):
        edit_architecture(base, {"optimizer_kwargs": None})


def test_unknown_policy_options_survive_a_width_change():
    algorithm = draft("qrdqn", n_quantiles=8, future_option=[9])["algorithm"]
    result = edit_architecture(algorithm, dict(net_arch=[32]))
    assert result["parameters"]["policy_kwargs"] == dict(n_quantiles=8, future_option=[9], net_arch=[32])
    assert edit_architecture(result, None) == algorithm
    with pytest.raises(ValueError, match="standard network"):
        architecture_settings(dict(name="custom", parameters={}))


@pytest.mark.parametrize("key", ["stage_indices", "observation_profile"])
def test_checkpoint_rejects_equal_width_different_order(key):
    from junctionrl.experiments.architecture import check_checkpoint_architecture, checkpoint_architecture

    config = draft("ppo")
    environment = config["environment"]
    environment.update(stage_indices=[0, 1], observation_profile=dict(
        version=1, history=2, fields=["stage", "remaining_time"]))
    state = dict(architecture=checkpoint_architecture(config))
    check_checkpoint_architecture(config, state)
    if key == "stage_indices":
        environment[key].reverse()
    else:
        environment[key]["fields"].reverse()
    with pytest.raises(ValueError, match="architecture"):
        check_checkpoint_architecture(config, state)


@pytest.mark.parametrize(("name", "options", "reason"), [
    ("ppo", dict(net_arch=[2**53]), "exact JSON"),
    ("recurrent_ppo", dict(n_lstm_layers=2**53 + 1), "exact JSON"),
    ("qrdqn", dict(n_quantiles=2**53), "exact JSON"),
    ("ppo", dict(net_arch=dict(pi=[5], vf=[2**31, 2**30])), "FP32 storage"),
    ("dqn", dict(net_arch=[2**30, 2**31]), "FP32 storage"),
    ("recurrent_ppo", dict(lstm_hidden_size=2**30), "lstm_hidden_size"),
    ("recurrent_ppo", dict(lstm_hidden_size=256, n_lstm_layers=2**45), "n_lstm_layers"),
    ("qrdqn", dict(net_arch=[256], n_quantiles=2**52), "quantiles"),
])
def test_reject_unrepresentable_network_without_mutating_import(name, options, reason):
    document = draft(name, **options)
    original = json.dumps(document)
    with pytest.raises(ValueError, match=reason):
        normalize(document)
    assert json.dumps(document) == original


def test_oversized_categorical_head_rejected_also_by_provider_adapter():
    pytest.importorskip("stable_baselines3")
    from junctionrl.experiments.features import model_parameters

    config = normalize(draft("c51", net_arch=[256]))
    for count, reason in [(2**53, "exact JSON"), (2**52, "atoms or quantiles")]:
        config["algorithm"]["parameters"]["atoms"] = count
        for validate in (normalize, model_parameters):
            with pytest.raises(ValueError, match=reason):
                validate(config)


def test_large_representable_shapes_are_preserved_without_instantiation():
    # Exercise arithmetic only. A representable tensor need not fit the current machine.
    shape = [2**30, 2**30]
    result = normalize(draft("ppo", net_arch=shape))
    assert architecture_settings(result["algorithm"])["net_arch"] == shape


def test_quantile_projection_uses_resolved_number_of_actions():
    # A two-action weight matrix fits FP32 indexing, four or more would overflow.
    # Do not construct either model.
    document = draft("qrdqn", net_arch=[256], n_quantiles=2**51)
    two_actions = dict(kind="single_cross", scenario="single_cross", duration_s=108, reward="queue_sum")
    normalize(dict(document, environment=two_actions))
    with pytest.raises(ValueError, match="FP32 storage"):
        normalize(document)
