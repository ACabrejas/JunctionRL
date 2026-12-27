"""Exercise the real policy adapter and trusted local reload without training or SUMO."""

import json

import pytest

gym = pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

import numpy as np

from junctionrl.experiments.algorithms import REGISTRY
from junctionrl.experiments.config import normalize
from junctionrl.experiments.features import model_parameters
from junctionrl.experiments.presets import get_preset


class _SpacesOnly(gym.Env):
    observation_space = gym.spaces.Box(0, np.array([90, 90, 2, 45, 6, 2, 1], dtype=np.float32))
    action_space = gym.spaces.Discrete(3)


@pytest.mark.parametrize("name,activation,layer", [
    ("ppo", "relu", torch.nn.ReLU),
    ("a2c", "leaky_relu", torch.nn.LeakyReLU),
    ("trpo", "tanh", torch.nn.Tanh),
    ("recurrent_ppo", "gelu", torch.nn.GELU),
    ("maskable_ppo", "elu", torch.nn.ELU),
    ("dqn", "silu", torch.nn.SiLU),
    ("qrdqn", "tanh", torch.nn.Tanh),
    ("double_dqn", "elu", torch.nn.ELU),
    ("dueling_dqn", "gelu", torch.nn.GELU),
    ("double_dueling_dqn", "leaky_relu", torch.nn.LeakyReLU),
    ("c51", "silu", torch.nn.SiLU),
    ("rainbow", "tanh", torch.nn.Tanh),
    ("discrete_sac", "elu", torch.nn.ELU),
])
def test_architecture_survives_prediction_and_reload(tmp_path, name, activation, layer):
    spec = REGISTRY[name]
    if spec.model.startswith("sb3_contrib:"):
        pytest.importorskip("sb3_contrib")
    options = dict(activation_fn=activation)
    parameters = dict(policy_kwargs=options)
    if spec.off_policy:
        parameters["buffer_size"] = 32
        options["net_arch"] = [7, 5]
    else:
        options.update(net_arch=dict(pi=[7, 5], vf=[6]), ortho_init=name != "a2c")
    if spec.recurrent:
        options.update(lstm_hidden_size=9, n_lstm_layers=2)
    draft = get_preset("demo")
    draft["algorithm"] = dict(name=name, inputs="raw" if name == "dqn" else "traffic_v1", parameters=parameters)
    config = normalize(draft)
    original = json.dumps(config, sort_keys=True)
    cls = spec.resolve()
    env = _SpacesOnly()
    model = cls(spec.policy, env, device="cpu", **model_parameters(config))
    assert json.dumps(config, sort_keys=True) == original
    policy = model.policy
    if spec.off_policy:
        net = policy.quantile_net.quantile_net if name == "qrdqn" else policy.q_net.q_net
        assert isinstance(net[1], layer) and isinstance(net[3], layer)
        if name == "discrete_sac":
            for critic in policy.q_net.critics:
                assert isinstance(critic[1], layer) and isinstance(critic[3], layer)
                assert critic[0].weight is not net[0].weight
    else:
        pi, vf = policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net
        assert isinstance(pi[1], layer) and isinstance(pi[3], layer) and isinstance(vf[1], layer)
        assert (policy.action_net.in_features, policy.value_net.in_features) == (5, 6)
        assert policy.ortho_init is options["ortho_init"]
        if policy.ortho_init:
            # SB3 uses gain sqrt(2) for hidden weights and 0.01 for the action head.
            for weight, gain_squared in ((pi[0].weight, 2.0), (policy.action_net.weight, 0.0001)):
                torch.testing.assert_close(weight @ weight.T, torch.eye(len(weight)) * gain_squared)
    if spec.recurrent:
        for memory in (policy.lstm_actor, policy.lstm_critic):
            assert isinstance(memory, torch.nn.LSTM)
            assert (memory.hidden_size, memory.num_layers) == (9, 2)
        assert pi[0].in_features == vf[0].in_features == 9

    observation = np.array([5, 4, 0, 5, 2, 1, .5], dtype=np.float32)
    mask = dict(action_masks=np.array([False, True, False])) if spec.masked else {}
    action, state = model.predict(observation, deterministic=True, **mask)
    assert env.action_space.contains(action)
    if spec.masked:
        assert action == 1
    path = tmp_path / "model.zip"
    model.save(path)
    restored = cls.load(path, device="cpu")
    assert restored.policy.activation_fn is layer
    assert restored.policy.net_arch == options["net_arch"]
    replayed, memory = restored.predict(observation, deterministic=True, **mask)
    np.testing.assert_array_equal(replayed, action)
    if spec.recurrent:
        assert state[0].shape == (2, 1, 9)
        np.testing.assert_allclose(memory, state)
    torch.testing.assert_close(restored.policy.state_dict(), policy.state_dict())
