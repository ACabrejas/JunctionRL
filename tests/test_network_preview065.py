"""Independent tensor-count parity, RNG isolation, and unknown-form checks for network_preview."""

from copy import deepcopy
import json
import os
import random
import subprocess
import sys

import pytest

gym = pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")

import numpy as np

from junctionrl.experiments.algorithms import ALGORITHMS, REGISTRY
from junctionrl.experiments.config import normalize
from junctionrl.experiments.features import model_parameters
from junctionrl.experiments.network_preview import MAX_SAFE_JS_INTEGER, network_preview
from junctionrl.experiments.presets import get_preset


class _SpaceOnlyEnv(gym.Env):
    """Minimal synthetic env matching exact observation/action spaces without launching SUMO."""

    def __init__(self, preview: dict, *, kind: str, stages: int | None = None):
        raw_dim = preview["raw_input_dim"]
        high = np.full(raw_dim, 100.0, dtype=np.float32)
        if kind == "junction" and stages is not None:
            high[-5] = float(stages - 1)
            high[-2] = float(stages - 1)
        elif kind == "corridor":
            for idx in range(0, raw_dim - 1, 12):
                high[idx + 9:idx + 12] = np.array([60.0, 5.0, 5.0], dtype=np.float32)
        self.observation_space = gym.spaces.Box(np.zeros(raw_dim, dtype=np.float32), high, dtype=np.float32)
        action = preview["action_space"]
        if action["type"] == "discrete":
            self.action_space = gym.spaces.Discrete(action["dims"][0])
        else:
            self.action_space = gym.spaces.MultiDiscrete(action["dims"])

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}

    def action_masks(self):
        if isinstance(self.action_space, gym.spaces.Discrete):
            return np.ones(self.action_space.n, dtype=bool)
        return np.ones(sum(self.action_space.nvec), dtype=bool)


def _config(algorithm_name: str, *, kind="junction", scenario="protected_cross",
            inputs="traffic_v1", policy_kwargs=None, extra_params=None,
            stage_indices=None, observation_profile=None):
    environment = dict(kind=kind, scenario=scenario, duration_s=60)
    if kind == "junction":
        environment["decision_s"] = 3
        environment["reward"] = "queue_sum"
        if scenario == "tempe_i744":
            environment["demand"] = "tempe_observed"
            environment["decision_s"] = 1
        if stage_indices is not None:
            environment["stage_indices"] = list(stage_indices)
        if observation_profile is not None:
            environment["observation_profile"] = deepcopy(observation_profile)
    elif kind == "corridor":
        environment["reward"] = "network"
    else:
        environment["reward"] = "queue_sum"

    params = dict(extra_params or {})
    if policy_kwargs is not None:
        params["policy_kwargs"] = deepcopy(policy_kwargs)

    if scenario == "tempe_i744":
        tempe = get_preset("tempe_i744")
        training_seeds = tempe["training"]["traffic_seeds"]
        val_seeds = tempe["validation"]["traffic_seeds"]
        eval_seeds = tempe["evaluation"]["traffic_seeds"]
    else:
        training_seeds, val_seeds, eval_seeds = [101, 102], [201], [301]

    return normalize(dict(
        environment=environment,
        algorithm=dict(name=algorithm_name, device="cpu", inputs=inputs, parameters=params),
        training=dict(episodes=2, checkpoint_every_episodes=2, policy_seeds=[11], traffic_seeds=training_seeds),
        validation=dict(traffic_seeds=val_seeds),
        evaluation=dict(traffic_seeds=eval_seeds),
    ))


def _instantiate_and_count(config: dict, preview: dict):
    """Instantiate the real provider policy (no training) and count unique trainable & target tensors."""
    name = config["algorithm"]["name"]
    spec = REGISTRY[name]
    model_cls = ALGORITHMS[name]
    stages = preview["action_space"]["dims"][0] if config["environment"]["kind"] == "junction" else None
    env = _SpaceOnlyEnv(preview, kind=config["environment"]["kind"], stages=stages)
    params = model_parameters(config)
    model = model_cls(spec.policy, env, device="cpu", seed=11, **params)

    seen = set()
    trainable = 0
    target = 0
    for param_name, param in model.policy.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        if param_name.startswith(("q_net_target.", "quantile_net_target.")):
            target += param.numel()
        elif param.requires_grad:
            trainable += param.numel()

    opt_seen = set()
    opt_params = 0
    for group in model.policy.optimizer.param_groups:
        for param in group["params"]:
            if id(param) not in opt_seen:
                opt_seen.add(id(param))
                opt_params += param.numel()
    return trainable, opt_params, target


def test_network_preview_imports_no_heavy_backends_and_preserves_rng():
    # Subprocess verifies zero accidental torch/SB3/gymnasium/SUMO imports.
    code = (
        "import json, sys; "
        "from junctionrl.experiments.presets import get_preset; "
        "from junctionrl.experiments.network_preview import MAX_SAFE_JS_INTEGER, network_preview; "
        "res = network_preview(get_preset('research')); "
        "assert res['exact'] is True and res['total_trainable_parameters'] > 0; "
        "banned = {'torch', 'stable_baselines3', 'sb3_contrib', 'gymnasium', 'traci', 'libsumo'}; "
        "loaded = banned & set(sys.modules); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'; "
        "json.dumps(res, allow_nan=False)"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stderr

    # Zero config mutation and zero RNG advancement.
    cfg = get_preset("research")
    snapshot = deepcopy(cfg)
    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    py_state = random.getstate()
    np_state = np.random.get_state()
    th_state = torch.get_rng_state()

    preview = network_preview(cfg)
    assert cfg == snapshot
    assert random.getstate() == py_state
    assert np.array_equal(np.random.get_state()[1], np_state[1])
    assert torch.equal(torch.get_rng_state(), th_state)
    assert json.loads(json.dumps(preview, allow_nan=False)) == preview


@pytest.mark.parametrize("algorithm_name", sorted(REGISTRY))
def test_all_registered_algorithms_default_and_empty_match_real_tensors(algorithm_name):
    for policy_kwargs in (None, dict(net_arch=[])):
        cfg = _config(algorithm_name, policy_kwargs=policy_kwargs)
        preview = network_preview(cfg)
        assert preview["exact"] is True
        trainable, opt_params, target = _instantiate_and_count(cfg, preview)
        assert preview["total_trainable_parameters"] == trainable == opt_params
        assert preview["excluded_target_parameters"] == target
        assert preview["summary_text"] and preview["diagram_text"]
        assert json.loads(json.dumps(preview, allow_nan=False)) == preview


@pytest.mark.parametrize("algorithm_name", ["ppo", "a2c", "trpo", "maskable_ppo", "recurrent_ppo"])
@pytest.mark.parametrize("policy_kwargs, expected_preset", [
    (dict(net_arch=[32, 32], activation_fn="tanh"), "small"),
    (dict(net_arch=[64, 64], activation_fn="relu", ortho_init=False), "medium"),
    (dict(net_arch=[128, 128], activation_fn="leaky_relu"), "large"),
    (dict(net_arch=[128, 64, 32], activation_fn="elu"), "deep"),
    (dict(net_arch=dict(pi=[32], vf=[128, 64]), activation_fn="gelu"), "custom"),
    (dict(net_arch=dict(pi=[48]), activation_fn="silu"), "custom"),
    (dict(net_arch=dict(vf=[48])), "custom"),
    (dict(net_arch=[dict(pi=[32], vf=[64])]), "custom"),
    (dict(net_arch=None, share_features_extractor=False, optimizer_kwargs=dict(eps=1e-5)), "default"),
])
def test_actor_critic_shapes_activations_and_split_branches_match_tensors(algorithm_name, policy_kwargs, expected_preset):
    cfg = _config(algorithm_name, scenario="arterial_cross", policy_kwargs=policy_kwargs)
    preview = network_preview(cfg)
    assert preview["exact"] is True
    assert preview["preset"] == expected_preset
    assert preview["independent_weights"] is True
    trainable, opt_params, target = _instantiate_and_count(cfg, preview)
    assert preview["total_trainable_parameters"] == trainable == opt_params
    assert preview["excluded_target_parameters"] == target == 0


@pytest.mark.parametrize("policy_kwargs, expected_shared, expected_proj", [
    (dict(lstm_hidden_size=32, n_lstm_layers=1, net_arch=[16]), False, False),
    (dict(lstm_hidden_size=64, n_lstm_layers=2, net_arch=dict(pi=[32], vf=[])), False, False),
    (dict(lstm_hidden_size=48, n_lstm_layers=2, shared_lstm=True, enable_critic_lstm=False, net_arch=[32]), True, False),
    (dict(lstm_hidden_size=48, n_lstm_layers=1, shared_lstm=False, enable_critic_lstm=False, net_arch=[32]), False, True),
])
def test_recurrent_ppo_lstm_variants_and_shared_parameter_accounting(policy_kwargs, expected_shared, expected_proj):
    cfg = _config("recurrent_ppo", scenario="urban_t", policy_kwargs=policy_kwargs)
    preview = network_preview(cfg)
    assert preview["exact"] is True
    assert preview["recurrent"]["shared"] is expected_shared
    assert preview["recurrent"]["critic_projection"] is expected_proj
    if expected_shared:
        assert preview["shared_parameters"] == preview["recurrent"]["actor_parameters"]
    else:
        assert preview["shared_parameters"] == 0
    trainable, opt_params, target = _instantiate_and_count(cfg, preview)
    assert preview["total_trainable_parameters"] == trainable == opt_params
    assert target == 0


@pytest.mark.parametrize("algorithm_name, policy_kwargs, extra_params", [
    ("dqn", dict(net_arch=[128, 64, 32], activation_fn="silu"), None),
    ("double_dqn", dict(net_arch=[32, 32], activation_fn="gelu"), None),
    ("dueling_dqn", dict(net_arch=[64, 32], activation_fn="tanh"), None),
    ("double_dueling_dqn", dict(net_arch=[128, 64], activation_fn="elu"), None),
    ("qrdqn", dict(net_arch=[64, 32], n_quantiles=50, activation_fn="leaky_relu"), None),
    ("c51", dict(net_arch=[64, 32], activation_fn="relu"), dict(atoms=21)),
    ("rainbow", dict(net_arch=[64, 32], activation_fn="tanh"), dict(atoms=21)),
    ("discrete_sac", dict(net_arch=[32, 32], activation_fn="tanh"), None),
])
def test_off_policy_heads_noisy_dueling_quantiles_and_sac_match_tensors(algorithm_name, policy_kwargs, extra_params):
    cfg = _config(algorithm_name, scenario="arterial_cross", policy_kwargs=policy_kwargs, extra_params=extra_params)
    preview = network_preview(cfg)
    assert preview["exact"] is True
    if algorithm_name in ("dueling_dqn", "double_dueling_dqn", "rainbow"):
        assert preview["shared_trunk"] is not None
        assert preview["shared_parameters"] == preview["shared_trunk"]["parameters"] > 0
    if algorithm_name == "rainbow":
        assert preview["noisy_heads"] is True and preview["atoms"] == 21
    if algorithm_name == "qrdqn":
        assert preview["quantiles"] == 50
    if algorithm_name == "discrete_sac":
        assert preview["independent_weights"] is True and len(preview["branches"]) == 3
    trainable, opt_params, target = _instantiate_and_count(cfg, preview)
    assert preview["total_trainable_parameters"] == trainable == opt_params
    assert preview["excluded_target_parameters"] == target == trainable


@pytest.mark.parametrize("kwargs, expected_raw, expected_encoded, expected_action", [
    (dict(kind="single_cross", scenario="single_cross", inputs="traffic_v1"), 6, 6, dict(type="discrete", dims=[2], total_outputs=2)),
    (dict(kind="single_cross", scenario="arterial_lanes", inputs="raw"), 6, 6, dict(type="discrete", dims=[2], total_outputs=2)),
    (dict(kind="junction", scenario="urban_t", inputs="traffic_v1"), 10, 14, dict(type="discrete", dims=[3], total_outputs=3)),
    (dict(kind="junction", scenario="protected_cross", inputs="raw"), 19, 19, dict(type="discrete", dims=[8], total_outputs=8)),
    (dict(kind="junction", scenario="protected_cross", inputs="traffic_v1", stage_indices=[0, 1, 2, 3]), 19, 25, dict(type="discrete", dims=[4], total_outputs=4)),
    (dict(kind="junction", scenario="five_leg", inputs="traffic_v1"), 23, 45, dict(type="discrete", dims=[12], total_outputs=12)),
    (dict(kind="junction", scenario="tempe_i744", inputs="traffic_v1"), 22, 28, dict(type="discrete", dims=[4], total_outputs=4)),
    (dict(kind="junction", scenario="arterial_cross", inputs="raw",
          observation_profile=dict(version=1, fields=["queues", "stage", "remaining_time"], history=4)),
     40, 40, dict(type="discrete", dims=[4], total_outputs=4)),
    (dict(kind="junction", scenario="arterial_cross", inputs="raw",
          observation_profile=dict(version=1, fields=["stage", "remaining_time"], history=3)),
     6, 6, dict(type="discrete", dims=[4], total_outputs=4)),
    (dict(kind="corridor", scenario="tee", inputs="traffic_v1"), 13, 13, dict(type="multi_discrete", dims=[2], total_outputs=2)),
    (dict(kind="corridor", scenario="pair", inputs="traffic_v1"), 25, 25, dict(type="multi_discrete", dims=[2, 2], total_outputs=4)),
    (dict(kind="corridor", scenario="arterial3", inputs="raw"), 37, 37, dict(type="multi_discrete", dims=[2, 2, 2], total_outputs=6)),
])
def test_environment_encodings_and_action_spaces_match_tensors(kwargs, expected_raw, expected_encoded, expected_action):
    cfg = _config("ppo", policy_kwargs=dict(net_arch=[32, 32], activation_fn="tanh"), **kwargs)
    preview = network_preview(cfg)
    assert preview["exact"] is True
    assert preview["raw_input_dim"] == expected_raw
    assert preview["input_dim"] == expected_encoded
    assert preview["action_space"] == expected_action
    trainable, opt_params, target = _instantiate_and_count(cfg, preview)
    assert preview["total_trainable_parameters"] == trainable == opt_params
    assert target == 0


def test_honest_unknowns_on_custom_or_unsupported_forms():
    base = _config("ppo")

    def mutated(**alg_changes):
        cfg = deepcopy(base)
        cfg["algorithm"].update(alg_changes)
        return cfg

    def with_kwargs(name, kwargs):
        cfg = deepcopy(base)
        cfg["algorithm"]["name"] = name
        cfg["algorithm"]["parameters"] = dict(policy_kwargs=kwargs)
        return cfg

    cases = [
        mutated(name="custom_extension_agent"),
        with_kwargs("ppo", dict(features_extractor_class="my.Extractor")),
        with_kwargs("ppo", dict(features_extractor_kwargs=dict(width=32))),
        with_kwargs("ppo", dict(unknown_policy_option=True)),
        with_kwargs("ppo", dict(use_sde=True)),
        with_kwargs("ppo", dict(activation_fn="prelu")),
        with_kwargs("ppo", dict(net_arch=[64, dict(pi=[32], vf=[32])])),
        with_kwargs("ppo", dict(net_arch=[True])),
        with_kwargs("ppo", dict(net_arch=[0])),
        with_kwargs("dqn", dict(net_arch=dict(pi=[32], vf=[32]))),
        with_kwargs("recurrent_ppo", dict(lstm_kwargs=dict(bias=False))),
        with_kwargs("recurrent_ppo", dict(shared_lstm=True, enable_critic_lstm=True)),
        with_kwargs("qrdqn", dict(n_quantiles=0)),
    ]
    for cfg in cases:
        preview = network_preview(cfg)
        assert preview["exact"] is False
        assert preview["total_trainable_parameters"] is None
        assert preview["shared_parameters"] is None
        assert preview["excluded_target_parameters"] is None
        assert preview["branches"] == []
        assert preview["reason"]
        assert json.loads(json.dumps(preview, allow_nan=False)) == preview

    bad_env = deepcopy(base)
    bad_env["environment"]["scenario"] = "nonexistent_junction"
    unknown_env = network_preview(bad_env)
    assert unknown_env["exact"] is False and unknown_env["status"] == "unknown" and unknown_env["reason"]


@pytest.mark.parametrize("preset_name", ["demo", "research", "tempe_i744"])
def test_builtin_presets_and_four_shape_tanh_example_match_tensors(preset_name):
    cfg = get_preset(preset_name)
    preview = network_preview(cfg)
    assert preview["exact"] is True
    assert preview["status"] == "default"
    assert preview["preset"] == "default"
    trainable, opt_params, target = _instantiate_and_count(cfg, preview)
    assert preview["total_trainable_parameters"] == trainable == opt_params
    assert preview["excluded_target_parameters"] == target


def test_four_shape_tanh_comparison_example_counts():
    base = _config("ppo", scenario="protected_cross", inputs="traffic_v1",
                   policy_kwargs=dict(activation_fn="tanh"))
    counts = []
    for widths, expected_preset in (([32, 32], "small"), ([64, 64], "medium"),
                                    ([128, 128], "large"), ([128, 64, 32], "deep")):
        cfg = deepcopy(base)
        cfg["algorithm"]["parameters"]["policy_kwargs"]["net_arch"] = widths
        cfg = normalize(cfg)
        preview = network_preview(cfg)
        assert preview["exact"] is True
        assert preview["preset"] == expected_preset
        assert preview["activation_fn"] == "tanh"
        assert preview["input_dim"] == 33
        assert preview["action_space"] == dict(type="discrete", dims=[8], total_outputs=8)
        trainable, opt_params, target = _instantiate_and_count(cfg, preview)
        assert preview["total_trainable_parameters"] == trainable == opt_params
        assert target == 0
        counts.append(trainable)
    # 33 inputs, 8 actions, 1 value (independent Actor & Value MLPs):
    # [32,32] -> 4,585 | [64,64] -> 13,257 | [128,128] -> 42,889 | [128,64,32] -> 29,673
    assert counts == [4585, 13257, 42889, 29673]


def test_malformed_drafts_mixed_keys_js_safe_bounds_and_legacy_raw_default():
    base_env = dict(kind="junction", scenario="protected_cross")

    # Historical manifests lacking algorithm.inputs keep the raw default (19, not 33).
    legacy_manifest = dict(environment=base_env, algorithm=dict(name="ppo", parameters={}))
    legacy_preview = network_preview(legacy_manifest)
    assert legacy_preview["exact"] is True
    assert legacy_preview["input_encoding"] == "raw"
    assert legacy_preview["raw_input_dim"] == 19
    assert legacy_preview["input_dim"] == 19

    # Malformed drafts, mixed policy keys, unresolved defaults, and JS-unsafe totals -> honest unknown (no exceptions).
    malformed_cases = [
        None,
        [],
        dict(environment=dict(kind="junction", scenario=["protected_cross"]), algorithm=dict(name="ppo")),
        dict(environment=dict(kind=["junction"], scenario="protected_cross"), algorithm=dict(name="ppo")),
        dict(environment=dict(kind="corridor", scenario="pair", stage_indices=[0, 1]), algorithm=dict(name="ppo")),
        dict(environment=dict(kind="junction", scenario="protected_cross", stage_indices=None), algorithm=dict(name="ppo")),
        dict(environment=dict(kind="junction", scenario="protected_cross", observation_profile=None), algorithm=dict(name="ppo")),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=None)),
        dict(environment=base_env, algorithm=dict(name="ppo", inputs=None, parameters={})),
        dict(environment=base_env, algorithm=dict(name="ppo", inputs=["raw"], parameters={})),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters={1: "bad"})),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs={1: [32], "net_arch": [32]}))),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs=dict(net_arch=[32], n_quantiles=50)))),
        dict(environment=base_env, algorithm=dict(name="dqn", parameters=dict(policy_kwargs=dict(net_arch=[32], ortho_init=True)))),
        dict(environment=base_env, algorithm=dict(name="maskable_ppo", parameters=dict(policy_kwargs=dict(use_sde=False)))),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs=dict(normalize_images="yes")))),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs=dict(use_sde=None)))),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs=dict(log_std_init=float("nan"))))),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs=dict(optimizer_kwargs=[])))),
        dict(environment=base_env, algorithm=dict(name="c51", parameters=dict(atoms=None))),
        dict(environment=base_env, algorithm=dict(name="qrdqn", parameters=dict(policy_kwargs=dict(n_quantiles=None)))),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs=dict(activation_fn=None)))),
        dict(environment=dict(scenario="protected_cross"), algorithm=dict(name="ppo")),
        # Exceeds JavaScript Number.MAX_SAFE_INTEGER (2**53 - 1) via product of widths, width alone, or LSTM size.
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs=dict(net_arch=[10**8, 10**8])))),
        dict(environment=base_env, algorithm=dict(name="ppo", parameters=dict(policy_kwargs=dict(net_arch=[MAX_SAFE_JS_INTEGER + 1])))),
        dict(environment=base_env, algorithm=dict(name="recurrent_ppo", parameters=dict(policy_kwargs=dict(lstm_hidden_size=50_000_000)))),
        dict(environment=base_env, algorithm=dict(name="qrdqn", parameters=dict(policy_kwargs=dict(net_arch=[10**6], n_quantiles=10**10)))),
    ]
    for case in malformed_cases:
        preview = network_preview(case)
        assert preview["exact"] is False, f"Expected exact=False for {case!r}"
        assert preview["total_trainable_parameters"] is None
        assert preview["shared_parameters"] is None
        assert preview["excluded_target_parameters"] is None
        assert preview["branches"] == []
        assert preview["reason"]
        assert json.loads(json.dumps(preview, allow_nan=False)) == preview

    # Just below MAX_SAFE_JS_INTEGER stays exact and JSON-safe.
    huge_safe = network_preview(dict(
        environment=base_env,
        algorithm=dict(name="dqn", inputs="raw", parameters=dict(policy_kwargs=dict(net_arch=[1_000_000]))),
    ))
    assert huge_safe["exact"] is True
    assert 0 < huge_safe["total_trainable_parameters"] <= MAX_SAFE_JS_INTEGER
