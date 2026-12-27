"""Portable MLP policy settings. Resolve classes only at learner construction."""
from copy import deepcopy
import json
import sys

from .algorithms import BUILTINS, REGISTRY


# RFC 8259 section 6 and ATen EmptyTensor.cpp storage_max().
MAX_SAFE_INTEGER = (1 << 53) - 1
_MAX_FLOATS = min((1 << 63) - 1, 2 * sys.maxsize + 1) // 4

_ACTIVATIONS = ("relu", "leaky_relu", "tanh", "elu", "gelu", "silu")
_FIELDS = ("net_arch", "activation_fn", "ortho_init", "lstm_hidden_size", "n_lstm_layers")
_PATH = "algorithm.parameters.policy_kwargs"


def _capability(name):
    spec = REGISTRY[name]
    actor_critic = not spec.off_policy
    defaults = dict(net_arch=[64, 64], activation_fn="tanh" if actor_critic else "relu")
    if actor_critic:
        defaults["ortho_init"] = True
    if spec.recurrent:
        defaults.update(lstm_hidden_size=256, n_lstm_layers=1)
    return dict(split=actor_critic, recurrent=spec.recurrent, ortho=actor_critic,
                activations=list(_ACTIVATIONS), defaults=defaults)


def architecture_capabilities():
    """Expose only known MLP providers. Registered extensions own their own policy contracts."""
    return {name: _capability(name) for name in sorted(BUILTINS)}


def _positive(value, path):
    if type(value) is not int or value < 1:
        raise ValueError(f"{_PATH}.{path} must be a positive integer.")
    if value > MAX_SAFE_INTEGER:
        raise ValueError(f"Reduce {_PATH}.{path} to at most {MAX_SAFE_INTEGER} for exact JSON exchange.")


def _widths(value, path):
    if not isinstance(value, list):
        raise ValueError(f"{_PATH}.{path} must be a list of hidden widths.")
    for i, width in enumerate(value):
        _positive(width, f"{path}[{i}]")
    return value.copy()


def _shape(value, split):
    # SB3 still accepts an old singleton list wrapping the branch mapping.
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        value = value[0]
    if isinstance(value, dict):
        if not split or value.keys() - {"pi", "vf"}:
            raise ValueError(f"{_PATH}.net_arch requires a width list or supported pi/vf branches.")
        # MlpExtractor treats omitted branches as direct linear heads.
        return {key: _widths(value.get(key, []), f"net_arch.{key}") for key in ("pi", "vf")}
    return _widths(value, "net_arch")


def _check_recurrent(options):
    if options.get("shared_lstm") and (options.get("enable_critic_lstm", True)
                                       or not options.get("share_features_extractor", True)):
        raise ValueError(f"{_PATH}.shared_lstm requires enable_critic_lstm=false and shared features.")
    kwargs = options.get("lstm_kwargs")
    if kwargs is None:
        return
    if (not isinstance(kwargs, dict) or {"input_size", "hidden_size", "num_layers"} & kwargs.keys()
            or kwargs.get("batch_first") or kwargs.get("bidirectional") or kwargs.get("proj_size")):
        raise ValueError(f"{_PATH}.lstm_kwargs conflicts with the recurrent policy state layout.")


def _check_storage(algorithm, settings, options, environment):
    """Reject unrepresentable FP32 allocations using integer arithmetic only."""
    name = algorithm["name"]
    inputs = actions = 1  # Lower bounds when validating an isolated editor value.
    if environment is not None:
        from .network_preview import resolve_spaces

        _, width, space, error = resolve_spaces(environment, algorithm.get("inputs", "raw"))
        if not error:
            inputs, actions = width, space["total_outputs"]

    def check(elements, remedy):
        if elements > _MAX_FLOATS:
            raise ValueError(f"{_PATH} exceeds the provider's FP32 storage range. Reduce {remedy}.")

    if "lstm_hidden_size" in settings:
        hidden = settings["lstm_hidden_size"]
        layers = settings["n_lstm_layers"]
        # Four gates. Even without biases, the recurrent weights must fit
        # together. Do not iterate over a user-supplied layer count.
        check(4 * hidden * (inputs + hidden + 2 * (layers - 1) * hidden),
              "lstm_hidden_size or n_lstm_layers")
        inputs = hidden

    if name in ("rainbow", "c51"):
        atoms = algorithm.get("parameters", {}).get("atoms", 51)
        if type(atoms) is not int or not 2 <= atoms <= MAX_SAFE_INTEGER:
            raise ValueError(f"Use an integer atoms value from 2 to {MAX_SAFE_INTEGER} for exact JSON exchange.")
        actions *= atoms
    elif name == "qrdqn":
        actions *= options.get("n_quantiles", 200)

    shape = settings["net_arch"]
    for branch, output in (("pi", actions), ("vf", 1)):
        widths = shape[branch] if isinstance(shape, dict) else shape
        previous = inputs
        for width in widths:
            check(previous * width, "adjacent net_arch widths or the recurrent hidden size")
            previous = width
        check(previous * output, "the final width or the number of atoms or quantiles")
        if not isinstance(shape, dict):
            break  # The second branch has the same widths and a smaller head.


def architecture_settings(algorithm, *, environment=None):
    """Resolve the effective standard policy without rewriting the original architecture."""
    name = algorithm["name"]
    if name not in BUILTINS:
        raise ValueError("No standard network description for this provider.")
    options = algorithm.get("parameters", {}).get("policy_kwargs")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError(f"{_PATH} must be a mapping.")
    cap = _capability(name)
    settings = cap["defaults"]
    for key in _FIELDS:
        if key in options and key not in settings:
            raise ValueError(f"{_PATH}.{key} is unavailable for {name}.")
    if options.get("net_arch") is not None:
        settings["net_arch"] = _shape(options["net_arch"], cap["split"])
    if "activation_fn" in options:
        activation = options["activation_fn"]
        if not isinstance(activation, str) or activation not in _ACTIVATIONS:
            raise ValueError(f"{_PATH}.activation_fn must be one of {', '.join(_ACTIVATIONS)}.")
        settings["activation_fn"] = activation
    for key in ("ortho_init", "shared_lstm", "enable_critic_lstm", "share_features_extractor"):
        if key in options and type(options[key]) is not bool:
            raise ValueError(f"{_PATH}.{key} must be true or false.")
    if "ortho_init" in options:
        settings["ortho_init"] = options["ortho_init"]
    for key in ("lstm_hidden_size", "n_lstm_layers"):
        if key in options:
            _positive(options[key], key)
            settings[key] = options[key]
    if cap["recurrent"]:
        _check_recurrent(options)
    elif {"shared_lstm", "enable_critic_lstm", "lstm_kwargs"} & options.keys():
        raise ValueError(f"{_PATH} LSTM settings require recurrent_ppo.")
    if not cap["split"] and "share_features_extractor" in options:
        raise ValueError(f"{_PATH}.share_features_extractor is unavailable for {name}.")
    if "n_quantiles" in options:
        if name != "qrdqn":
            raise ValueError(f"{_PATH}.n_quantiles requires qrdqn.")
        _positive(options["n_quantiles"], "n_quantiles")
    if {"features_extractor_class", "optimizer_class"} & options.keys():
        raise ValueError(f"{_PATH} cannot load custom classes from a configuration.")
    _check_storage(algorithm, settings, options, environment)
    return settings


def edit_architecture(algorithm, changes):
    """Copy the algorithm, resetting only named fields. None resets all editor overrides."""
    if changes is None:
        changes = dict.fromkeys(_FIELDS)
    if not isinstance(changes, dict) or changes.keys() - set(_FIELDS):
        raise ValueError("Only network editor fields may be changed.")
    result = deepcopy(algorithm)
    parameters = result.setdefault("parameters", {})
    options = parameters.get("policy_kwargs")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError(f"{_PATH} must be a mapping.")
    for key, value in changes.items():
        if value is None:
            options.pop(key, None)
        else:
            options[key] = deepcopy(value)
    if options:
        parameters["policy_kwargs"] = options
    else:
        parameters.pop("policy_kwargs", None)
    architecture_settings(result)
    return result


def checkpoint_architecture(config):
    """Record requested policy options, including opaque settings of registered extensions."""
    algorithm = config["algorithm"]
    params = algorithm["parameters"]
    identity = dict(name=algorithm["name"], inputs=algorithm.get("inputs", "raw"),
                    policy_kwargs=deepcopy(params.get("policy_kwargs")))
    # Equal tensor shapes do not guarantee the same observation or action order.
    env = config.get("environment", {})
    if "imported" in env:
        identity["import_sha256"] = env["imported"]["sha256"]
    for key in ("kind", "scenario", "observation_profile", "stage_indices"):
        if key in env:
            identity[key] = deepcopy(env[key])
    for key in ("atoms", "v_min", "v_max"):
        if key in params:
            identity[key] = params[key]
    return identity


def check_checkpoint_architecture(config, state):
    """Older states predate this independent check against the run manifest."""
    if "architecture" in state and json.dumps(state["architecture"], sort_keys=True) != json.dumps(
            checkpoint_architecture(config), sort_keys=True):
        raise ValueError("Checkpoint architecture differs from the run configuration.")
