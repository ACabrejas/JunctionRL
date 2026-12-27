"""Pure-Python neural network preview and trainable parameter accounting.

Computes exact encoded input widths, hidden/recurrent layer layouts, output
heads, shared-parameter counts and unique trainable parameter totals without
importing PyTorch, Stable-Baselines3, Gymnasium or SUMO, and without mutating
configs or RNG state. Unsupported or custom structures return honest unknowns.
"""

from math import isfinite

from ..corridor_network import SCENARIOS as CORRIDORS
from ..junctions import JUNCTIONS
from ..scenarios import SCENARIOS as CROSSROADS
from .algorithms import BUILTINS, REGISTRY
from .architecture import MAX_SAFE_INTEGER as MAX_SAFE_JS_INTEGER, architecture_settings
from .config import TEMPE_I744
from .observation_profile import normalize_profile, observation_controls


_PRESETS = {
    (32, 32): "small",
    (64, 64): "medium",
    (128, 128): "large",
    (128, 64, 32): "deep",
}
_TEMPE_LANES = 17
_TEMPE_STAGES = 4

_COMMON_SAFE_KWARGS = frozenset({"net_arch", "activation_fn", "normalize_images", "optimizer_kwargs"})
_ACTOR_CRITIC_SAFE_KWARGS = _COMMON_SAFE_KWARGS | {
    "ortho_init", "share_features_extractor", "log_std_init", "full_std", "use_expln", "squash_output", "use_sde",
}
_MASKABLE_SAFE_KWARGS = _COMMON_SAFE_KWARGS | {"ortho_init", "share_features_extractor"}
_RECURRENT_SAFE_KWARGS = _ACTOR_CRITIC_SAFE_KWARGS | {
    "lstm_hidden_size", "n_lstm_layers", "shared_lstm", "enable_critic_lstm", "lstm_kwargs",
}
_QRDQN_SAFE_KWARGS = _COMMON_SAFE_KWARGS | {"n_quantiles"}
_OVERRIDE_KEYS = frozenset({
    "net_arch", "activation_fn", "ortho_init", "lstm_hidden_size", "n_lstm_layers",
    "shared_lstm", "enable_critic_lstm", "n_quantiles",
})
_BOOL_KWARGS = ("normalize_images", "full_std", "use_expln", "squash_output", "use_sde")


def _linear_params(in_features: int, out_features: int, *, noisy: bool = False) -> int:
    base = (in_features + 1) * out_features
    return 2 * base if noisy else base


def _lstm_params(in_features: int, hidden_size: int, n_layers: int) -> int:
    first = 4 * hidden_size * (in_features + hidden_size + 2)
    rest = (n_layers - 1) * 4 * hidden_size * (2 * hidden_size + 2)
    return first + rest


def _mlp_layers(in_features: int, hidden_layers: list[int], out_features: int | None,
                activation_fn: str, *, noisy_head: bool = False) -> list[dict]:
    layers = []
    current = in_features
    for width in hidden_layers:
        layers.append(dict(
            kind="linear", in_features=current, out_features=width,
            activation_fn=activation_fn, parameters=_linear_params(current, width),
        ))
        current = width
    if out_features is not None:
        layers.append(dict(
            kind="noisy_linear" if noisy_head else "linear",
            in_features=current, out_features=out_features,
            activation_fn=None, parameters=_linear_params(current, out_features, noisy=noisy_head),
        ))
    return layers


def _branch(branch_id: str, label: str, in_features: int, hidden_layers: list[int],
            out_features: int, output_label: str, activation_fn: str, *,
            noisy_head: bool = False, independent_weights: bool = False) -> dict:
    layers = _mlp_layers(in_features, hidden_layers, out_features, activation_fn, noisy_head=noisy_head)
    return dict(
        id=branch_id, label=label, input_dim=in_features, hidden_layers=list(hidden_layers),
        output_dim=out_features, output_label=output_label, activation_fn=activation_fn,
        noisy_head=noisy_head, independent_weights=independent_weights,
        parameters=sum(layer["parameters"] for layer in layers), layers=layers,
    )


def _junction_lanes(scenario: str) -> tuple[int, int]:
    if scenario == TEMPE_I744:
        return _TEMPE_LANES, _TEMPE_STAGES
    spec = JUNCTIONS[scenario]
    lanes = sum(len({origin for move in arm.movements for origin, _ in move.lanes}) for arm in spec.approaches)
    return lanes, len(spec.stages)


def resolve_spaces(environment: dict, inputs):
    if not isinstance(environment, dict):
        return None, None, None, "Environment configuration is missing or invalid."
    kind = environment.get("kind")
    scenario = environment.get("scenario")
    if not isinstance(kind, str):
        return None, None, None, "Environment kind is missing or invalid."
    if not isinstance(scenario, str):
        return None, None, None, "Environment scenario is missing or invalid."
    if not isinstance(inputs, str) or inputs not in ("raw", "traffic_v1"):
        return None, None, None, f"Unsupported input encoding {inputs!r}."
    if kind != "junction" and ("stage_indices" in environment or "observation_profile" in environment):
        return None, None, None, f"stage_indices and observation_profile require a junction environment, not {kind!r}."

    if kind == "single_cross":
        if scenario not in CROSSROADS:
            return None, None, None, f"Unknown single-intersection scenario {scenario!r}."
        return 6, 6, dict(type="discrete", dims=[2], total_outputs=2), None

    if kind == "junction":
        if scenario == "imported":
            if "stage_indices" in environment:
                return None, None, None, "Imported junctions use the stage selection saved in the reviewed bundle."
            bundle = environment.get("imported")
            review = bundle.get("review") if isinstance(bundle, dict) else None
            lanes = review.get("lanes") if isinstance(review, dict) else None
            stages = review.get("stages") if isinstance(review, dict) else None
            selected = review.get("stage_indices") if isinstance(review, dict) else None
            if (not isinstance(lanes, list) or not lanes or any(not isinstance(lane, str) or not lane for lane in lanes)
                    or not isinstance(stages, list) or len(stages) < 2
                    or not isinstance(selected, list) or len(selected) < 2
                    or any(type(idx) is not int or not 0 <= idx < len(stages) for idx in selected)
                    or len(set(selected)) != len(selected)):
                return None, None, None, "Cannot resolve imported junction lanes and stages for network preview."
            num_lanes, num_stages = len(lanes), len(selected)
        else:
            if scenario != TEMPE_I744 and scenario not in JUNCTIONS:
                return None, None, None, f"Unknown junction scenario {scenario!r}."
            num_lanes, default_stages = _junction_lanes(scenario)
            if "stage_indices" in environment:
                stage_indices = environment["stage_indices"]
                if (scenario == TEMPE_I744 or not isinstance(stage_indices, list) or len(stage_indices) < 2
                        or any(type(idx) is not int or not 0 <= idx < default_stages for idx in stage_indices)
                        or len(set(stage_indices)) != len(stage_indices)):
                    return None, None, None, "Cannot resolve junction stage selection for network preview."
                num_stages = len(stage_indices)
            else:
                num_stages = default_stages
        action_space = dict(type="discrete", dims=[num_stages], total_outputs=num_stages)
        if "observation_profile" in environment:
            if inputs != "raw":
                return None, None, None, "observation_profile requires raw inputs."
            try:
                profile = normalize_profile(environment["observation_profile"])
            except ValueError as error:
                return None, None, None, str(error)
            width = observation_controls(profile, queue_count=num_lanes)["observationWidth"]
            return width, width, action_space, None
        raw_dim = num_lanes + 5
        encoded_dim = raw_dim + 2 * (num_stages - 1) if inputs == "traffic_v1" else raw_dim
        return raw_dim, encoded_dim, action_space, None

    if kind == "corridor":
        if scenario not in CORRIDORS:
            return None, None, None, f"Unknown corridor scenario {scenario!r}."
        count = CORRIDORS[scenario]
        width = 12 * count + 1
        return width, width, dict(type="multi_discrete", dims=[2] * count, total_outputs=2 * count), None

    return None, None, None, f"Unknown environment kind {kind!r}."


def _allowed_kwargs(name: str) -> frozenset[str]:
    if name == "recurrent_ppo":
        return _RECURRENT_SAFE_KWARGS
    if name == "maskable_ppo":
        return _MASKABLE_SAFE_KWARGS
    if name in ("ppo", "a2c", "trpo"):
        return _ACTOR_CRITIC_SAFE_KWARGS
    if name == "qrdqn":
        return _QRDQN_SAFE_KWARGS
    return _COMMON_SAFE_KWARGS


def _preset_name(raw_policy_kwargs: dict, effective_net_arch) -> str:
    if "net_arch" not in raw_policy_kwargs or raw_policy_kwargs["net_arch"] is None:
        return "default"
    if isinstance(effective_net_arch, list):
        return _PRESETS.get(tuple(effective_net_arch), "custom")
    return "custom"


def _unknown(algorithm_name, policy, status, reason, *, input_encoding=None, raw_input_dim=None,
             input_dim=None, action_space=None, masked=False, noisy=False):
    label = algorithm_name or "unknown"
    summary = f"{label}: exact network preview unavailable ({reason})"
    diagram = f"Inputs ({input_dim if input_dim is not None else '?'}) -> {label} [exact structure unknown: {reason}]"
    return dict(
        algorithm=algorithm_name, policy=policy, exact=False, status=status, reason=reason,
        input_encoding=input_encoding, raw_input_dim=raw_input_dim, input_dim=input_dim,
        action_space=action_space, preset=None, activation_fn=None, ortho_init=None,
        net_arch=None, independent_weights=None, masked_actions=masked, noisy_heads=noisy,
        atoms=None, quantiles=None, recurrent=None, shared_trunk=None, branches=[],
        total_trainable_parameters=None, shared_parameters=None, excluded_target_parameters=None,
        summary_text=summary, diagram_text=diagram,
    )


def _format_widths(widths: list[int]) -> str:
    return "[" + ", ".join(str(w) for w in widths) + "]" if widths else "[] (linear)"


def _format_chain(branch: dict) -> str:
    parts = [str(branch["input_dim"])]
    for width in branch["hidden_layers"]:
        parts.append(f"{width} ({branch['activation_fn']})")
    head_tag = f"{branch['output_label']} [noisy]" if branch["noisy_head"] else branch["output_label"]
    parts.append(head_tag)
    return " -> ".join(parts)


def network_preview(config: dict) -> dict:
    """Return a JSON-safe architecture preview and exact unique trainable parameter count.

    Never imports PyTorch/SB3/Gymnasium/SUMO, never mutates ``config``, and never
    touches RNG state. Returns ``exact=False`` with a plain-language ``reason`` for
    unregistered providers, custom feature extractors or unsupported policy options.
    """
    if not isinstance(config, dict):
        return _unknown(None, None, "unknown", "Configuration must be a mapping.")
    algorithm = config.get("algorithm")
    if not isinstance(algorithm, dict) or not isinstance(algorithm.get("name"), str):
        return _unknown(None, None, "unknown", "Algorithm configuration is missing.")

    name = algorithm["name"]
    spec = REGISTRY.get(name)
    policy = spec.policy if spec is not None else None
    masked = bool(spec.masked) if spec is not None else False
    noisy = name == "rainbow"
    input_encoding = algorithm.get("inputs", "raw")
    safe_encoding = input_encoding if isinstance(input_encoding, str) else None
    raw_dim, input_dim, action_space, space_error = resolve_spaces(config.get("environment"), input_encoding)

    if name not in BUILTINS or spec is None:
        return _unknown(
            name, policy, "unknown",
            f"Registered provider {name!r} uses an external policy whose exact architecture is unknown.",
            input_encoding=safe_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )
    if space_error is not None:
        return _unknown(
            name, policy, "unknown", space_error,
            input_encoding=safe_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )
    if config["environment"].get("kind") not in spec.kinds:
        return _unknown(
            name, policy, "unsupported",
            f"{name} does not support the {config['environment'].get('kind')!r} action space.",
            input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )

    if "parameters" in algorithm:
        params = algorithm["parameters"]
        if not isinstance(params, dict):
            return _unknown(
                name, policy, "unsupported", "algorithm.parameters must be a mapping.",
                input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
                action_space=action_space, masked=masked, noisy=noisy,
            )
        if any(not isinstance(key, str) for key in params):
            return _unknown(
                name, policy, "unsupported", "algorithm.parameters keys must be strings.",
                input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
                action_space=action_space, masked=masked, noisy=noisy,
            )
    else:
        params = {}
    raw_kwargs = params.get("policy_kwargs")
    if raw_kwargs is None:
        raw_kwargs = {}
    if not isinstance(raw_kwargs, dict):
        return _unknown(
            name, policy, "unsupported", "algorithm.parameters.policy_kwargs must be a mapping.",
            input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )
    if any(not isinstance(key, str) for key in raw_kwargs):
        return _unknown(
            name, policy, "unsupported", "algorithm.parameters.policy_kwargs keys must be strings.",
            input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )

    safe_algorithm = dict(algorithm, parameters=params)
    try:
        settings = architecture_settings(safe_algorithm)
    except ValueError as error:
        return _unknown(
            name, policy, "unsupported", str(error),
            input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )

    # Reject any extra or malformed policy_kwargs that could alter parameter counts silently.
    unknown_keys = sorted(set(raw_kwargs) - _allowed_kwargs(name))
    if unknown_keys:
        return _unknown(
            name, policy, "unsupported",
            f"Unsupported policy_kwargs for exact preview: {', '.join(unknown_keys)}.",
            input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )
    for key in _BOOL_KWARGS:
        if key in raw_kwargs and type(raw_kwargs[key]) is not bool:
            return _unknown(
                name, policy, "unsupported", f"algorithm.parameters.policy_kwargs.{key} must be true or false.",
                input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
                action_space=action_space, masked=masked, noisy=noisy,
            )
    if raw_kwargs.get("use_sde"):
        return _unknown(
            name, policy, "unsupported", "use_sde is not supported for discrete traffic control previews.",
            input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )
    if "log_std_init" in raw_kwargs:
        log_std = raw_kwargs["log_std_init"]
        if type(log_std) not in (int, float) or not isfinite(log_std):
            return _unknown(
                name, policy, "unsupported", "algorithm.parameters.policy_kwargs.log_std_init must be finite.",
                input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
                action_space=action_space, masked=masked, noisy=noisy,
            )
    if "optimizer_kwargs" in raw_kwargs and raw_kwargs["optimizer_kwargs"] is not None:
        opt_kwargs = raw_kwargs["optimizer_kwargs"]
        if not isinstance(opt_kwargs, dict) or any(not isinstance(key, str) for key in opt_kwargs):
            return _unknown(
                name, policy, "unsupported", "algorithm.parameters.policy_kwargs.optimizer_kwargs must be a mapping.",
                input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
                action_space=action_space, masked=masked, noisy=noisy,
            )
    if "lstm_kwargs" in raw_kwargs and raw_kwargs["lstm_kwargs"] is not None:
        if not isinstance(raw_kwargs["lstm_kwargs"], dict) or raw_kwargs["lstm_kwargs"]:
            return _unknown(
                name, policy, "unsupported",
                "Custom lstm_kwargs can alter recurrent parameter counts and cannot be previewed exactly.",
                input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
                action_space=action_space, masked=masked, noisy=noisy,
            )

    atoms = None
    if name in ("c51", "rainbow"):
        atoms = params.get("atoms", 51)
        if type(atoms) is not int or atoms < 2:
            return _unknown(
                name, policy, "unsupported", "Categorical algorithms require an integer atoms >= 2.",
                input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
                action_space=action_space, masked=masked, noisy=noisy,
            )

    quantiles = None
    if name == "qrdqn":
        quantiles = raw_kwargs.get("n_quantiles", 200)
        if type(quantiles) is not int or quantiles < 1:
            return _unknown(
                name, policy, "unsupported", "QRDQN requires a positive integer n_quantiles.",
                input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
                action_space=action_space, masked=masked, noisy=noisy,
            )

    net_arch = settings["net_arch"]
    all_dims = (
        [*net_arch["pi"], *net_arch["vf"]] if isinstance(net_arch, dict) else list(net_arch)
    )
    if spec.recurrent:
        all_dims.extend((settings["lstm_hidden_size"], settings["n_lstm_layers"]))
    if atoms is not None:
        all_dims.append(atoms)
    if quantiles is not None:
        all_dims.append(quantiles)
    if any(dim > MAX_SAFE_JS_INTEGER for dim in all_dims):
        return _unknown(
            name, policy, "unsupported",
            f"Architecture dimensions exceed the JavaScript safe integer limit ({MAX_SAFE_JS_INTEGER:,}).",
            input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )
    activation = settings["activation_fn"]
    ortho_init = settings.get("ortho_init")
    preset = _preset_name(raw_kwargs, net_arch)
    has_override = any(
        (key in raw_kwargs and (key != "net_arch" or raw_kwargs[key] is not None))
        for key in _OVERRIDE_KEYS
    )
    status = "override" if has_override else "default"

    action_outputs = action_space["total_outputs"]
    action_label = (
        f"{action_outputs} action logits ({' + '.join(str(d) for d in action_space['dims'])})"
        if action_space["type"] == "multi_discrete"
        else f"{action_outputs} masked actions" if masked
        else f"{action_outputs} actions"
    )

    recurrent = None
    shared_trunk = None
    branches = []
    shared_parameters = 0
    excluded_target_parameters = 0
    independent_weights = False

    if not spec.off_policy:
        pi_widths, vf_widths = (net_arch["pi"], net_arch["vf"]) if isinstance(net_arch, dict) else (net_arch, net_arch)
        mlp_input = input_dim
        if spec.recurrent:
            hidden_size = settings["lstm_hidden_size"]
            n_layers = settings["n_lstm_layers"]
            shared_lstm = bool(raw_kwargs.get("shared_lstm", False))
            enable_critic_lstm = bool(raw_kwargs.get("enable_critic_lstm", True))
            actor_lstm_params = _lstm_params(input_dim, hidden_size, n_layers)
            if shared_lstm:
                critic_lstm_params = 0
                recurrent_params = actor_lstm_params
                shared_parameters = actor_lstm_params
                critic_projection = False
            elif enable_critic_lstm:
                critic_lstm_params = actor_lstm_params
                recurrent_params = 2 * actor_lstm_params
                critic_projection = False
            else:
                critic_lstm_params = _linear_params(input_dim, hidden_size)
                recurrent_params = actor_lstm_params + critic_lstm_params
                critic_projection = True
            recurrent = dict(
                type="lstm", hidden_size=hidden_size, layers=n_layers,
                shared=shared_lstm, critic_lstm=enable_critic_lstm,
                critic_projection=critic_projection,
                actor_parameters=actor_lstm_params, critic_parameters=critic_lstm_params,
                parameters=recurrent_params,
            )
            mlp_input = hidden_size

        branches = [
            _branch("pi", "Actor · chooses actions", mlp_input, pi_widths, action_outputs,
                    action_label, activation, independent_weights=True),
            _branch("vf", "Value · estimates future return", mlp_input, vf_widths, 1,
                    "State value", activation, independent_weights=True),
        ]
        independent_weights = True
        total_params = (recurrent["parameters"] if recurrent else 0) + sum(b["parameters"] for b in branches)

    elif name in ("dqn", "double_dqn"):
        branches = [
            _branch("q", "Q-network", input_dim, net_arch, action_outputs,
                    f"{action_outputs} action Q-values", activation),
        ]
        total_params = branches[0]["parameters"]
        excluded_target_parameters = total_params

    elif name == "qrdqn":
        branches = [
            _branch("quantile", "Quantile Q-network", input_dim, net_arch, action_outputs * quantiles,
                    f"{action_outputs} actions × {quantiles} quantiles", activation),
        ]
        total_params = branches[0]["parameters"]
        excluded_target_parameters = total_params

    elif name == "c51":
        branches = [
            _branch("q", "Categorical Q-network", input_dim, net_arch, action_outputs * atoms,
                    f"{action_outputs} actions × {atoms} atoms", activation),
        ]
        total_params = branches[0]["parameters"]
        excluded_target_parameters = total_params

    elif name in ("dueling_dqn", "double_dueling_dqn", "rainbow"):
        trunk_layers = _mlp_layers(input_dim, net_arch, None, activation)
        trunk_out = net_arch[-1] if net_arch else input_dim
        trunk_params = sum(layer["parameters"] for layer in trunk_layers)
        shared_trunk = dict(
            id="trunk", label="Shared hidden trunk", input_dim=input_dim,
            hidden_layers=list(net_arch), output_dim=trunk_out,
            activation_fn=activation, parameters=trunk_params, layers=trunk_layers,
        )
        shared_parameters = trunk_params
        if name == "rainbow":
            branches = [
                _branch("advantage", "Noisy categorical advantage head", trunk_out, [], action_outputs * atoms,
                        f"{action_outputs} actions × {atoms} atoms", activation, noisy_head=True),
                _branch("value", "Noisy categorical value head", trunk_out, [], atoms,
                        f"{atoms} value atoms", activation, noisy_head=True),
            ]
        else:
            branches = [
                _branch("advantage", "Action advantage head", trunk_out, [], action_outputs,
                        f"{action_outputs} advantages", activation),
                _branch("value", "State value head", trunk_out, [], 1,
                        "State value", activation),
            ]
        total_params = trunk_params + sum(b["parameters"] for b in branches)
        excluded_target_parameters = total_params

    elif name == "discrete_sac":
        branches = [
            _branch("actor", "Actor · chooses actions", input_dim, net_arch, action_outputs,
                    f"{action_outputs} action logits", activation, independent_weights=True),
            _branch("critic_1", "Critic 1 · Q-values", input_dim, net_arch, action_outputs,
                    f"{action_outputs} action Q-values", activation, independent_weights=True),
            _branch("critic_2", "Critic 2 · Q-values", input_dim, net_arch, action_outputs,
                    f"{action_outputs} action Q-values", activation, independent_weights=True),
        ]
        independent_weights = True
        total_params = sum(b["parameters"] for b in branches)
        excluded_target_parameters = total_params

    else:  # pragma: no cover - guarded by BUILTINS check above
        return _unknown(name, policy, "unknown", f"Unsupported built-in algorithm {name!r}.")

    # Guard exact totals against JavaScript IEEE-754 float64 rounding (> 2**53 - 1).
    totals = [total_params, shared_parameters, excluded_target_parameters]
    if recurrent is not None:
        totals.extend((recurrent["actor_parameters"], recurrent["critic_parameters"], recurrent["parameters"]))
    if shared_trunk is not None:
        totals.append(shared_trunk["parameters"])
        totals.extend(layer["parameters"] for layer in shared_trunk["layers"])
    for branch in branches:
        totals.append(branch["parameters"])
        totals.extend(layer["parameters"] for layer in branch["layers"])
    if any(value > MAX_SAFE_JS_INTEGER for value in totals):
        return _unknown(
            name, policy, "unsupported",
            f"Exact parameter count exceeds the JavaScript safe integer limit ({MAX_SAFE_JS_INTEGER:,}). "
            "Reduce hidden layer widths, recurrent size, or head counts.",
            input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
            action_space=action_space, masked=masked, noisy=noisy,
        )

    # Build concise, accessible text equivalents.
    if not spec.off_policy:
        pi_desc = _format_widths(branches[0]["hidden_layers"])
        vf_desc = _format_widths(branches[1]["hidden_layers"])
        rec_prefix = ""
        if recurrent:
            rec_kind = (
                f"shared LSTM({recurrent['hidden_size']}×{recurrent['layers']})"
                if recurrent["shared"] else
                f"actor+critic LSTM({recurrent['hidden_size']}×{recurrent['layers']})"
                if recurrent["critic_lstm"] else
                f"actor LSTM({recurrent['hidden_size']}×{recurrent['layers']}) + critic linear({recurrent['hidden_size']})"
            )
            rec_prefix = f"{rec_kind} -> "
        summary_text = (
            f"{name} ({preset}): {input_dim} inputs -> {rec_prefix}"
            f"Actor {pi_desc} -> {branches[0]['output_label']}, "
            f"Value {vf_desc} -> {branches[1]['output_label']} "
            f"(independent weights, {activation}) · {total_params:,} trainable parameters."
        )
        diagram_text = (
            f"Inputs ({input_dim}, {input_encoding}) -> {rec_prefix}"
            f"Actor: {_format_chain(branches[0])}; Value: {_format_chain(branches[1])} [independent weights]"
        )
    elif shared_trunk is not None:
        trunk_desc = _format_widths(shared_trunk["hidden_layers"])
        head_summary = ", ".join(f"{b['label']} -> {b['output_label']}" for b in branches)
        summary_text = (
            f"{name} ({preset}): {input_dim} inputs -> Shared trunk {trunk_desc} -> {head_summary} "
            f"({activation}) · {total_params:,} trainable parameters "
            f"({excluded_target_parameters:,} target-copy parameters excluded)."
        )
        trunk_chain = (
            f"{input_dim} -> " + " -> ".join(f"{w} ({activation})" for w in shared_trunk["hidden_layers"])
            if shared_trunk["hidden_layers"] else f"{input_dim} (linear)"
        )
        branch_chains = "; ".join(f"{b['label']}: {_format_chain(b)}" for b in branches)
        diagram_text = f"Inputs ({input_dim}, {input_encoding}) -> Shared trunk: {trunk_chain} -> {branch_chains}"
    elif name == "discrete_sac":
        widths_desc = _format_widths(net_arch)
        summary_text = (
            f"{name} ({preset}): {input_dim} inputs -> Actor + 2 Critics {widths_desc} -> {action_outputs} outputs each "
            f"(3 independent networks, {activation}) · {total_params:,} trainable parameters "
            f"({excluded_target_parameters:,} target-copy parameters excluded)."
        )
        diagram_text = (
            f"Inputs ({input_dim}, {input_encoding}) -> "
            + "; ".join(f"{b['label']}: {_format_chain(b)}" for b in branches)
            + " [independent weights]"
        )
    else:
        widths_desc = _format_widths(net_arch)
        summary_text = (
            f"{name} ({preset}): {input_dim} inputs -> {branches[0]['label']} {widths_desc} -> "
            f"{branches[0]['output_label']} ({activation}) · {total_params:,} trainable parameters "
            f"({excluded_target_parameters:,} target-copy parameters excluded)."
        )
        diagram_text = f"Inputs ({input_dim}, {input_encoding}) -> {branches[0]['label']}: {_format_chain(branches[0])}"

    return dict(
        algorithm=name, policy=policy, exact=True, status=status, reason=None,
        input_encoding=input_encoding, raw_input_dim=raw_dim, input_dim=input_dim,
        action_space=action_space, preset=preset, activation_fn=activation, ortho_init=ortho_init,
        net_arch=net_arch, independent_weights=independent_weights,
        masked_actions=masked, noisy_heads=noisy, atoms=atoms, quantiles=quantiles,
        recurrent=recurrent, shared_trunk=shared_trunk, branches=branches,
        total_trainable_parameters=total_params, shared_parameters=shared_parameters,
        excluded_target_parameters=excluded_target_parameters,
        summary_text=summary_text, diagram_text=diagram_text,
    )
