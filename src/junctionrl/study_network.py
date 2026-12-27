"""Expand a width comparison before resolving seeds, then check actual designs."""

from copy import deepcopy
import json

from .experiments.architecture import architecture_capabilities, architecture_settings


def expand(configs, shapes):
    """Each entry is a complete hidden shape, including the baseline."""
    if len(configs) != 1 or not isinstance(shapes, list) or not 2 <= len(shapes) <= 6:
        raise ValueError("Use one base config and two to six networkArchitectures, including the baseline.")
    variants = []
    for index, shape in enumerate(shapes, 1):
        if not isinstance(shape, (list, dict)):
            raise ValueError(f"networkArchitectures item {index} must be a list or actor/value mapping.")
        variant = deepcopy(configs[0])
        try:
            policy = variant["algorithm"].setdefault("parameters", {}).setdefault("policy_kwargs", {})
        except (KeyError, AttributeError, TypeError):
            raise ValueError("Provide a base algorithm with valid parameters.") from None
        if not isinstance(policy, dict) or "net_arch" in policy:
            raise ValueError("Use a policy_kwargs mapping without net_arch when supplying networkArchitectures.")
        policy["net_arch"] = deepcopy(shape)
        variants.append(variant)
    return variants


def matched(configs):
    """Only label a one-factor comparison if all other normalized fields agree."""
    if len(configs) < 2:
        return False
    reference = None
    shapes = []
    for config in configs:
        base = deepcopy(config)
        algorithm = base["algorithm"]
        try:
            shape = architecture_settings(algorithm)["net_arch"]
        except ValueError:
            return False
        if isinstance(shape, list) and architecture_capabilities()[algorithm["name"]]["split"]:
            shape = {"pi": shape, "vf": shape}
        if shape in shapes:
            return False
        shapes.append(shape)
        params = algorithm["parameters"]
        policy = params.get("policy_kwargs")
        if policy is not None:
            policy.pop("net_arch", None)
            if not policy:
                params.pop("policy_kwargs")
        # Preserve the distinction between a boolean and a numeric parameter.
        signature = json.dumps(base, sort_keys=True, allow_nan=False)
        if reference is not None and signature != reference:
            return False
        reference = signature
    return True
