"""Resolve draft seed policies to explicit, approval-bound schedules."""

from copy import deepcopy

from ..sumo import MAX_SEED
from .config import TEMPE_I744, _MAX_TRAFFIC_SEED_RANGE, _mapping, _positive, _seed_list, _traffic_seeds


def _anchors(configs, phase, field="traffic_seeds", *, allow_prefix=False):
    """Keep the longest shared prefix, rejecting conflicting variant assignments."""
    seeds = []
    name = f"{phase}.{field}"
    for index, config in enumerate(configs, 1):
        if field not in config[phase]:
            continue
        value = config[phase][field]
        given = (_traffic_seeds if field == "traffic_seeds" else _seed_list)(value, name)
        if seeds and not allow_prefix and len(seeds) != len(given):
            raise ValueError(f"Variant {index}: preserve the same ordered {name} list across variants")
        for position, (left, right) in enumerate(zip(seeds, given), 1):
            if left != right:
                raise ValueError(f"Variant {index}: {name} differs at position {position}. Keep the same order.")
        if len(given) > len(seeds):
            seeds = given
    return seeds


def _extend(seeds, count, occupied, start, label):
    if count <= len(seeds):
        return seeds[:count]
    if count > _MAX_TRAFFIC_SEED_RANGE:
        raise ValueError(f"Generated {label} count must be at most {_MAX_TRAFFIC_SEED_RANGE:,}")
    if count - len(seeds) > MAX_SEED + 1 - len(occupied):
        raise ValueError(f"Insufficient distinct seeds for {label}")
    candidate = seeds[-1] + 1 if seeds else start
    while len(seeds) < count:
        candidate %= MAX_SEED + 1
        if candidate not in occupied:
            seeds.append(candidate)
            occupied.add(candidate)
        candidate += 1
    return seeds


def _fixed_windows(phase, seeds, count):
    from ..tempe_i744 import WINDOWS

    eligible = [seed for seed, window in WINDOWS.items() if window.role == phase]
    if count is None:
        count = len(seeds) or len(eligible)
    if any(seed not in eligible for seed in seeds) or count > len(eligible):
        raise ValueError(f"Tempe {phase} must use its fixed source windows {eligible}")
    return (seeds + [seed for seed in eligible if seed not in seeds])[:count]


def resolve_seeds(configs, policy=None):
    """Return independent copies with one matched schedule for the largest variant.

    Without an automatic or repeat policy, existing schedules pass through to
    normal validation unchanged. Generated plans reserve existing traffic draws
    before extending any split. Learner seeds use an independent namespace.
    """
    if not isinstance(configs, list) or not configs:
        raise ValueError("Provide a nonempty list of configurations")
    if policy is None or policy == {"mode": "explicit"}:
        return deepcopy(configs)
    _mapping(policy, "seedPolicy", required={"mode"},
             allowed={"mode", "repeat_every", "learners", "validation", "evaluation"})
    mode = policy["mode"]
    if mode not in ("automatic", "repeat"):
        raise ValueError("Choose automatic, repeat or explicit without overrides for seedPolicy.mode")
    if ("repeat_every" in policy) != (mode == "repeat"):
        raise ValueError("Repeat mode requires seedPolicy.repeat_every. Omit it in automatic mode.")
    for key, value in policy.items():
        if key != "mode":
            _positive(value, f"seedPolicy.{key}")

    copies = [deepcopy(config) for config in configs]
    domains = set()
    episodes = []
    for config in copies:
        if not isinstance(config, dict) or not isinstance(config.get("environment"), dict):
            raise ValueError("Each configuration needs an environment")
        domains.add(config["environment"].get("scenario") == TEMPE_I744)
        for phase in ("training", "validation", "evaluation"):
            if not isinstance(config.setdefault(phase, {}), dict):
                raise ValueError(f"{phase} must be a mapping")
        episodes.append(_positive(config["training"].get("episodes"), "training.episodes"))
    if len(domains) != 1:
        raise ValueError("Cannot match fixed Tempe windows with generated traffic")
    fixed = domains.pop()

    learners = _anchors(copies, "training", "policy_seeds")
    learner_count = _positive(policy.get("learners", len(learners)), "seedPolicy.learners")
    learners = _extend(learners, learner_count, set(learners), 1, "learner")
    splits = {}
    occupied = set()
    for phase in ("training", "validation", "evaluation"):
        seeds = _anchors(copies, phase, allow_prefix=phase == "training" and not fixed)
        for position, seed in enumerate(seeds, 1):
            if seed in occupied:
                raise ValueError(f"{phase}.traffic_seeds position {position}: seed {seed} overlaps another split")
        occupied.update(seeds)
        splits[phase] = seeds

    # Allocate the two independent draw counts before training, so extending
    # training by any number of episodes cannot change those assignments.
    for phase, start in (("validation", _MAX_TRAFFIC_SEED_RANGE),
                         ("evaluation", 2 * _MAX_TRAFFIC_SEED_RANGE), ("training", 0)):
        seeds = splits[phase]
        if phase == "training":
            count = policy.get("repeat_every", None if fixed else max(episodes))
        else:
            count = _positive(policy.get(phase, len(seeds)), f"seedPolicy.{phase}")
        splits[phase] = (_fixed_windows(phase, seeds, count) if fixed
                         else _extend(seeds, count, occupied, start, phase))
    for config in copies:
        config["training"]["policy_seeds"] = learners.copy()
        for phase, seeds in splits.items():
            config[phase]["traffic_seeds"] = seeds.copy()
    return copies
