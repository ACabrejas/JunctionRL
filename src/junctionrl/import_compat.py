"""Geometry-derived compatibility and validation gates for imported SUMO junctions."""

from .online_rewards import _DOWNSTREAM, _PED
from .reward_catalog import REWARD_CATALOG


IMPORTED_SCENARIO = "imported"
_NATIVE_JUNCTION_REWARDS = frozenset({"queue_sum", "queue_squared"})
_DISALLOWED_OVERRIDES = ("signal_timing", "stage_indices", "fixed_green_s", "composition", "pedestrians")


def _extract_review(source: dict) -> dict:
    if not isinstance(source, dict):
        raise ValueError("Imported junction configuration must be a mapping.")
    bundle = source.get("imported") if "imported" in source else source
    if not isinstance(bundle, dict) or not isinstance(bundle.get("review"), dict):
        raise ValueError("Imported junction requires a validated bundle with a reviewed geometry mapping.")
    review = bundle["review"]
    lanes = review.get("lanes")
    links = review.get("links")
    stages = review.get("stages")
    stage_indices = review.get("stage_indices")
    demand = review.get("demand")
    if (not isinstance(lanes, list) or not lanes or any(not isinstance(lane, str) or not lane for lane in lanes)
            or not isinstance(links, list) or not links
            or not isinstance(stages, list) or len(stages) < 2
            or not isinstance(stage_indices, list) or len(stage_indices) < 2
            or not isinstance(demand, dict) or demand.get("mode") not in ("fixed", "generated")):
        raise ValueError("Imported junction review is missing required lanes, links, stages, or demand metadata.")
    return review


def _has_outgoing_lanes(review: dict) -> bool:
    lanes = set(review["lanes"])
    links = review["links"]
    return all(isinstance(link, dict) and link.get("from_lane") in lanes
               and isinstance(link.get("to_lane"), str) and link["to_lane"] for link in links)


def _reward_issue(name: str, *, has_downstream: bool, demand_mode: str) -> str | None:
    if name in _NATIVE_JUNCTION_REWARDS:
        return None
    spec = REWARD_CATALOG.get(name)
    if spec is None or name == "total_delay":
        return f"Reward {name!r} is unavailable for imported SUMO junctions."
    if spec.required_fields & _PED:
        return f"Reward {name!r} requires pedestrian service, which is unavailable for vehicle-only imported junctions."
    if "demand" in (spec.required_fields | spec.positive_fields):
        if demand_mode == "fixed":
            return (f"Demand-normalized reward {name!r} requires hourly synthetic demand rates and is "
                    "unavailable for fixed .rou.xml imports.")
        return (f"Demand-normalized reward {name!r} requires a built-in synthetic demand profile and is "
                "unavailable for imported SUMO junctions.")
    if (spec.required_fields & _DOWNSTREAM) and not has_downstream:
        return (f"Downstream reward {name!r} requires mapped outgoing lanes on every controlled link, "
                "which this imported junction does not provide.")
    return None


def import_compatibility(source: dict) -> dict:
    """Derive supported and unavailable controls strictly from reviewed imported geometry."""
    review = _extract_review(source)
    demand_mode = review["demand"]["mode"]
    has_downstream = _has_outgoing_lanes(review)
    unavailable_rewards = {}
    for name in sorted(REWARD_CATALOG):
        reason = _reward_issue(name, has_downstream=has_downstream, demand_mode=demand_mode)
        if reason is not None:
            unavailable_rewards[name] = reason
    return dict(
        scenario=IMPORTED_SCENARIO,
        demand_mode=demand_mode,
        repeated_traffic=demand_mode == "fixed",
        lanes=len(review["lanes"]),
        stages=len(review["stage_indices"]),
        downstream_lanes_available=has_downstream,
        baselines=["fixed", "queue"],
        recording_profiles=["minimal", "research", "diagnostic"],
        observation_inputs=["raw", "traffic_v1"],
        observation_profile_supported=True,
        interval_reward_supported=True,
        unavailable_controls=dict(
            reference_controllers="Only built-in fixed and queue baselines are supported for imported SUMO junctions.",
            detector_dropout="detector_dropout is unavailable for imported SUMO junctions.",
            pedestrians="Imported SUMO junctions are vehicle-only.",
            composition="Imported SUMO junctions use the reviewed traffic without fleet-composition overrides.",
            signal_timing="Edit green bounds during junction review instead of setting environment.signal_timing.",
            stage_indices="Select stages during junction review instead of setting environment.stage_indices.",
            fixed_green_s="Edit fixed green during junction review instead of setting environment.fixed_green_s.",
            replay="Exact replay, counterfactual branching, observation projection, and offline batch learning are unavailable for imported junctions.",
        ),
        unavailable_rewards=unavailable_rewards,
    )


def validate_import_environment(environment: dict) -> None:
    """Validate an imported-junction environment dict against its reviewed geometry."""
    if not isinstance(environment, dict) or environment.get("kind") != "junction" or environment.get("scenario") != IMPORTED_SCENARIO:
        raise ValueError("Imported junction validation requires kind='junction' and scenario='imported'.")
    for key in _DISALLOWED_OVERRIDES:
        if key in environment:
            raise ValueError(f"Remove environment.{key}. Review the imported junction to change its settings.")
    if environment.get("demand", "imported") != "imported":
        raise ValueError("Use environment.demand='imported' for imported SUMO junctions.")

    review = _extract_review(environment)
    demand_mode = review["demand"]["mode"]
    has_downstream = _has_outgoing_lanes(review)

    combination = environment.get("reward_combination")
    if combination is not None:
        for term in combination.get("terms", ()):
            reason = _reward_issue(term["name"], has_downstream=has_downstream, demand_mode=demand_mode)
            if reason is not None:
                raise ValueError(reason)
    else:
        reward = environment.get("reward", "queue_sum")
        reason = _reward_issue(reward, has_downstream=has_downstream, demand_mode=demand_mode)
        if reason is not None:
            raise ValueError(reason)


def validate_import_config(config: dict) -> None:
    """Validate full study/experiment configuration compatibility for an imported junction."""
    if not isinstance(config, dict) or not isinstance(config.get("environment"), dict):
        raise ValueError("Imported junction configuration must include an environment mapping.")
    validate_import_environment(config["environment"])
    evaluation = config.get("evaluation") or {}
    if evaluation.get("reference_controllers"):
        raise ValueError("Imported SUMO junctions support only the built-in fixed and queue baselines; "
                         "remove evaluation.reference_controllers.")
    if "detector_dropout" in evaluation:
        raise ValueError("detector_dropout is not supported for imported SUMO junctions; "
                         "remove evaluation.detector_dropout.")
