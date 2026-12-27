"""Review, check and execute a single protected SUMO junction from reviewed data."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from .import_bundle import MAX_SOURCE_BYTES, validate_bundle
from .junction_builder import JunctionNetwork
from .stages import JUNCTION_FIXED_GREEN_S, JUNCTION_STAGE_TIMING, StageTiming
from .sumo_tools import sumo_binary


def _control(review, settings):
    stages = review["stages"]
    indices = settings.get("stage_indices", list(range(len(stages))))
    if (not isinstance(indices, list) or len(indices) < 2
            or any(type(index) is not int or not 0 <= index < len(stages) for index in indices)
            or indices != sorted(set(indices))):
        raise ValueError("Select at least two distinct green stages in source order.")
    covered = {index for stage in indices for index in stages[stage]["links"]}
    for link in review["links"]:
        if link["index"] not in covered:
            raise ValueError(f"Select a green stage serving link {link['index']} "
                             f"({link['from_lane']} to {link['to_lane']}).")
    overrides = settings.get("timing", {})
    if not isinstance(overrides, dict) or overrides.keys() - {
        "minimum_green_s", "maximum_green_s", "fixed_green_s"
    }:
        raise ValueError("Edit only green timings. Keep the source yellow and all-red durations.")
    minimum = overrides.get("minimum_green_s", JUNCTION_STAGE_TIMING.minimum_green_s)
    maximum = overrides.get("maximum_green_s", JUNCTION_STAGE_TIMING.maximum_green_s)
    fixed = overrides.get("fixed_green_s", JUNCTION_FIXED_GREEN_S)
    if (any(type(value) is not int or not 1 <= value < 2**53 for value in (minimum, maximum, fixed))
            or not minimum <= fixed <= maximum):
        raise ValueError("Use positive whole seconds with minimum green <= fixed green <= maximum green.")
    timing = StageTiming(minimum, review.pop("amber_s"), review.pop("all_red_s"), maximum)
    review.update(stage_indices=indices.copy(), timing=asdict(timing), fixed_green_s=fixed)


def review_import(net_xml, routes_xml, settings):
    """Inspect text only. Without traffic, return an editable generated-demand template."""
    from .import_network import parse_network
    from .import_routes import review_demand

    if not isinstance(settings, dict) or settings.keys() - {"demand", "timing", "stage_indices"}:
        raise ValueError("Choose demand, timing and stage_indices in the junction settings.")
    if "demand" in settings and (routes_xml is not None or not isinstance(settings["demand"], dict)):
        raise ValueError("Supply either a fixed .rou.xml or generated demand settings.")
    if not isinstance(net_xml, str) or (routes_xml is not None and not isinstance(routes_xml, str)):
        raise ValueError("Use UTF-8 .net.xml and optional .rou.xml text.")
    if len(net_xml.encode()) + len((routes_xml or "").encode()) > MAX_SOURCE_BYTES:
        raise ValueError(f"Reduce the combined network and routes to {MAX_SOURCE_BYTES:,} bytes or less.")
    review = parse_network(net_xml)
    _control(review, settings)
    review["demand"] = review_demand(review, routes_xml, settings.get("demand"))
    return review


def network_from_bundle(bundle):
    """Recheck original inputs and retain every green. JunctionEnv applies the selection once."""
    bundle = validate_bundle(bundle)
    review = bundle["review"]
    lanes = tuple(review["lanes"])
    origins = {row["index"]: row["from_lane"] for row in review["links"]}
    served = []
    for stage in review["stages"]:
        active = {origins[index] for index in stage["links"]}
        served.append(tuple(i for i, lane in enumerate(lanes) if lane in active))
    return JunctionNetwork(
        xml=bundle["netXml"].encode(), tls=review["tls"], lanes=lanes,
        greens=tuple(stage["state"] for stage in review["stages"]),
        served_lanes=tuple(served),
        stage_names=tuple(f"Phase {stage['phase']}" for stage in review["stages"]),
    )


def write_routes(path, bundle, seed, duration):
    """Write traffic from an already checked bundle."""
    from .import_routes import write_routes as write

    return write(path, bundle, seed, duration)


def route_provenance(bundle, seed, duration):
    mode = bundle["review"]["demand"]["mode"]
    return dict(sha256=bundle["sha256"], demand_mode=mode, repeated_traffic=mode == "fixed",
                route_seed=seed if mode == "generated" else None, duration_s=duration)


def check_import(bundle):
    """Run a bounded, local file-compatibility smoke check using the source programme."""
    bundle = validate_bundle(bundle)
    seconds, seed = 30, 42
    try:
        with TemporaryDirectory(prefix="junctionrl-check-") as directory:
            root = Path(directory)
            (root / "input.net.xml").write_bytes(bundle["netXml"].encode())
            routes = root / "input.rou.xml"
            count = write_routes(routes, bundle, seed, seconds)
            command = [sumo_binary(), "--net-file", "input.net.xml", "--route-files", "input.rou.xml",
                       "--route-steps", "0", "--end", str(seconds), "--seed", str(seed),
                       "--no-step-log", "true", "--summary-output", "summary.xml",
                       "--xml-validation", "never", "--xml-validation.net", "never",
                       "--xml-validation.routes", "never"]
            result = subprocess.run(command, cwd=root, timeout=20, capture_output=True)
            if result.returncode:
                reason = result.stderr.decode("utf-8", "replace").strip()
                raise ValueError(f"SUMO rejected the network or routes. Review them in NetEdit. {reason[:1000]}")
            if len(ET.parse(root / "summary.xml").findall("step")) != seconds:
                raise ValueError("SUMO did not complete the local check. Review network and route errors.")
            return dict(ok=True, seconds=seconds, seed=seed, vehicles=count,
                        routes_sha256=sha256(routes.read_bytes()).hexdigest())
    except subprocess.TimeoutExpired:
        raise ValueError("Local SUMO check timed out. Simplify the network or reduce traffic and check again.") from None
    except (OSError, RuntimeError, ET.ParseError) as exc:
        raise ValueError(f"Local SUMO check failed. Check the SUMO installation and writable temporary space. {exc}") from exc
