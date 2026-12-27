"""Closed, explicit SUMO vehicle schedules and seeded approach demand."""

from math import fsum
from pathlib import Path
import random
import re
from xml.etree import ElementTree as ET

from .import_xml import parse_xml
from .traffic_accounting import due_vehicles


def _check_element(element, allowed, label):
    extra = element.attrib.keys() - allowed
    if extra:
        raise ValueError(f"Remove unsupported .rou.xml attribute {min(extra)} on {label}.")
    if (element.text or "").strip() or (element.tail or "").strip():
        raise ValueError(f"Remove unexpected .rou.xml text at {label}.")


def _identifier(element):
    name = element.get("id", "")
    if not name or name.startswith("!") or re.search(r"""[\s\\|*'"<>;&]""", name):
        raise ValueError(f"Give .rou.xml {element.tag} {name!r} a valid, unique SUMO id.")
    return name


def _route(element, movements, continuations, label, *, named=False):
    _check_element(element, {"edges", "id"} if named else {"edges"}, label)
    edges = element.get("edges", "").split()
    if len(element) or len(edges) < 2 or len(set(edges)) != len(edges):
        raise ValueError(f"Use a simple .rou.xml {label} with incoming and outgoing edges and no child elements.")
    turn = tuple(edges[:2])
    if turn not in movements:
        raise ValueError(f"Check .rou.xml {label}. No controlled movement from {edges[0]} to {edges[1]}.")
    for start, end in zip(edges[1:], edges[2:]):
        if continuations.get(start) != end:
            raise ValueError(f"Check .rou.xml {label}. No unambiguous exit from {start} to {end}.")
    return turn


def _departure(text, label):
    # SUMO schedules in milliseconds. Do not round a supplied time across a cutoff.
    match = re.fullmatch(r"([0-9]+)(?:\.([0-9]{1,3})0*)?", text)
    if not match or len(match[1].lstrip("0")) > 13:
        raise ValueError(f"Set .rou.xml {label} depart to nonnegative seconds at millisecond precision.")
    millis = int(match[1].lstrip("0") or "0") * 1000 + int((match[2] or "").ljust(3, "0"))
    if millis > (1 << 52) - 1:
        raise ValueError(f"Reduce .rou.xml {label} depart to a time representable in milliseconds.")
    return millis


def _fixed(review, source):
    root = parse_xml(source, "routes")
    _check_element(root, set(), "routes")
    movements = {}
    for link in review["links"]:
        key = (link["from_edge"], link["to_edge"])
        movements.setdefault(key, set()).add(link["from_lane"])
    continuations = review.get("continuations", {})
    named, vehicles = {}, set()
    last = -1
    for element in root:
        if element.tag == "route":
            name = _identifier(element)
            if name in named:
                raise ValueError(f"Rename duplicate .rou.xml route {name}.")
            named[name] = _route(element, movements, continuations, f"route {name}", named=True)
            continue
        if element.tag != "vehicle":
            raise ValueError(f"Replace .rou.xml {element.tag} with explicit passenger vehicles and routes.")
        name = _identifier(element)
        label = f"vehicle {name}"
        _check_element(element, {"id", "depart", "route", "departLane"}, label)
        if name in vehicles:
            raise ValueError(f"Rename duplicate .rou.xml {label}.")
        vehicles.add(name)
        depart = _departure(element.get("depart", ""), label)
        if depart < last:
            raise ValueError(f"Sort .rou.xml departures by time. {label} is out of order.")
        last = depart
        if "route" in element.attrib and not len(element):
            ref = element.get("route")
            if ref not in named:
                raise ValueError(f"Define .rou.xml route {ref!r} before {label}.")
            turn = named[ref]
        elif "route" not in element.attrib and len(element) == 1 and element[0].tag == "route":
            turn = _route(element[0], movements, continuations, label)
        else:
            raise ValueError(f"Give .rou.xml {label} one named route reference or one inline route.")
        lane = element.get("departLane")
        if lane not in (None, "allowed", "best") and f"{turn[0]}_{lane}" not in movements[turn]:
            raise ValueError(f"Check .rou.xml {label} departLane {lane!r} for {turn[0]} to {turn[1]}. "
                             "Use a connected lane index, best or allowed.")
    if not vehicles:
        raise ValueError("Add at least one scheduled vehicle to the .rou.xml file.")
    return dict(mode="fixed", vehicles=len(vehicles), last_depart_s=last / 1000)


def _bounded(value, upper):
    return type(value) in (int, float) and 0 <= value <= upper


def review_demand(review, routes_xml, demand):
    """Return a template only when neither a fixed schedule nor generated settings were supplied."""
    if routes_xml is not None:
        if demand is not None:
            raise ValueError("Choose either the supplied .rou.xml file or generated demand.")
        return _fixed(review, routes_xml)
    if demand is None:
        return dict(mode="generated", approaches=[
            dict(edge=arm["edge"], vehicles_per_hour=0,
                 turns=dict.fromkeys(arm["targets"], 1 / len(arm["targets"]))) for arm in review["approaches"]
        ])
    if (not isinstance(demand, dict) or demand.keys() != {"mode", "approaches"}
            or demand["mode"] != "generated" or not isinstance(demand["approaches"], list)):
        raise ValueError("Use generated demand with one volume and turn split per approach.")
    supplied = {}
    for item in demand["approaches"]:
        if (not isinstance(item, dict) or item.keys() != {"edge", "vehicles_per_hour", "turns"}
                or not isinstance(item["edge"], str)):
            raise ValueError("Supply edge, vehicles_per_hour and turns for each approach.")
        if item["edge"] in supplied:
            raise ValueError(f"Remove duplicate demand for approach {item['edge']}.")
        supplied[item["edge"]] = item
    rows = []
    for arm in review["approaches"]:
        edge, targets = arm["edge"], arm["targets"]
        if edge not in supplied:
            raise ValueError(f"Supply demand for approach {edge}.")
        item = supplied.pop(edge)
        volume, turns = item["vehicles_per_hour"], item["turns"]
        if not _bounded(volume, 3600):
            raise ValueError(f"Use 0 to 3600 vehicles per hour for {edge} (one arrival trial per second).")
        if not isinstance(turns, dict) or turns.keys() != set(targets):
            raise ValueError(f"Specify turns from {edge} to exactly these reachable edges: {', '.join(targets)}.")
        if any(not _bounded(x, 1) for x in turns.values()) or abs(fsum(turns.values()) - 1) > 1e-9:
            raise ValueError(f"Set turn fractions for {edge} between 0 and 1 with a total of 1.")
        rows.append(dict(edge=edge, vehicles_per_hour=volume, turns={key: turns[key] for key in targets}))
    if supplied:
        raise ValueError(f"Remove demand for unknown approach {next(iter(supplied))}.")
    if not any(row["vehicles_per_hour"] for row in rows):
        raise ValueError("Set a positive volume for at least one incoming approach.")
    return dict(mode="generated", approaches=rows)


def write_routes(path: Path, bundle, seed: int, duration: int) -> int:
    """Write a validated schedule in departure order. Keep supplied XML byte-for-byte."""
    review = bundle["review"]
    demand = review["demand"]
    if demand["mode"] == "fixed":
        path.write_bytes(bundle["routesXml"].encode("utf-8"))
        return len(due_vehicles(path, duration))
    streams = []
    for arm, row in zip(review["approaches"], demand["approaches"], strict=True):
        edge, targets = arm["edge"], arm["targets"]
        # Use reviewed topology order even after a canonical JSON round trip sorts map keys.
        weights = [row["turns"][target] for target in targets]
        streams.append((edge, row["vehicles_per_hour"] / 3600, targets, weights,
                        random.Random(f"{seed}:arrivals:{edge}"), random.Random(f"{seed}:turns:{edge}")))
    count = 0
    with path.open("wb") as output:
        output.write(b'<routes>\n')
        for second in range(duration):
            for edge, probability, targets, weights, arrivals, turns in streams:
                if arrivals.random() < probability:
                    target = turns.choices(targets, weights=weights)[0]
                    vehicle = ET.Element("vehicle", id=f"v{count}", depart=str(second), departLane="best")
                    ET.SubElement(vehicle, "route", edges=f"{edge} {target}")
                    output.write(ET.tostring(vehicle, encoding="utf-8") + b"\n")
                    count += 1
        output.write(b'</routes>\n')
    return count
