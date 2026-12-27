"""Resolve a protected, vehicle-only SUMO junction without changing its programme."""

from decimal import Decimal, InvalidOperation
from gzip import compress
from io import BytesIO
from itertools import combinations
from math import isfinite

from .import_xml import parse_xml


def _require(condition, message):
    if not condition:
        raise ValueError(f"Network .net.xml: {message}. Correct the network in NetEdit and export it again.")


def _identifier(element):
    name = element.get("id", "")
    _require(name and not any(c.isspace() for c in name), f"invalid {element.tag} ID {name!r}")
    return name


def _check_source(root):
    allowed = {"location", "type", "edge", "tlLogic", "junction", "connection"}
    children = {"edge": "lane", "junction": "request", "tlLogic": "phase"}
    for element in root:
        _require(element.tag in allowed, f"unsupported network element {element.tag}")
        for child in element:
            _require(child.tag == children.get(element.tag) and not len(child),
                     f"unsupported nested data in {element.tag} {element.get('id', '')} at {child.tag}")
    signals = [node for node in root.findall("junction") if node.get("type", "").startswith("traffic_light")]
    _require(len(signals) == 1 and signals[0].get("type") == "traffic_light",
             "select one physical traffic_light junction without right turns on red")
    hub = _identifier(signals[0])
    programs = root.findall("tlLogic")
    _require(len(programs) == 1 and programs[0].get("type") == "static",
             "keep one existing static tlLogic programme")
    logic = programs[0]
    tls = _identifier(logic)
    _require(logic.get("programID") and logic.get("programID") != "off", f"invalid programme on {tls}")
    _require(logic.get("offset") is not None and Decimal(logic.get("offset")) == 0,
             f"controller {tls} must start at phase zero with zero offset")
    for index, phase in enumerate(logic):
        _require(not phase.attrib.keys() - {"state", "duration", "name"} and not len(phase),
                 f"phase {index} must have fixed duration and no custom next transition")
    nodes = set()
    for node in root.findall("junction"):
        name = _identifier(node)
        _require(name not in nodes, f"duplicate junction {name}")
        nodes.add(name)
        _require(name.startswith(":") == (node.get("type") == "internal"),
                 f"invalid internal junction ID {name}")
        _require(node.get("type") in {"traffic_light", "internal", "dead_end", "priority", "unregulated"},
                 f"unsupported junction type at {name}")
        _require(all(isfinite(float(node.get(axis, "nan"))) for axis in ("x", "y")),
                 f"missing or nonfinite coordinates at junction {name}")

    edges, internal, neighbours = {}, set(), {}
    for edge in root.findall("edge"):
        name = _identifier(edge)
        function = edge.get("function", "")
        _require(function in {"", "internal"} and name.startswith(":") == (function == "internal"),
                 f"unsupported edge {name}, remove pedestrian crossings or walking areas")
        _require(name not in edges and edge.findall("lane"), f"duplicate or empty edge {name}")
        edges[name] = edge
        if not function:
            _require(edge.get("from") in nodes and edge.get("to") in nodes and edge.get("from") != edge.get("to"),
                     f"edge {name} needs two distinct junctions")
            start, end = edge.get("from"), edge.get("to")
            neighbours.setdefault(start, set()).add(end)
            neighbours.setdefault(end, set()).add(start)
        for index, lane in enumerate(edge.findall("lane")):
            lane_id = _identifier(lane)
            _require(lane_id == f"{name}_{index}" and lane.get("index") == str(index),
                     f"lane {lane_id} disagrees with lane order on edge {name}")
            if function:
                internal.add(lane_id)
    for name in nodes:
        if name != hub and not name.startswith(":"):
            _require(1 <= len(neighbours.get(name, ())) <= 2,
                     f"junction {name} must be a road endpoint or geometry-only continuation")
    for conn in root.findall("connection"):
        origin, target = conn.get("from"), conn.get("to")
        label = f"connection {origin} to {target}"
        for direction in ("from", "to"):
            edge, lane = edges.get(conn.get(direction)), conn.get(direction + "Lane", "")
            _require(edge is not None and lane.isdecimal() and int(lane) < len(edge.findall("lane")),
                     f"unknown edge or lane {lane} at {label}")
        _require("via" not in conn.attrib or conn.get("via") in internal, f"invalid via lane at {label}")
        controlled = edges[origin].get("to") == hub
        _require((conn.get("tl") == tls and "linkIndex" in conn.attrib) if controlled
                 else "tl" not in conn.attrib and "linkIndex" not in conn.attrib,
                 f"{label} does not match the sole controller {tls} at {hub}")
        _require("linkIndex2" not in conn.attrib, f"secondary signal index on {label}")
    return signals[0], logic


def _read(text):
    try:
        import sumolib
    except ImportError:
        raise ValueError("Install the JunctionRL SUMO extra to import .net.xml files.") from None
    # readNet probes for gzip by consuming bytes. Use a seekable gzip stream
    # so no supplied value is ever interpreted as a filename or source URL.
    source = BytesIO(compress(text.encode("utf-8"), compresslevel=0))
    try:
        return sumolib.net.readNet(source, withPrograms=True, withFoes=True, withInternal=True,
                                   lxml=False, maxcache=0)
    except Exception as error:
        raise ValueError("SUMO could not read .net.xml. Check lane, connection and phase attributes "
                         f"in NetEdit ({error}).") from error


def _geometry(net, node):
    geometry, incoming, outgoing = [], set(), set()
    roads, forward, backward = set(), {}, {}
    for edge in net.getEdges(withInternal=True):
        name = edge.getID()
        for lane in edge.getLanes():
            label = lane.getID()
            shape = lane.getShape()
            _require(lane.allows("passenger"), f"lane {label} must permit passenger cars")
            _require(all(isfinite(x) and x > 0 for x in (lane.getSpeed(), lane.getLength(), lane.getWidth())),
                     f"lane {label} requires finite positive length, speed and width")
            _require(len(set(shape)) >= 2 and all(isfinite(v) for point in lane.getShape3D() for v in point),
                     f"lane {label} needs a finite, non-degenerate shape")
            if not edge.getFunction():
                geometry.append(dict(id=label, edge=name, shape=[list(point) for point in shape]))
        if edge.getFunction():
            continue
        roads.add(name)
        if edge.getToNode() == node:
            incoming.add(name)
        if edge.getFromNode() == node:
            outgoing.add(name)
        for target, connections in edge.getOutgoing().items():
            dest = target.getID()
            _require(edge.getToNode() == target.getFromNode() and not target.getFunction(),
                     f"disconnected movement {name} to {dest}")
            for conn in connections:
                _require(conn.allows("passenger"), f"movement {name} to {dest} does not permit passenger cars")
            if edge.getToNode() != node:
                _require(name not in forward and dest not in backward,
                         f"extra intersection or ambiguous continuation from {name} to {dest}")
                forward[name], backward[dest] = dest, name

    # Geometry-only road splits are fine. Every road must belong to exactly
    # one unbranched chain entering or leaving the controlled intersection.
    seen = set()
    for starts, steps in ((incoming, backward), (outgoing, forward)):
        for name in starts:
            while name is not None:
                _require(name not in seen, f"cycle or ambiguous approach at {name}")
                seen.add(name)
                name = steps.get(name)
    _require(seen == roads, f"disconnected road or additional intersection at {min(roads - seen, default='')}")
    return geometry, forward


def _mapping(net, node, junction, tls):
    lanes = junction.get("incLanes", "").split()
    expected = {lane.getID() for edge in node.getIncoming() if not edge.getFunction() for lane in edge.getLanes()}
    _require(lanes and len(lanes) == len(expected) and set(lanes) == expected,
             f"junction {node.getID()} incLanes must list each incoming lane once")
    controlled = [conn for conn in node.getConnections() if not conn.getFrom().getFunction()]
    count = len(controlled)
    _require(count and len(junction.findall("request")) == count,
             f"junction {node.getID()} needs one request and conflict mask per movement")
    for index, request in enumerate(junction.findall("request")):
        _require(request.get("index") == str(index), f"invalid or out-of-order request {index}")
        for field in ("foes", "response"):
            bits = request.get(field, "")
            _require(len(bits) == count and not set(bits) - set("01"), f"invalid {field} mask at request {index}")
        _require(int(request.get("response"), 2) & ~int(request.get("foes"), 2) == 0,
                 f"response and foes disagree at request {index}")
    for i in range(count):
        _require(not node.areFoes(i, i), f"request {i} conflicts with itself")
        for j in range(i):
            _require(node.areFoes(i, j) == node.areFoes(j, i), f"asymmetric foes at requests {i} and {j}")

    links, requests = [], []
    movements = set()
    for index, conn in enumerate(sorted(controlled, key=lambda c: c.getTLLinkIndex())):
        _require(conn.getTLSID() == tls and conn.getTLLinkIndex() == index,
                 f"use one movement per consecutive linkIndex on {tls}, expected {index}")
        start, end = conn.getFromLane().getID(), conn.getToLane().getID()
        _require((start, end) not in movements, f"duplicate movement {start} to {end}")
        movements.add((start, end))
        links.append(dict(index=index, from_lane=start, to_lane=end,
                          from_edge=conn.getFrom().getID(), to_edge=conn.getTo().getID()))
        requests.append(conn.getJunctionIndex())
    _require(sorted(requests) == list(range(count)), f"ambiguous request mapping on {tls}")
    approaches = {}
    for label in lanes:
        edge = net.getLane(label).getEdge().getID()
        arm = approaches.setdefault(edge, dict(edge=edge, lanes=[], targets=[]))
        arm["lanes"].append(label)
        targets = [link["to_edge"] for link in links if link["from_lane"] == label]
        _require(targets, f"no controlled movement on incoming lane {label}")
        arm["targets"].extend(target for target in targets if target not in arm["targets"])
    return lanes, list(approaches.values()), links, requests


def _program(logic, node, requests, links):
    _require(len(logic) >= 6 and len(logic) % 3 == 0,
             "supply at least two complete green, yellow, all-red phase triples")
    stages, durations = [], []
    for i, phase in enumerate(logic):
        seconds = Decimal(phase.get("duration", "NaN"))
        _require(seconds.is_finite() and 0 < seconds < 2**53
                 and seconds == seconds.to_integral_value(), f"phase {i} needs positive whole seconds")
        durations.append(int(seconds))
    for i in range(0, len(logic), 3):
        state = logic[i].get("state", "")
        _require(len(state) == len(requests) and "G" in state and not set(state) - set("Gr"),
                 f"phase {i} must use protected G or r for every link")
        _require(logic[i+1].get("state") == state.replace("G", "y"),
                 f"phase {i+1} must turn every preceding green to yellow")
        _require(logic[i+2].get("state") == "r" * len(requests),
                 f"phase {i+2} must clear every movement with all-red")
        _require(durations[i+1:i+3] == durations[1:3], f"use uniform yellow and all-red durations at phase {i+1}")
        indices = [k for k, light in enumerate(state) if light == "G"]
        # SUMO's left-to-right TLS indices are freely assignable. Foes use
        # geometric junction request indices and right-to-left bit order.
        for a, b in combinations(indices, 2):
            _require(not node.areFoes(requests[a], requests[b]), f"phase {i} serves conflicting links {a} and {b}")
            _require(links[a]["to_lane"] != links[b]["to_lane"],
                     f"phase {i} merges protected links {a} and {b} into lane {links[a]['to_lane']}")
        _require(all(s["state"] != state for s in stages), f"phase {i} duplicates another controllable green")
        stages.append(dict(index=len(stages), phase=i, state=state, duration_s=durations[i], links=indices))
    covered = {link for stage in stages for link in stage["links"]}
    for index in range(len(requests)):
        _require(index in covered, f"link {index} has no protected green")
    return stages, durations[1], durations[2]


def parse_network(net_xml: str) -> dict:
    """Return only portable facts validated against the original SUMO network."""
    root = parse_xml(net_xml, "net")
    try:
        junction, logic = _check_source(root)
        tls = logic.get("id")
        net = _read(net_xml)
        node = net.getNode(junction.get("id"))
        geometry, continuations = _geometry(net, node)
        lanes, approaches, links, requests = _mapping(net, node, junction, tls)
        stages, amber, red = _program(logic, node, requests, links)
        return dict(tls=tls, junction=node.getID(), program=logic.get("programID"), lanes=lanes,
                    approaches=approaches, geometry=geometry, continuations=continuations,
                    links=links, stages=stages, amber_s=amber, all_red_s=red)
    except (KeyError, TypeError, IndexError, AttributeError, InvalidOperation, OverflowError) as error:
        raise ValueError("Invalid .net.xml geometry or signal programme. Re-export it using NetEdit.") from error
