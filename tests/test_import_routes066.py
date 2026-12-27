"""Review and write portable traffic without launching a simulator."""

import json
from xml.etree import ElementTree as ET

import pytest

from junctionrl.import_routes import review_demand, write_routes


@pytest.fixture
def network():
    return dict(
        approaches=[
            dict(edge="z-in", lanes=["z-in_0", "z-in_1"], targets=["z.out", "a.out"]),
            dict(edge="a-in", lanes=["a-in_0"], targets=["z.out"]),
        ],
        links=[
            dict(from_edge="z-in", to_edge="z.out", from_lane="z-in_0"),
            dict(from_edge="z-in", to_edge="a.out", from_lane="z-in_1"),
            dict(from_edge="a-in", to_edge="z.out", from_lane="a-in_0"),
        ],
        continuations={"z.out": "tail.1", "tail.1": "tail.2"},
    )


def test_fixed_route_bytes_lane_and_exact_cutoff(network, tmp_path):
    source = ('\ufeff<routes>\r\n'
              '<route id="turn" edges="z-in a.out"/>\r\n'
              '<vehicle id="left" depart="3.999" departLane="1" route="turn"/>\r\n'
              '<vehicle id="other" depart="4.0000" departLane="allowed">'
              '<route edges="a-in z.out tail.1 tail.2"/></vehicle>\r\n</routes>')
    demand = review_demand(network, source, None)
    assert demand == dict(mode="fixed", vehicles=2, last_depart_s=4)
    bundle = dict(routesXml=source, review=dict(network, demand=demand))
    for seed, cutoff, count in [(20, 4, 1), (42, 5, 2)]:
        path = tmp_path / f"{seed}.rou.xml"
        assert write_routes(path, bundle, seed, cutoff) == count
        assert path.read_bytes() == source.encode("utf-8")


@pytest.mark.parametrize(("xml", "hint"), [
    ('<vehicle id="v" depart="1" route="late"/><route id="late" edges="z-in a.out"/>', "late"),
    ('<vehicle id="v" depart="1" route="r"><route edges="z-in a.out"/></vehicle>', "inline"),
    ('<vehicle id="v" depart="1" route="r" departLane="0"/>', "departLane"),
    ('<vehicle id="v" depart="1" route="r" departLane="random"/>', "departLane"),
    ('<vehicle id="v" depart="1" route="r" reroute="true"/>', "reroute"),
    ('<vehicle id="v" depart="1" route="r"><stop lane="z-in_1"/></vehicle>', "inline"),
    ('<vehicle id="v" depart="1" route="r"/>' * 2, "duplicate"),
    ('<vehicle id="v" depart="2" route="r"/><vehicle id="w" depart="1" route="r"/>', "Sort"),
    ('<vehicle id="v" depart="0.9999" route="r"/>', "millisecond"),
    ('<vehicle id="v" depart="triggered" route="r"/>', "nonnegative"),
    ('<vehicle id="v" depart="0"><route edges="z-in z.out tail.2"/></vehicle>', "tail.2"),
    ('<route id="bad" edges="a-in a.out"/>', "a-in"),
    ('<route id="r" edges="z-in z.out"/>', "duplicate"),
    ('<flow id="f" route="r" begin="0" end="60" number="10"/>', "flow"),
    ('<include href="file:///other.rou.xml"/>', "include"),
    ("", "at least one"),
])
def test_refuse_ambiguous_or_incompatible_fixed_traffic(network, xml, hint):
    source = '<routes><route id="r" edges="z-in a.out"/>' + xml + '</routes>'
    with pytest.raises(ValueError, match=hint):
        review_demand(network, source, None)


def test_generated_review_order_seed_streams_and_portability(network, tmp_path):
    demand = review_demand(network, None, None)
    with pytest.raises(ValueError, match="positive volume"):
        review_demand(network, None, demand)
    demand["approaches"][0]["vehicles_per_hour"] = 3600
    demand["approaches"][1]["vehicles_per_hour"] = 1800.5
    demand["approaches"].reverse()
    reviewed = review_demand(network, None, demand)
    assert [row["edge"] for row in reviewed["approaches"]] == ["z-in", "a-in"]
    bundle = dict(review=dict(network, demand=reviewed))
    portable = json.loads(json.dumps(bundle, sort_keys=True))
    data = []
    for seed, item in ((10, bundle), (10, portable), (11, portable)):
        path = tmp_path / "generated.rou.xml"
        count = write_routes(path, item, seed, 60)
        rows = ET.parse(path).findall("vehicle")
        assert len(rows) == count == len({row.get("id") for row in rows})
        times = [int(row.get("depart")) for row in rows]
        assert times == sorted(times) and 0 <= min(times) <= max(times) < 60
        assert all(row.get("departLane") == "best" for row in rows)
        assert review_demand(network, path.read_text(), None)["vehicles"] == count
        data.append(path.read_bytes())
    assert data[0] == data[1] != data[2]


@pytest.mark.parametrize(("key", "value"), [
    ("edge", "other-in"), ("vehicles_per_hour", True), ("vehicles_per_hour", 3601),
    ("vehicles_per_hour", float("nan")), ("vehicles_per_hour", -1),
    ("turns", {"z.out": 1}), ("turns", {"z.out": 0.1, "a.out": 0.2}),
    ("turns", {"z.out": True, "a.out": 0}), ("turns", {"z.out": 1.1, "a.out": -0.1}),
    ("turns", {"z.out": float("inf"), "a.out": 0}), ("turns", {"z.out": 0, "bad": 1}),
])
def test_generated_requires_reachable_finite_per_approach_splits(network, key, value):
    demand = review_demand(network, None, None)
    row = demand["approaches"][0]
    row["vehicles_per_hour"] = 900
    row[key] = value
    with pytest.raises(ValueError, match="z-in"):
        review_demand(network, None, demand)
