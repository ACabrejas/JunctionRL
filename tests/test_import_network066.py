"""Review the shipped SUMO source examples, without starting a simulator."""

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from junctionrl.import_network import parse_network


pytest.importorskip("sumolib")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "junctions"


def _source(name="three"):
    return (EXAMPLES / f"{name}.net.xml").read_text(encoding="utf-8")


def test_signal_and_lane_order_come_from_the_programme_and_junction():
    review = parse_network(_source())
    assert review["tls"] == review["junction"] == "spire:hub"
    assert review["program"] == "protected-3"
    assert review["lanes"] == ["quartz.in_0", "ceramic-in_0", "birch+in_0"]
    assert [arm["edge"] for arm in review["approaches"]] == ["quartz.in", "ceramic-in", "birch+in"]
    assert review["links"][0] == dict(index=0, from_lane="quartz.in_0", to_lane="birch+out_0",
                                       from_edge="quartz.in", to_edge="birch+out")
    assert [row["phase"] for row in review["stages"]] == [0, 3, 6]
    assert [row["links"] for row in review["stages"]] == [[0, 1], [2, 3], [4, 5]]
    assert [row["duration_s"] for row in review["stages"]] == [11, 13, 17]
    assert (review["amber_s"], review["all_red_s"]) == (3, 2)


def test_keep_skewed_geometry_and_unambiguous_exit_chain():
    review = parse_network(_source("skewed-four"))
    assert review["continuations"] == {"mica.out-1": "mica.out-tail"}
    assert len(review["geometry"]) == 9
    shape = next(item["shape"] for item in review["geometry"] if item["id"] == "a-mica.in_0")
    assert shape == [[120.51, 45.52], [89.47, 35.51], [6.52, 4.17]]
    assert [row["links"] for row in review["stages"]] == [[1, 3], [0, 2]]


@pytest.mark.parametrize(("original", "changed", "reason"), [
    ('type="static"', 'type="actuated"', "static"),
    ('offset="0"', 'offset="4"', "offset"),
    ('duration="11"', 'duration="11" next="2"', "phase 0"),
    ('duration="11"', 'duration="1.5"', "phase 0"),
    ('duration="3"', 'duration="4"', "uniform yellow"),
    ('state="GGrrrr"', 'state="Ggrrrr"', "protected"),
    ('state="yyrrrr"', 'state="yrrrrr"', "yellow"),
    ('state="rrrrrr"', 'state="Grrrrr"', "all-red"),
    ('linkIndex="0"', 'linkIndex="1"', "linkIndex"),
    ('linkIndex="0"', 'linkIndex="0" linkIndex2="1"', "secondary signal"),
    ('type="dead_end"', 'type="traffic_light"', "one physical"),
    ('foes="001000"', 'foes="001001"', "itself"),
    ('foes="001000"', 'foes="011000"', "asymmetric"),
    ('response="001000"', 'response="011000"', "response and foes"),
    ('fromLane="0"', 'fromLane="-1"', "unknown edge or lane"),
    ('allow="passenger"', 'allow="pedestrian"', "permit passenger"),
    ('</edge>', '<tlLogic id="hidden"/></edge>', "nested"),
    ('</edge>', '<param key="custom" value="unknown"/></edge>', "nested"),
    ('shape="0.11,-1.60', 'shape="nan,-1.60', "non-degenerate"),
])
def test_reject_ambiguous_source(original, changed, reason):
    source = _source()
    assert original in source
    with pytest.raises(ValueError, match=reason):
        parse_network(source.replace(original, changed, 1))


def test_foe_pair_rejected_even_when_yellow_matches():
    root = ET.fromstring(_source())
    phases = root.findall("tlLogic/phase")
    phases[0].set("state", "GGrGrr")
    phases[1].set("state", "yyryrr")
    with pytest.raises(ValueError, match="phase 0 serves conflicting links 0 and 3"):
        parse_network(ET.tostring(root, encoding="unicode"))


def test_no_protected_merge_even_with_false_clear_masks():
    root = ET.fromstring(_source())
    for request in root.findall("junction/request"):
        request.set("response", "000000")
        request.set("foes", "000000")
    phases = root.findall("tlLogic/phase")
    phases[0].set("state", "GGrGrr")
    phases[1].set("state", "yyryrr")
    with pytest.raises(ValueError, match=r"merges protected links 0 and 3 into lane birch\+out_0"):
        parse_network(ET.tostring(root, encoding="unicode"))
