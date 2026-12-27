"""Imported signal clock, lane identity and accounting with an injected TraCI connection."""

from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("traci")

import junctionrl
from junctionrl import junction_env
from junctionrl.junction_builder import JunctionNetwork


@pytest.fixture
def signal(monkeypatch):
    network = JunctionNetwork(
        b"<net/>", "spire:hub", ("Gr", "GG", "rG"), ("quartz.in_3", "birch+in_0"),
        ((1,), (0, 1), (0,)), ("first", "both", "last"),
    )
    review = dict(
        program="protected-A", stage_indices=[0, 2], fixed_green_s=2,
        timing=dict(minimum_green_s=2, maximum_green_s=5, amber_s=2, all_red_s=1),
        demand=dict(mode="fixed", vehicles=1), approaches=[{}, {}],
        links=[dict(index=0, from_lane="birch+in_0", to_lane="out_1"),
               dict(index=1, from_lane="quartz.in_3", to_lane="out_2")],
    )
    fixture = SimpleNamespace(
        bundle=dict(review=review), subscribed=[], states=[], program=review["program"],
        groups=[[("birch+in_0", "out_1", ":internal")], [("quartz.in_3", "out_2", ":other")]],
        closed=False,
    )

    def routes(path, bundle, seed, duration):
        fixture.route_bytes = b'<routes>\r\n<vehicle id="v" depart="0"/>\r\n</routes>'
        path.write_bytes(fixture.route_bytes)
        return 1

    def subscribe(lane, variables):
        fixture.subscribed.append(lane)
        fixture.halt, = variables

    def close():
        fixture.trips.write_bytes(b'<tripinfos><tripinfo id="v" depart="-1" arrival="-1"/></tripinfos>')
        fixture.closed = True

    def start(command):
        for flag in ("--xml-validation", "--xml-validation.net", "--xml-validation.routes"):
            assert command[command.index(flag) + 1] == "never"
        assert Path(command[command.index("--net-file") + 1]).read_bytes() == network.xml
        fixture.trips = Path(command[command.index("--tripinfo-output") + 1])
        return SimpleNamespace(
            close=close, simulationStep=lambda: None,
            simulation=SimpleNamespace(getStartingTeleportNumber=lambda: 0, getCollidingVehiclesNumber=lambda: 0),
            trafficlight=SimpleNamespace(
                getProgram=lambda tls: fixture.program,
                getControlledLinks=lambda tls: fixture.groups,
                setRedYellowGreenState=lambda tls, state: fixture.states.append((tls, state))),
            lane=SimpleNamespace(subscribe=subscribe, getAllSubscriptionResults=lambda: {
                "birch+in_0": {fixture.halt: 0}, "quartz.in_3": {fixture.halt: 1},
            }),
        )

    facade = SimpleNamespace(network_from_bundle=lambda bundle: network, write_routes=routes,
                             route_provenance=lambda bundle, seed, duration: dict(seed=seed, seconds=duration))
    monkeypatch.setitem(sys.modules, "junctionrl.import_sumo", facade)
    monkeypatch.setattr(junctionrl, "import_sumo", facade, raising=False)
    monkeypatch.setattr(junction_env, "_sumo_binary", lambda: "stub")
    monkeypatch.setattr(junction_env, "_start_connection", start)
    return fixture


def test_imported_signal_preserves_review_order_and_all_clearances(signal):
    env = junction_env.JunctionEnv("imported", imported=signal.bundle, decision_s=1, duration=6)
    signal.bundle["review"]["stage_indices"].clear()  # Caller edits cannot alter the approved clock.
    env.reset(options={"sumo_seed": 33})
    assert signal.subscribed == ["quartz.in_3", "birch+in_0"]
    assert env.stage_names == ("first", "last")
    assert env.action_space.n == 2
    assert env.baseline("fixed") == 0
    observed = []
    for request in (1, 1, 1, 0, 0, 0):
        obs, _, done, _, info = env.step(request)
        assert env.observation_space.contains(obs) and obs[:2].tolist() == [1, 0]
        observed.append(info["signal_execution"]["intervals"][0]["state"])
        if env.time == 2:
            assert env.baseline("fixed") == env.baseline("queue") == 1
    assert done and signal.closed
    assert observed == ["Gr", "Gr", "yr", "yr", "rr", "rG"]
    assert signal.states == [("spire:hub", state) for state in ("Gr", "yr", "rr", "rG")]
    metrics = info["traffic_metrics"]
    assert metrics["signal_service"]["stage_indices"] == [0, 2]
    assert metrics["signal_service"]["green_seconds_by_link"] == [2, 1]
    assert metrics["routes_sha256"] == sha256(signal.route_bytes).hexdigest()
    assert metrics["imported"] == dict(seed=33, seconds=6)


@pytest.mark.parametrize("change", ["program", "order", "group"])
def test_import_drift_closes_before_sending_signal(signal, change):
    if change == "program":
        signal.program = "other"
    elif change == "order":
        signal.groups.reverse()
    else:
        signal.groups[0].extend(signal.groups[1])
    env = junction_env.JunctionEnv("imported", imported=signal.bundle)
    with pytest.raises(ValueError, match="programme|link 0"):
        env.reset()
    assert signal.closed and not signal.states and not signal.subscribed


@pytest.mark.parametrize("override", [
    dict(pedestrians=1), dict(stage_indices=[0, 1]), dict(fixed_green_s=6),
    dict(evaluation_reference=("max_pressure", {})), dict(detector_dropout={}),
])
def test_import_blocks_conflicting_options(signal, override):
    with pytest.raises(ValueError, match="Remove separate overrides"):
        junction_env.JunctionEnv("imported", imported=signal.bundle, **override)
