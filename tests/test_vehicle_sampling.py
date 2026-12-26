"""No traffic generation or simulator process is needed for these checks."""

from statistics import pvariance
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("waits", [
    [], [0.0], [2.0] * 5, [0.0, 2.0, 7.0], [2.0**52, 2.0**52 + 1],
    [1, 3], [1.5, 5.0], [1.0, 1e-20],
])
def test_wait_variance_preserves_value_and_representation(waits):
    pytest.importorskip("gymnasium")
    from junctionrl.measurements import _wait_variance

    expected = pvariance(waits) if waits else 0
    assert repr(_wait_variance(waits)) == repr(expected)


def test_traci_subscriptions_use_current_tick_and_fall_back_per_field():
    tc = pytest.importorskip("traci.constants")
    from junctionrl._vehicle_sampling import VehicleSubscriptions

    lane, vehicle = Mock(), Mock()
    conn = SimpleNamespace(lane=lane, vehicle=vehicle)
    reads = VehicleSubscriptions(lane, ("in", "in"))
    lane.subscribe.assert_called_once_with("in", (tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
                                                tc.LAST_STEP_VEHICLE_ID_LIST))
    lane.getAllSubscriptionResults.return_value = {"in": {tc.LAST_STEP_VEHICLE_ID_LIST: ("b", "a", "b")}}
    vehicle.getAllSubscriptionResults.return_value = {}
    vehicle.getSubscriptionResults.return_value = {
        tc.VAR_SPEED: 2.0, tc.VAR_ALLOWED_SPEED: 4.0, tc.VAR_WAITING_TIME: 0.0,
    }
    reads.begin_tick(conn)
    assert reads.ids(lane, "in") == ("b", "a", "b")
    assert reads.read(vehicle, "b") == (2.0, 4.0, 0.0)
    vehicle.subscribe.assert_called_once()
    lane.getLastStepVehicleIDs.assert_not_called()
    vehicle.getSpeed.assert_not_called()
    vehicle.getAllowedSpeed.assert_not_called()
    vehicle.getWaitingTime.assert_not_called()

    lane.getAllSubscriptionResults.return_value = {}
    lane.getLastStepVehicleIDs.return_value = ("b",)
    vehicle.getAllSubscriptionResults.return_value = {
        "b": {tc.VAR_SPEED: 0.0, tc.VAR_WAITING_TIME: 1.0},
        "other": {tc.VAR_SPEED: 3.0},
    }
    vehicle.getAllowedSpeed.return_value = 8.0
    reads.begin_tick(conn)
    assert reads.ids(lane, "in") == ("b",)
    assert reads.read(vehicle, "b") == (0.0, 8.0, 1.0)
    vehicle.getAllowedSpeed.assert_called_once_with("b")
    vehicle.getSpeed.assert_not_called()
    vehicle.getWaitingTime.assert_not_called()
    reads.leave(vehicle, "other")
    reads.leave(vehicle, "b")
    vehicle.unsubscribe.assert_called_once_with("b")

    vehicle.getSubscriptionResults.return_value = None
    vehicle.getAllSubscriptionResults.return_value = {}
    vehicle.getSpeed.return_value = 1.0
    vehicle.getWaitingTime.return_value = 2.0
    reads.begin_tick(conn)
    assert reads.read(vehicle, "b") == (1.0, 8.0, 2.0)
    reads.leave(vehicle, "b")  # SUMO already dropped the subscription on arrival.
    vehicle.unsubscribe.assert_called_once_with("b")


def test_direct_wait_reads_only_on_complete_and_partial_endpoints():
    pytest.importorskip("gymnasium")
    from junctionrl.junction_env import JunctionEnv
    from junctionrl.measurements import MeasuredEnv

    base = JunctionEnv(duration=5, decision_s=3)
    lane, vehicle = Mock(), Mock()
    lane.getEdgeID.return_value = "approach"
    lane.getLastStepVehicleIDs.side_effect = lambda name: ("v",) if name == base.network.lanes[0] else ()
    vehicle.getSpeed.return_value = 0.0
    vehicle.getAllowedSpeed.return_value = 10.0
    vehicle.getMass.return_value = 1400.0
    vehicle.getWaitingTime.side_effect = lambda name: float(base.time)
    conn = SimpleNamespace(lane=lane, vehicle=vehicle, trafficlight=SimpleNamespace(getIDList=lambda: []))
    base._conn = conn
    base.time = 0
    base.reset = lambda: (None, {})

    def advance(action):
        seconds = min(base.decision_s, base.duration - base.time)
        for _ in range(seconds):
            base.time += 1
            base.on_second(conn, (1,) * len(base.network.lanes))
        done = base.time == base.duration
        if done:
            vehicle.getWaitingTime.side_effect = AssertionError("read after terminal close")
        return None, 0, done, False, dict(step_duration_s=seconds, sim_time_s=base.time)

    base.step = advance
    measured = MeasuredEnv(base)
    measured.reset()
    assert measured.step(0)[-1]["measurements"]["max_wait_seconds"] == 3
    assert measured.step(0)[-1]["measurements"]["max_wait_seconds"] == 5
    assert vehicle.getWaitingTime.call_count == 2
    assert vehicle.getSpeed.call_count == vehicle.getAllowedSpeed.call_count == 5
    assert vehicle.getMass.call_count == 1
