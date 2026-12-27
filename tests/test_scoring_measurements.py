"""Verify private scoring against complete records without launching SUMO."""

from collections import Counter
from types import SimpleNamespace

import pytest

from junctionrl.experiments import traffic
from junctionrl.experiments.reward_combination import normalize_combination
from junctionrl.junction_env import JunctionEnv
from junctionrl.measurements import MeasuredEnv, _VEHICLE_FIELDS

gym = pytest.importorskip("gymnasium")


class Junction(gym.Env):
    action_space = gym.spaces.Discrete(2)
    duration = 4
    scenario = "five_leg"
    demand = SimpleNamespace(hourly_rates_by_approach={k: [100] for k in "NESW"})
    network = SimpleNamespace(lanes=("in",))

    def reset(self, **kwargs):
        self.time = self.queries = 0
        self.counts = Counter()
        self._pedestrian_service = SimpleNamespace(completed_crossings=0)
        self._conn = SimpleNamespace(
            trafficlight=SimpleNamespace(
                getIDList=lambda: ["tls"],
                getRedYellowGreenState=lambda _: "GGyrr"[self.time],
                getControlledLinks=lambda _: [[("in", "out", "")]],
            ),
            lane=SimpleNamespace(
                getEdgeID=self._count("edge", lambda lane: lane),
                getLength=lambda _: 15,
                getLastStepVehicleIDs=self.vehicle_ids,
                getLastStepOccupancy=lambda _: 0.4,
                getLastStepHaltingNumber=lambda lane: 2 if lane == "out" else 1,
            ),
            vehicle=SimpleNamespace(
                getSpeed=self._count("speed", lambda _: 0),
                getAllowedSpeed=self._count("allowed", lambda _: 10),
                getMass=self._count("mass", lambda _: 900),
                getWaitingTime=self._count("wait", lambda _: float(self.time)),
                getRoadID=self._count("road", lambda _: "out"),
            ),
            simulation=SimpleNamespace(
                getArrivedIDList=self._count("arrived", lambda: ()),
                getStartingTeleportIDList=lambda: (),
                getEndingTeleportIDList=lambda: (),
            ),
        )
        return 0, {"sumo_seed": 42}

    def _count(self, key, fn):
        def wrapped(*args):
            self.counts[key] += 1
            return fn(*args)
        return wrapped

    def vehicle_ids(self, lane):
        self.queries += 1
        self.counts["ids"] += 1
        return ("car",)

    def step(self, action):
        duration = min(3, self.duration - self.time)
        for _ in range(duration):
            self.time += 1
            ped = self._pedestrian_service
            ped.waiting_persons = 4 - self.time
            ped.max_wait_s = self.time
            self.on_second(self._conn, (self.time,))
        info = dict(sim_time_s=self.time, step_duration_s=duration, traffic_metrics={"scheduled": 1})
        return self.time, -99, self.time == self.duration, False, info


def _rich_fixed_hold_junction():
    """Real JunctionEnv (duration=4, decision_s=3) with mocked SUMO connection."""
    base = JunctionEnv(duration=4, decision_s=3)
    lanes = base.network.lanes
    lane0, lane1 = lanes[0], lanes[1]
    counts = Counter()

    def counted(key, fn):
        def wrapped(*args):
            counts[key] += 1
            return fn(*args)
        return wrapped

    # Four ticks (3s decision + 1s partial final decision) exercising:
    # - "a": moving -> stopped -> stopped -> departs onto internal ":j" then clears on "out"
    # - "b": crosses from edge0 to edge1 in one tick (connector jump), stays moving/slow
    # - "c": present tick 1-2, departs tick 3 and arrives immediately
    # - "d": enters on tick 4 (partial final hold)
    schedule = {
        1: {lane0: ("a", "b"), lane1: ("c",)},
        2: {lane0: ("a",), lane1: ("b", "c")},
        3: {lane0: ("a",), lane1: ("b",)},
        4: {lane0: ("d",), lane1: ("b",)},
    }
    speeds = {
        (1, "a"): 6.0, (1, "b"): 4.0, (1, "c"): 0.0,
        (2, "a"): 0.0, (2, "b"): 2.0, (2, "c"): 0.0,
        (3, "a"): 0.0, (3, "b"): 5.0,
        (4, "d"): 3.0, (4, "b"): 0.0,
    }
    allowed = {"a": 12.0, "b": 10.0, "c": 8.0, "d": 15.0}
    masses = {"a": 1200.0, "b": 1800.0, "c": 900.0, "d": 1500.0}
    waits = {
        (1, "a"): 0.0, (1, "b"): 1.0, (1, "c"): 2.0,
        (2, "a"): 1.0, (2, "b"): 1.0, (2, "c"): 3.0,
        (3, "a"): 2.0, (3, "b"): 0.0,
        (4, "d"): 0.0, (4, "b"): 4.0,
    }

    conn = SimpleNamespace(
        trafficlight=SimpleNamespace(
            getIDList=lambda: ["tls"],
            getRedYellowGreenState=lambda _: "GGyrr"[base.time],
            getControlledLinks=lambda _: [[(lane0, "out0", "")]],
        ),
        lane=SimpleNamespace(
            getEdgeID=counted("edge", lambda lane: f"edge_{lane}"),
            getLength=lambda _: 15.0,
            getLastStepVehicleIDs=counted("ids", lambda lane: schedule[base.time].get(lane, ())),
            getLastStepOccupancy=lambda _: 0.3,
            getLastStepHaltingNumber=lambda lane: 1,
        ),
        vehicle=SimpleNamespace(
            getSpeed=counted("speed", lambda v: speeds[(base.time, v)]),
            getAllowedSpeed=counted("allowed", lambda v: allowed[v]),
            getMass=counted("mass", lambda v: masses[v]),
            getWaitingTime=counted("wait", lambda v: waits[(base.time, v)]),
            getRoadID=counted("road", lambda v: "out0" if base.time >= 4 else ":j"),
        ),
        simulation=SimpleNamespace(
            getArrivedIDList=counted("arrived", lambda: ("c",) if base.time == 3 else ()),
            getStartingTeleportIDList=lambda: (),
            getEndingTeleportIDList=lambda: (),
        ),
    )

    def reset(**kwargs):
        base.time = 0
        counts.clear()
        base._conn = conn
        base._pedestrian_service = SimpleNamespace(completed_crossings=0)
        return 0, {"sumo_seed": 42}

    def step(action):
        seconds = min(base.decision_s, base.duration - base.time)
        for _ in range(seconds):
            base.time += 1
            ped = base._pedestrian_service
            ped.waiting_persons = 5 - base.time
            ped.max_wait_s = base.time
            ped.completed_crossings = base.time // 2
            base.on_second(conn, tuple(1 if lane in schedule[base.time] else 0 for lane in lanes))
        info = dict(sim_time_s=base.time, step_duration_s=seconds, traffic_metrics={"scheduled": 4})
        return base.time, -99, base.time == base.duration, False, info

    base.counts = counts
    base.reset = reset
    base.step = step
    return base


def episode(env):
    env.reset()
    return [env.step(0), env.step(0)]


def _assert_scoped_parity(expected_steps, actual_steps):
    for expected, actual in zip(expected_steps, actual_steps, strict=True):
        assert expected[:4] == actual[:4]
        assert expected[4]["signal_intervals"] == actual[4]["signal_intervals"]
        fields = actual[4]["measurements"]
        assert all(expected[4]["measurements"][k] == v for k, v in fields.items())


@pytest.mark.parametrize("reward", [
    "queue_pln", "delta_queue_pln", "queue_integral", "clearance_penalty", "network_pressure",
    "modal_delta_queue_pln", "pedestrian_max_wait", ("queue_integral", "switch_penalty"),
    ("delta_queue", "pedestrian_delay"),
])
def test_unrecorded_scorer_skips_vehicle_reads_and_keeps_partial_holds(monkeypatch, reward):
    monkeypatch.setattr(traffic, "_base_environment", lambda config: Junction())
    config = dict(kind="junction", reward=reward)
    if isinstance(reward, tuple):
        terms = [dict(name=name, weight=0.5) for name in reward]
        config.update(reward="weighted", reward_combination=normalize_combination(
            dict(version=1, terms=terms), pedestrians=1))
    public = traffic.make_environment(config)
    internal = traffic._environment(config)
    full = episode(public)
    reduced = episode(internal)
    assert public.unwrapped.queries == 4
    assert internal.unwrapped.queries == 0
    _assert_scoped_parity(full, reduced)
    for step in reduced:
        fields = step[4]["measurements"]
        assert "vehicle_count" not in fields and "wait_seconds" not in fields
    assert reduced[-1][4]["measurements"]["duration_seconds"] == 1


@pytest.mark.parametrize("profile", ["minimal", "research", "diagnostic"])
def test_recorded_catalogue_keeps_all_measurements(monkeypatch, profile):
    monkeypatch.setattr(traffic, "_base_environment", lambda config: Junction())
    config = dict(kind="junction", reward="queue_pln")
    env = traffic._environment(config, profile=profile)
    assert episode(env) == episode(traffic.make_environment(config, profile=profile))
    assert env.unwrapped.queries == 4


def test_union_keeps_vehicle_history_and_rejects_unavailable_fields(monkeypatch):
    monkeypatch.setattr(traffic, "_base_environment", lambda config: Junction())
    terms = [dict(name=name, weight=1) for name in ("queue_integral", "delta_wait_time")]
    config = dict(kind="junction", reward="weighted",
                  reward_combination=normalize_combination(dict(version=1, terms=terms)))
    public = traffic.make_environment(config)
    env = traffic._environment(config)
    expected = episode(public)
    steps = episode(env)
    _assert_scoped_parity(expected, steps)
    assert env.unwrapped.queries == 4
    assert env.unwrapped.counts["speed"] == 4
    for skipped in ("allowed", "mass", "wait", "arrived", "road", "edge"):
        assert env.unwrapped.counts[skipped] == 0
    assert steps[-1][4]["measurements"]["previous_wait_seconds"] == 3
    assert "vehicle_count" not in steps[-1][4]["measurements"]
    assert "time_loss_seconds" not in steps[-1][4]["measurements"]
    with pytest.raises(ValueError, match="person_delay_seconds"):
        episode(traffic._environment(dict(kind="junction", reward="person_delay")))


@pytest.mark.parametrize("reward,endpoint_only,used_getters,skipped_getters,expected_vehicle_fields", [
    ("average_speed", True, ("speed", "allowed"), ("mass", "wait", "arrived", "road", "edge"),
     {"vehicle_count", "normalized_speed_sum"}),
    ("average_speed_ad", True, ("speed", "allowed"), ("mass", "wait", "arrived", "road", "edge"),
     {"vehicle_count", "normalized_speed_sum"}),
    ("unit_mass_speed", True, ("speed",), ("allowed", "mass", "wait", "arrived", "road", "edge"),
     {"vehicle_count", "speed_sum"}),
    ("mean_momentum", True, ("speed", "mass"), ("allowed", "wait", "arrived", "road", "edge"),
     {"vehicle_count", "momentum_kg_m_s"}),
    ("max_wait", True, ("wait",), ("speed", "allowed", "mass", "arrived", "road", "edge"),
     {"max_wait_seconds"}),
    ("wait_variance", True, ("wait",), ("speed", "allowed", "mass", "arrived", "road", "edge"),
     {"wait_variance_seconds_squared"}),
    ("wait_time", False, ("speed",), ("allowed", "mass", "wait", "arrived", "road", "edge"),
     {"wait_seconds"}),
    ("delta_wait_time", False, ("speed",), ("allowed", "mass", "wait", "arrived", "road", "edge"),
     {"wait_seconds", "previous_wait_seconds"}),
    ("stop_count", False, ("speed",), ("allowed", "mass", "wait", "arrived", "road", "edge"),
     {"stops"}),
    ("delay_fairness", False, ("speed",), ("allowed", "mass", "wait", "arrived", "road", "edge"),
     {"stopped_age_sum_s"}),
    ("time_lost", False, ("speed", "allowed"), ("mass", "wait", "arrived", "road", "edge"),
     {"time_loss_seconds"}),
    ("delta_time_lost", False, ("speed", "allowed"), ("mass", "wait", "arrived", "road", "edge"),
     {"time_loss_seconds", "previous_time_loss_seconds"}),
    ("modal_delay", False, ("speed", "allowed", "edge"), ("mass", "wait", "arrived", "road"),
     {"entry_time_loss_seconds"}),
    ("modal_delta_delay", False, ("speed", "allowed", "edge"), ("mass", "wait", "arrived", "road"),
     {"entry_time_loss_seconds", "previous_entry_time_loss_seconds"}),
    ("throughput", False, ("edge", "arrived", "road"), ("speed", "allowed", "mass", "wait"),
     {"throughput"}),
    ("modal_throughput", False, ("edge", "arrived", "road"), ("speed", "allowed", "mass", "wait"),
     {"throughput"}),
    (("wait_time", "max_wait"), False, ("speed", "wait"), ("allowed", "mass", "arrived", "road", "edge"),
     {"wait_seconds", "max_wait_seconds"}),
    (("wait_time", "average_speed"), False, ("speed", "allowed"), ("mass", "wait", "arrived", "road", "edge"),
     {"wait_seconds", "vehicle_count", "normalized_speed_sum"}),
    (("throughput", "mean_momentum"), False, ("speed", "mass", "edge", "arrived", "road"), ("allowed", "wait"),
     {"throughput", "vehicle_count", "momentum_kg_m_s"}),
])
def test_field_scoped_vehicle_sampling_parity_and_query_witnesses(
    monkeypatch, reward, endpoint_only, used_getters, skipped_getters, expected_vehicle_fields,
):
    monkeypatch.setattr(traffic, "_base_environment", lambda config: _rich_fixed_hold_junction())
    config = dict(kind="junction", reward=reward)
    if isinstance(reward, tuple):
        terms = [dict(name=name, weight=0.5) for name in reward]
        config.update(reward="weighted", reward_combination=normalize_combination(
            dict(version=1, terms=terms), pedestrians=1))
    public = traffic.make_environment(config)
    internal = traffic._environment(config)
    full = episode(public)
    scoped = episode(internal)

    _assert_scoped_parity(full, scoped)
    assert scoped[-1][4]["measurements"]["duration_seconds"] == 1
    lanes = len(internal.unwrapped.network.lanes)
    expected_id_calls = 2 * lanes if endpoint_only else 4 * lanes
    assert public.unwrapped.counts["ids"] == 4 * lanes
    assert internal.unwrapped.counts["ids"] == expected_id_calls
    for getter in used_getters:
        assert internal.unwrapped.counts[getter] > 0
    for getter in skipped_getters:
        assert internal.unwrapped.counts[getter] == 0
    for step in scoped:
        present_vehicle_fields = set(step[4]["measurements"]) & _VEHICLE_FIELDS
        assert present_vehicle_fields == expected_vehicle_fields


def test_mixed_endpoint_and_per_tick_combination_only_queries_endpoint_getters_on_endpoints(monkeypatch):
    monkeypatch.setattr(traffic, "_base_environment", lambda config: _rich_fixed_hold_junction())
    terms = [dict(name="wait_time", weight=0.5), dict(name="average_speed", weight=0.5)]
    config = dict(kind="junction", reward="weighted",
                  reward_combination=normalize_combination(dict(version=1, terms=terms)))
    public = traffic.make_environment(config)
    internal = traffic._environment(config)
    _assert_scoped_parity(episode(public), episode(internal))
    # 10 total vehicle-ticks across ticks 1..4, but only 4 vehicle-ticks on endpoints (ticks 3 and 4).
    assert internal.unwrapped.counts["speed"] == 10
    assert internal.unwrapped.counts["allowed"] == 4


def test_variable_hold_env_still_samples_endpoint_fields_every_tick(monkeypatch):
    monkeypatch.setattr(traffic, "_base_environment", lambda config: Junction())
    config = dict(kind="junction", reward="average_speed")
    public = traffic.make_environment(config)
    internal = traffic._environment(config)
    _assert_scoped_parity(episode(public), episode(internal))
    assert not internal._fixed_hold
    assert internal.unwrapped.counts["ids"] == 4
    assert internal.unwrapped.counts["speed"] == 4
    assert internal.unwrapped.counts["allowed"] == 4
    for skipped in ("mass", "wait", "arrived", "road", "edge"):
        assert internal.unwrapped.counts[skipped] == 0


def test_unknown_field_fails_safe_to_full_vehicle_sampling():
    base = _rich_fixed_hold_junction()
    env = MeasuredEnv(base)
    env._required_fields = frozenset({"wait_seconds", "future_unknown_metric"})
    env._use_reward_fields()
    steps = episode(env)
    assert set(steps[0][4]["measurements"]) >= _VEHICLE_FIELDS
    assert set(steps[1][4]["measurements"]) >= _VEHICLE_FIELDS
    assert base.counts["ids"] == 4 * len(base.network.lanes)
    for getter in ("speed", "allowed", "mass", "wait", "edge", "arrived", "road"):
        assert base.counts[getter] > 0


def test_traci_subscriptions_only_attached_for_per_tick_speed_or_allowed():
    pytest.importorskip("traci.constants")
    FakeConn = type("FakeTraciConnection", (), {"__module__": "traci.connection"})

    def make_traci_env(reward):
        base = _rich_fixed_hold_junction()
        orig_reset = base.reset

        def reset(**kwargs):
            state, info = orig_reset(**kwargs)
            raw = base._conn
            conn = FakeConn()
            conn.trafficlight = raw.trafficlight
            conn.simulation = raw.simulation
            conn.lane = SimpleNamespace(
                getEdgeID=raw.lane.getEdgeID,
                getLength=raw.lane.getLength,
                getLastStepVehicleIDs=raw.lane.getLastStepVehicleIDs,
                getLastStepOccupancy=raw.lane.getLastStepOccupancy,
                getLastStepHaltingNumber=raw.lane.getLastStepHaltingNumber,
                subscribe=lambda lane, fields: None,
                getAllSubscriptionResults=lambda: {},
            )
            conn.vehicle = SimpleNamespace(
                getSpeed=raw.vehicle.getSpeed,
                getAllowedSpeed=raw.vehicle.getAllowedSpeed,
                getMass=raw.vehicle.getMass,
                getWaitingTime=raw.vehicle.getWaitingTime,
                getRoadID=raw.vehicle.getRoadID,
                subscribe=lambda v, fields: None,
                unsubscribe=lambda v: None,
                getSubscriptionResults=lambda v: None,
                getAllSubscriptionResults=lambda: {},
            )
            base._conn = conn
            return state, info

        base.reset = reset
        env = MeasuredEnv(base, reward=reward)
        env._use_reward_fields()
        env.reset()
        return env

    assert make_traci_env("wait_time")._subscriptions is not None
    assert make_traci_env("time_lost")._subscriptions is not None
    assert make_traci_env("average_speed")._subscriptions is None
    assert make_traci_env("max_wait")._subscriptions is None
    assert make_traci_env("throughput")._subscriptions is None
    assert make_traci_env("queue_pln")._subscriptions is None


def test_evaluation_uses_scores_without_vehicle_queries(monkeypatch):
    base = Junction()
    base.baseline = lambda name: 0
    monkeypatch.setattr(traffic, "_base_environment", lambda config: base)
    config = dict(kind="junction", reward="queue_pln")
    model = SimpleNamespace(predict=lambda state, deterministic: (0, None))
    assert traffic.learned_metrics(config, 42, model) == {"scheduled": 1}
    assert base.queries == 0
    assert traffic.baseline_metrics(config, 42, "fixed") == {"scheduled": 1}
    assert base.queries == 0
