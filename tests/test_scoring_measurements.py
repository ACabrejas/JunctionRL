"""Verify private scoring against complete records without launching SUMO."""

from types import SimpleNamespace

import pytest

from junctionrl.experiments import traffic
from junctionrl.experiments.reward_combination import normalize_combination

gym = pytest.importorskip("gymnasium")


class Junction(gym.Env):
    action_space = gym.spaces.Discrete(2)
    duration = 4
    scenario = "five_leg"
    demand = SimpleNamespace(hourly_rates_by_approach={k: [100] for k in "NESW"})
    network = SimpleNamespace(lanes=("in",))

    def reset(self, **kwargs):
        self.time = self.queries = 0
        self._pedestrian_service = SimpleNamespace(completed_crossings=0)
        self._conn = SimpleNamespace(
            trafficlight=SimpleNamespace(
                getIDList=lambda: ["tls"],
                getRedYellowGreenState=lambda _: "GGyrr"[self.time],
                getControlledLinks=lambda _: [[("in", "out", "")]],
            ),
            lane=SimpleNamespace(
                getEdgeID=lambda lane: lane, getLength=lambda _: 15,
                getLastStepVehicleIDs=self.vehicle_ids, getLastStepOccupancy=lambda _: 0.4,
                getLastStepHaltingNumber=lambda lane: 2 if lane == "out" else 1,
            ),
            vehicle=SimpleNamespace(
                getSpeed=lambda _: 0, getAllowedSpeed=lambda _: 10,
                getMass=lambda _: 900, getWaitingTime=lambda _: float(self.time),
            ),
        )
        return 0, {"sumo_seed": 42}

    def vehicle_ids(self, lane):
        self.queries += 1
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


def episode(env):
    env.reset()
    return [env.step(0), env.step(0)]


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
    for expected, actual in zip(full, reduced, strict=True):
        assert expected[:4] == actual[:4]
        assert expected[4]["signal_intervals"] == actual[4]["signal_intervals"]
        fields = actual[4]["measurements"]
        assert "vehicle_count" not in fields and "wait_seconds" not in fields
        assert all(expected[4]["measurements"][k] == v for k, v in fields.items())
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
    env = traffic._environment(config)
    steps = episode(env)
    assert steps == episode(traffic.make_environment(config))
    assert env.unwrapped.queries == 4
    assert steps[-1][4]["measurements"]["previous_wait_seconds"] == 3
    with pytest.raises(ValueError, match="person_delay_seconds"):
        episode(traffic._environment(dict(kind="junction", reward="person_delay")))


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
