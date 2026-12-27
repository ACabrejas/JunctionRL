"""Check recorded observables and unsupported operations without starting SUMO."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from junctionrl.experiments.exposure import exposure
from junctionrl.experiments.network_preview import resolve_spaces
from junctionrl.import_bundle import make_bundle
from junctionrl.import_compat import import_compatibility, validate_import_config, validate_import_environment
from junctionrl.import_study import starter_config


@pytest.fixture(scope="module", params=["fixed", "generated"])
def config(request):
    pytest.importorskip("sumolib")
    directory = Path(__file__).resolve().parents[1] / "examples" / "junctions"

    def read(suffix):
        return (directory / ("three" + suffix)).read_text(encoding="utf-8")

    fixed = request.param == "fixed"
    return starter_config(make_bundle("Spire", read(".net.xml"), read(".rou.xml") if fixed else None,
                                      {} if fixed else json.loads(read("-generated.json"))))


def test_preview_and_repeated_schedule(config):
    env = config["environment"]
    controls = import_compatibility(env)
    review = env["imported"]["review"]
    stages = len(review["stage_indices"])
    width = len(review["lanes"]) + 5
    raw, encoded, action, error = resolve_spaces(env, "traffic_v1")
    assert error is None and raw == width and encoded == width + 2 * (stages - 1)
    assert action["total_outputs"] == stages == controls["stages"]
    assert controls["baselines"] == ["fixed", "queue"]
    repeated = review["demand"]["mode"] == "fixed"
    assert controls["repeated_traffic"] == repeated
    assert any("same scheduled traffic" in msg for msg in exposure(config)["warnings"]) == repeated


def test_unavailable_reward_and_overrides(config):
    env = config["environment"]
    unavailable = import_compatibility(env)["unavailable_rewards"]
    assert "total_delay" in unavailable and "wait_time_ad" in unavailable
    assert "modal_wait_time_ad" in unavailable and "downstream_occupancy" not in unavailable
    with pytest.raises(ValueError, match="Demand-normalized"):
        validate_import_environment(dict(env, reward_combination={"terms": [
            {"name": "queue_integral"}, {"name": "wait_time_ad"}]}))
    with pytest.raises(ValueError, match="stage_indices"):
        validate_import_environment(dict(env, stage_indices=[0, 1]))
    for key in ("reference_controllers", "detector_dropout"):
        with pytest.raises(ValueError, match=key):
            validate_import_config(dict(config, evaluation={key: {"unsupported": True}}))


def test_queue_measurements_use_real_lanes_and_no_vehicle_queries(config):
    gym = pytest.importorskip("gymnasium")
    from junctionrl.experiments.traffic import _settings
    from junctionrl.measurements import MeasuredEnv

    settings = _settings(config["environment"])
    assert "demand" not in settings
    bundle = settings["imported"]
    review = bundle["review"]
    lanes = tuple(review["lanes"])

    class Source(gym.Env):
        imported = bundle
        network = SimpleNamespace(lanes=lanes, tls=review["tls"])
        demand = review["demand"]
        # Neither a vehicle API nor a lane polling API is available.
        _conn = SimpleNamespace(trafficlight=SimpleNamespace(
            getRedYellowGreenState=lambda tls: review["stages"][0]["state"]))

        def reset(self, **kwargs):
            return (), {}

        def step(self, action):
            self.on_second(self._conn, tuple(range(len(lanes))))
            return (), 0, False, False, {"step_duration_s": 1, "sim_time_s": 1}

    measured = MeasuredEnv(Source(), "queue_integral")
    measured._use_reward_fields()
    _, sensors = measured.reset()
    assert sensors["sensor_lanes"] == tuple((lane,) for lane in lanes)
    assert sensors["signal_ids"] == (review["tls"],)
    _, score, _, _, info = measured.step(0)
    assert score == -sum(range(len(lanes)))
    assert info["measurements"].get("demand") == (1500 if review["demand"]["mode"] == "generated" else None)


def test_no_builtin_projection_or_replay():
    pytest.importorskip("gymnasium")
    from junctionrl.offline import project_observation
    from junctionrl.reconstruction import ReplayConfig
    from junctionrl.reference_control import controlled_lane_pairs

    assert project_observation([1, 2], "recorded", scenario="imported") == (1, 2)
    with pytest.raises(ValueError, match="imported"):
        project_observation([1, 2], "queues", scenario="imported")
    with pytest.raises(ValueError, match="imported"):
        ReplayConfig(1, scenario="imported")
    with pytest.raises(ValueError, match="imported"):
        controlled_lane_pairs("imported")


def test_no_batch_learning_on_matching_width():
    pytest.importorskip("torch")
    from junctionrl.batch_learning import _compatibility

    data = SimpleNamespace(datasets=[SimpleNamespace(metadata={"scenario": "imported"})])
    with pytest.raises(ValueError, match="imported"):
        _compatibility(data, 3)
