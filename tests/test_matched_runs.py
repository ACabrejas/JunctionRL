"""Local runs keep explicit seeds through training and held-out evaluation."""

import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import pytest

from junctionrl.cli import main
from junctionrl.experiments.config import demand_profile, load_config
from junctionrl.experiments.storage import latest_checkpoint, model_digest, read_json, retained_checkpoints
from junctionrl.junctions import write_routes


CONFIGS = Path(__file__).resolve().parents[1] / "examples" / "configs"


def test_check_config(tmp_path, monkeypatch, capsys):
    pytest.importorskip("yaml")
    monkeypatch.chdir(tmp_path)
    for seconds in (9, 6):
        path = CONFIGS / f"matched-{seconds}s.yaml"
        main(["check-config", "--config", str(path)])
        checked = json.loads(capsys.readouterr().out)
        assert checked == {"version": version("junctionrl"), "config": load_config(path)}
        config = checked["config"]
        assert config["training"]["policy_seeds"] == [11, 12, 13]
        assert config["environment"]["decision_s"] == seconds
        assert config["training"]["traffic_seeds"] == list(range(101, 107))
        assert config["validation"]["traffic_seeds"] == [23]
        assert config["evaluation"]["traffic_seeds"] == [24, 25]
    assert not list(tmp_path.iterdir())
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("training: [", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["check-config", "--config", str(invalid)])
    assert error.value.code == 2
    assert not capsys.readouterr().out


@pytest.fixture(scope="module")
def expected_routes(tmp_path_factory):
    # Compare both intervals to the same reference plan, including exact turns
    # and departure times. Equal vehicle counts would not establish this.
    routes = tmp_path_factory.mktemp("routes") / "expected.rou.xml"
    expected_routes = {}
    for draw in [*range(101, 107), 23, 24, 25]:
        write_routes(routes, "protected_cross", demand_profile("arterial"), draw, 108)
        expected_routes[draw] = sha256(routes.read_bytes()).hexdigest()
    return expected_routes


@pytest.mark.parametrize("seconds", [9, 6])
def test_matched_local_run(seconds, tmp_path, monkeypatch, expected_routes):
    pytest.importorskip("yaml")
    pytest.importorskip("libsumo")
    pytest.importorskip("stable_baselines3")
    monkeypatch.setenv("RL_TSC_BACKEND", "libsumo")
    # Check the full published lists above. Two learners exercise the shared
    # traffic schedule and independent policy checkpoints at both cadences.
    config = load_config(CONFIGS / f"matched-{seconds}s.yaml")
    seeds = [11, 13]
    config["training"]["policy_seeds"] = seeds
    path = tmp_path / "matched.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")
    run = tmp_path / "run"
    args = ["--run", str(run)]
    main(["train", "--config", str(path), *args])
    assert read_json(run / "manifest.json")["config"] == config
    assert config["environment"]["duration_s"] == 108
    assert config["environment"]["decision_s"] == seconds
    assert config["algorithm"]["name"] == "ppo"
    traffic = list(range(101, 107))
    for seed in seeds:
        checkpoint, state = latest_checkpoint(run / "policies" / str(seed))
        for saved, _, _ in retained_checkpoints(checkpoint):
            assert model_digest(saved) == read_json(saved / "state.json")["model_sha256"]
        assert [episode["traffic_seed"] for episode in state["episodes"]] == traffic
        assert [episode["traffic_metrics"]["routes_sha256"] for episode in state["episodes"]] == [
            expected_routes[draw] for draw in traffic
        ]
        assert state["decisions"] == 6 * (108 // seconds)

    main(["validate-checkpoints", *args])
    rows = read_json(run / "checkpoint-validation.json")["pairs"]
    assert all(row["metrics"]["routes_sha256"] == expected_routes[23] for row in rows)
    assert sorted((r["policy_seed"], r["completed_episodes"], r["traffic_seed"]) for r in rows) == [
        (seed, episode, 23) for seed in seeds for episode in (2, 4, 6)
    ]
    assert not (run / "evaluation.json").exists()
    main(["evaluate", *args])
    pairs = read_json(run / "evaluation.json")["pairs"]
    assert [p["traffic_seed"] for p in pairs] == [24, 25]
    for pair in pairs:
        assert set(pair["policies"]) == set(map(str, seeds))
        assert set(pair["baselines"]) == {"fixed", "queue"}
        for metrics in [*pair["policies"].values(), *pair["baselines"].values()]:
            assert metrics["routes_sha256"] == expected_routes[pair["traffic_seed"]]
    main(["report", *args])
    assert read_json(run / "report.json")["routes_verified"] is True
    assert (run / "summary.md").is_file()
