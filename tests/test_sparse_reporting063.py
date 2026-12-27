"""Generate reports from small committed histories without models or simulation."""

import json

import pytest

from junctionrl.experiments import dashboard, figures, reporting
from junctionrl.experiments.receipts import verify_report
from junctionrl.experiments.storage import write_json


def _run(root, schedule, selected):
    validation = dict(traffic_seeds=[40, 41])
    if schedule:
        validation["history"] = schedule
    config = dict(environment={"scenario": "five_leg"}, algorithm={"name": "ppo"},
                  training=dict(episodes=13, policy_seeds=[15], checkpoint_every_episodes=5),
                  validation=validation, evaluation={"traffic_seeds": [50]})
    write_json(root / "manifest.json", dict(schema_version=1, config=config))
    metric = dict(scheduled=3, inserted=2, arrived=1, routes_sha256="a" * 64, vehicle_time_loss_s=7)
    directory = root / "policies/15"
    names = {episode: f"episode-{episode:06d}-aabbccddee" for episode in (6, 12, 14)}
    for count, name in names.items():
        state = dict(completed_episodes=count, decisions=6 * count, overshoot_episodes=max(0, count - 13),
                     partial_episode_decisions=0, discarded_decisions_on_resume=0,
                     episodes=[dict(episode=i, traffic_metrics=metric) for i in range(1, count + 1)])
        write_json(directory / "checkpoints" / name / "state.json", state)
    write_json(directory / "latest.json", dict(checkpoint=names[14], history=list(names.values())))
    checkpoints = {"15": names[14]}
    for phase, baselines in (("validation", {}), ("evaluation", {"fixed": metric, "queue": metric})):
        pairs = [dict(traffic_seed=seed, policies={"15": metric}, baselines=baselines)
                 for seed in config[phase]["traffic_seeds"]]
        write_json(root / f"{phase}.json", dict(phase=phase, checkpoints=checkpoints, pairs=pairs))
    scores = dict(phase="validation", checkpoints=checkpoints, pairs=[
        dict(traffic_seed=seed, policy_seed=15, checkpoint=names[n], completed_episodes=n,
             decisions=6 * n, metrics=metric) for n in selected for seed in validation["traffic_seeds"]])
    if schedule:
        scores.update(history=schedule, selected_checkpoints={"15": [names[n] for n in selected]})
    write_json(root / "checkpoint-validation.json", scores)
    return scores["pairs"]


@pytest.mark.parametrize("schedule,selected", [
    (dict(mode="periodic", every_episodes=10), [12, 14]),
    (dict(mode="final"), [14]),
])
def test_report_uses_scored_episodes_and_excludes_supplemental(tmp_path, monkeypatch, schedule, selected):
    rows = _run(tmp_path, schedule, selected)
    write_json(tmp_path / "supplemental/request/scores.json", {"pairs": [{"completed_episodes": 6}]})
    monkeypatch.setattr(figures, "draw", lambda *_: [])
    report = reporting.report(tmp_path)
    history = report["policies"][0]["validation_history"]
    assert history == dict(source="checkpoint-validation.json", retained=3,
                           completed_episodes=selected, scores=len(selected) * 2)
    assert report["checkpoint_validation_rows"] == len(rows)
    assert verify_report(tmp_path)["checkpoint_validation"]["rows"] == len(rows)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert f"{len(selected)} of 3 retained" in summary
    assert ("cannot show a trend" in summary) == (len(selected) == 1)
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    embedded, _ = json.JSONDecoder().raw_decode(html.split("const experiment=", 1)[1])
    assert embedded["policies"][0]["validation_history"] == history
    with pytest.raises(ValueError, match="validation history"):
        reporting.validate_history_summary(report, rows, {15: {"first": 12, "last": 14}})
    history["completed_episodes"][0] = 10
    with pytest.raises(ValueError, match="validation history"):
        reporting.validate_history_summary(report, rows)


@pytest.mark.parametrize("filename", ["validation.json", "checkpoint-validation.json"])
def test_schedule_requires_both_measurements(tmp_path, filename):
    _run(tmp_path, {"mode": "final"}, [14])
    (tmp_path / filename).unlink()
    with pytest.raises(ValueError, match="Scheduled validation"):
        next(dashboard.read_run(tmp_path))


def test_legacy_history_stays_optional(tmp_path):
    _run(tmp_path, None, [6, 12, 14])
    (tmp_path / "checkpoint-validation.json").unlink()
    assert "validation_history" not in next(dashboard.read_run(tmp_path))
