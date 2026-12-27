"""Scheduled checkpoint coverage is independent of the recovery inventory."""

import pytest

from junctionrl.experiments.evidence import validate_checkpoint_rows


def test_rounded_history_reconciles_with_committed_models():
    history = {"mode": "periodic", "every_episodes": 10}
    manifest = {"config": {
        "training": {"policy_seeds": [11], "checkpoint_every_episodes": 5},
        "validation": {"traffic_seeds": [23], "history": history},
    }}
    saved = {f"episode-{ep:06d}-abc": ep for ep in (6, 12, 18, 21, 24)}
    names = list(saved)
    selected = [names[1], names[3], names[4]]
    decisions = {11: {name: ep * 12 for name, ep in saved.items()}}
    rows = [dict(checkpoint=name, policy_seed=11, traffic_seed=23, completed_episodes=saved[name],
                 decisions=decisions[11][name], metrics={"scheduled": 15}) for name in selected]
    scores = dict(phase="validation", checkpoints={"11": names[-1]}, history=history,
                  selected_checkpoints={"11": selected}, pairs=rows)
    assert validate_checkpoint_rows(manifest, scores, {11: saved}, decisions=decisions)
    assert not validate_checkpoint_rows(manifest, scores)
    with pytest.raises(ValueError, match="scheduled"):
        validate_checkpoint_rows(manifest, dict(scores, pairs=rows[1:]))
    with pytest.raises(ValueError, match="scheduled"):
        validate_checkpoint_rows(manifest, dict(scores, pairs=rows[1:],
                                 selected_checkpoints={"11": selected[1:]}), {11: saved})
    decisions[11][names[1]] += 1
    with pytest.raises(ValueError, match="committed decisions"):
        validate_checkpoint_rows(manifest, scores, {11: saved}, decisions=decisions)
