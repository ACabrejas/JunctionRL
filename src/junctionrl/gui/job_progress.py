"""Join attempt-scoped observations with checkpoints for the current variant."""
from datetime import datetime, timezone
from math import isfinite

from ..experiments.storage import latest_checkpoint, read_json


def _measurements(values):
    return {key: value for key, value in values.items()
            if type(value) in (float, int) and isfinite(value)
            and (key != "meanQueueVehicles" or value >= 0)}


def _config(run):
    manifest = run / "manifest.json"
    try:
        if manifest.resolve() == manifest:
            config = read_json(manifest)["config"]
            if isinstance(config, dict):
                return config
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        pass
    return {}


def checkpoint_scoring(path, row):
    """Read scheduled scores for the selected variant without opening a model."""
    run = path / f"variant-{row['variant']}"
    validation = _config(run).get("validation")
    if not isinstance(validation, dict):
        return None
    history = validation.get("history", {})
    if not isinstance(history, dict):
        return None
    mode = history.get("mode", "all")
    if mode not in ("final", "periodic", "all"):
        return None
    progress = None
    if row["stage"] not in {"train", "resume"}:
        from ..experiments.scoring import score_progress

        try:
            observation = score_progress(run)
            # Final validation during training also publishes to this file.
            started = row.get("checkpointScoringStartedAt")
            if observation and (not started or datetime.fromisoformat(observation["updatedAt"])
                                >= datetime.fromisoformat(started)):
                progress = observation
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return dict(attemptId=row["attemptId"], variant=row["variant"], historyMode=mode, progress=progress)


def _observed(directory, attempt, seed, requested):
    path = directory / f"progress-{attempt}.json"
    try:
        if path.resolve() != path or path.stat().st_size > 4096:
            return None
        data = read_json(path)
        stamp = datetime.fromisoformat(data["updatedAt"])
        age = (datetime.now(timezone.utc) - stamp).total_seconds()
        if (data["schemaVersion"] != 1 or data["attemptId"] != attempt or data["policySeed"] != seed
                or data["requestedEpisodes"] != requested or data["state"] not in {"training", "completed"}
                or not 0 <= age <= 10):
            return None
        fields = ("completedEpisodes", "currentEpisodeDecisions", "decisions")
        if any(type(data[k]) is not int or data[k] < 0 for k in fields):
            return None
        episode = data["currentEpisode"]
        if episode is not None and (type(episode) is not int or episode != data["completedEpisodes"] + 1):
            return None
        live = {k: data[k] for k in (*fields, "currentEpisode", "updatedAt", "state")}
        rate = data.get("attemptDecisionsPerSecond")
        live["attemptDecisionsPerSecond"] = (rate if type(rate) in (float, int) and isfinite(rate) and rate >= 0 else None)
        live.update(_measurements({k: data.get(k) for k in ("meanQueueVehicles", "episodeReturn")}))
        return live
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None


def job_progress(path, row):
    """Keep the saved model counters authoritative when live observations expire."""
    run = path / f"variant-{row['variant']}"
    training = _config(run).get("training", {})
    if not isinstance(training, dict):
        training = {}
    learners = []
    active = row["state"] in {"running", "cancelling"} and row["stage"] in {"train", "resume"}
    requested = training.get("episodes")
    for seed in training.get("policy_seeds", []):
        if type(seed) is not int:
            continue
        directory = run / "policies" / str(seed)
        committed = live = None
        if directory.resolve() == directory:
            try:
                pointer = directory / "latest.json"
                if pointer.resolve() == pointer:
                    _, state = latest_checkpoint(directory)
                    counts = (state["completed_episodes"], state["decisions"]) if state else (0, 0)
                    if all(type(x) is int and x >= 0 for x in counts):
                        committed = dict(episodes=counts[0], decisions=counts[1])
                        for key, source in (("partialEpisodeDecisions", "partial_episode_decisions"),
                                            ("learnerResumeCount", "resume_count"),
                                            ("discardedDecisionsOnResume", "discarded_decisions_on_resume")):
                            if state and type(state.get(source)) is int and state[source] >= 0:
                                committed[key] = state[source]
                        episodes = state.get("episodes", []) if state else []
                        if episodes and isinstance(episodes[-1], dict):
                            episode = episodes[-1]
                            traffic = episode.get("traffic_metrics")
                            committed.update(_measurements(dict(
                                meanQueueVehicles=traffic.get("mean_queue_vehicles") if isinstance(traffic, dict) else None,
                                episodeReturn=episode.get("return"),
                            )))
            except (OSError, ValueError, KeyError, TypeError, OverflowError):
                pass
            if active:
                live = _observed(directory, row["attemptId"], seed, requested)
        learners.append(dict(policySeed=seed, requestedEpisodes=requested, committed=committed,
                             liveStatus="observed" if live else "unknown" if active else "inactive", live=live))
    return dict(attemptId=row["attemptId"], variant=row["variant"], stage=row["stage"], learners=learners)


def recording_failure(path, row, *, recheck=False):
    """Recognise a cap rejection for this exact attempt and approved configuration."""
    if row["state"] != "failed" or row["stage"] not in {"train", "resume"}:
        return None
    run = path / f"variant-{row['variant']}"
    manifest = run / "manifest.json"
    try:
        if manifest.resolve() != manifest:
            return None
        training = read_json(manifest)["config"]["training"]
        cap = training.get("recording", {}).get("byte_limit")
        if type(cap) is not int or cap <= 0:
            return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    for seed in training["policy_seeds"]:
        if type(seed) is not int:
            continue
        policy = run / "policies" / str(seed)
        marker = policy / "recording-blocked.json"
        try:
            if marker.resolve() != marker or marker.stat().st_size > 4096:
                continue
            data = read_json(marker)
            if (data.get("schemaVersion") != 1 or data.get("attemptId") != row["attemptId"]
                    or data.get("policySeed") != seed or data.get("totalCapBytes") != cap):
                continue
            required, additional = data["requiredBytes"], data["additionalBytes"]
            if type(required) is not int or type(additional) is not int or not 0 < additional <= required or required <= cap:
                continue
            if recheck:
                experience = policy / "experience"
                pending = experience / ".pending"
                if pending.resolve() != pending:
                    continue
                required = additional + sum(f.stat().st_size for folder in (experience, pending)
                                            if folder.is_dir() for f in folder.iterdir() if f.is_file())
                if required <= cap:
                    continue
            return dict(policySeed=seed, totalCapBytes=cap, requiredBytes=required)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None
