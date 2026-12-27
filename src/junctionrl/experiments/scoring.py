"""Persist one verified validation draw at a time, independent of held-out evaluation."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import monotonic

from .config import traffic_split
from .evidence import accounting
from .housekeeping import _directory, _file
from .storage import (latest_checkpoint, manifest, model_digest, policy_directory, read_json,
                      retained_checkpoints, runtime, verified_model_digest, write_json)
from .validation_schedule import selected_indices


def _digest(document):
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _safe_folder(folder):
    if folder.absolute() != folder.resolve():
        raise ValueError("Scoring paths cannot be redirected.")
    if folder.exists():
        _directory(folder)
    return folder


def score_progress(run, request_id=None):
    """Read the most recent observation, without loading a model or importing the learner."""
    folder = Path(run)
    if request_id not in (None, "scheduled"):
        if not isinstance(request_id, str) or not re.fullmatch("[a-f0-9]{64}", request_id):
            raise ValueError("Invalid scoring request ID.")
        folder = folder / "supplemental" / request_id
    path = _safe_folder(folder) / "validation-progress.json"
    if _file(path, missing_ok=True) is None:
        return None
    data = read_json(path)
    if (not isinstance(data, dict) or data.get("requestId") != (request_id or "scheduled")
            or data.get("state") not in ("running", "failed", "pairs_complete", "completed")
            or any(type(data.get(k)) is not int for k in ("completed", "total", "reused"))
            or not 0 <= data["reused"] <= data["completed"] <= data["total"]):
        raise ValueError("Invalid scoring progress. Recheck the saved receipts.")
    return data


def scheduled_targets(config, latest, *, final_only=False):
    """Resolve actual retained models, preserving learner and checkpoint order."""
    traffic_split(config)
    targets = []
    for key, final in latest.items():
        if final_only:
            state = read_json(final / "state.json")
            records = [(final, state["completed_episodes"], state["decisions"])]
        else:
            records = list(retained_checkpoints(final))
        if not records or records[-1][0] != final:
            raise ValueError("Missing final retained checkpoint.")
        indices = selected_indices(config["training"], config["validation"].get("history"),
                                   (record[1] for record in records))
        for index in indices:
            path, count, decisions = records[index]
            _safe_folder(path)
            digest = verified_model_digest(path, config=config)
            targets.append((int(key), path, count, decisions, digest))
    return targets


def _work(run, config, targets, run_runtime, folder, refresh=False):
    """Use a unique receipt path per model/draw. Validate all cached work before simulating."""
    provenance = _digest(dict(manifest=read_json(run / "manifest.json"), runtime=run_runtime))
    # Leave room for staging beneath long Windows workspace paths. The full
    # provenance and model digest remain bound into every receipt.
    root = folder if folder is not None else run / "validation-cache" / provenance[:24]
    cache = _safe_folder(root / "pairs")
    work = {}
    demand = {}
    for seed, path, count, decisions, digest in targets:
        for traffic in config["validation"]["traffic_seeds"]:
            fields = dict(policy_seed=seed, checkpoint=path.name, completed_episodes=count,
                          decisions=decisions, traffic_seed=traffic)
            key = _digest(fields)[:24]
            if key in work:
                raise ValueError("Duplicate scoring pair.")
            file = cache / (key + ".json")
            binding = _digest(dict(provenance=provenance, model_sha256=digest, fields=fields))
            row = None
            if _file(file, missing_ok=True) and not refresh:
                try:
                    receipt = read_json(file)
                    if (not isinstance(receipt, dict) or receipt.get("binding") != binding
                            or receipt.get("checksum") != _digest([binding, receipt.get("metrics")])):
                        raise ValueError("Checksum or binding mismatch.")
                    row = dict(fields, metrics=receipt["metrics"])
                    _check_metrics(row, demand)
                except (KeyError, TypeError, ValueError, AttributeError) as error:
                    raise ValueError(f"Stale or corrupt validation receipt {file}. "
                                     "Restore the matching receipt from backup.") from error
            work[key] = (path, digest, file, fields, binding, row)
    return work, demand


def _check_metrics(row, demand):
    metrics = row["metrics"]
    accounting(metrics)
    traffic = row["traffic_seed"]
    route = metrics.get("routes_sha256")
    if "scheduled" not in metrics or (route is not None and (
            not isinstance(route, str) or not re.fullmatch("[a-f0-9]{64}", route))):
        raise ValueError("Invalid validation traffic evidence.")
    evidence = metrics["scheduled"], route
    if demand.setdefault(traffic, evidence) != evidence:
        raise ValueError(f"Conflicting validation traffic for seed {traffic}.")


def cached_rows(run, config, targets, run_runtime, *, folder=None):
    work, _ = _work(run, config, targets, run_runtime, folder)
    return [row for *_, row in work.values() if row is not None]


def count_cached(run, config, targets, run_runtime, *, folder=None):
    return len(cached_rows(run, config, targets, run_runtime, folder=folder))


def preview_validation(run):
    """Recount scheduled work from the committed inventory and durable receipts."""
    run = Path(run)
    try:
        config = manifest(run)["config"]
        latest = {}
        for seed in config["training"]["policy_seeds"]:
            path, state = latest_checkpoint(policy_directory(run, seed))
            if not state or state["completed_episodes"] < config["training"]["episodes"]:
                raise ValueError(f"Resume training first for learner {seed}.")
            latest[str(seed)] = path
        targets = scheduled_targets(config, latest)
        total = len(targets) * len(config["validation"]["traffic_seeds"])
        completed = count_cached(run, config, targets, runtime())
        return dict(total=total, completed=completed, reused=completed, remaining=total-completed,
                    ready=True, reasons=[])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(total=None, completed=None, reused=None, remaining=None, ready=False, reasons=[str(error)])


def score_pairs(run, config, targets, run_runtime, *, folder=None, request_id="scheduled", refresh=False):
    """Called under the run lock. Publish each score before advancing progress."""
    from . import runner

    work, demand = _work(run, config, targets, run_runtime, folder, refresh)
    progress = _safe_folder(folder or run) / "validation-progress.json"
    reused = sum(row is not None for *_, row in work.values())
    rows = []
    completed = reused
    started = monotonic()

    def publish(state):
        fresh = completed - reused
        eta = (monotonic() - started) * (len(work) - completed) / fresh if fresh >= 3 else None
        write_json(progress, dict(state=state, requestId=request_id,
                   attemptId=os.environ.get("JUNCTIONRL_LOCAL_ATTEMPT"), policySeed=fields["policy_seed"],
                   checkpointEpisode=fields["completed_episodes"], trafficSeed=fields["traffic_seed"],
                   completed=completed, total=len(work), reused=reused, etaSeconds=eta,
                   updatedAt=datetime.now(timezone.utc).isoformat()))

    loaded = None
    if not work:
        raise ValueError("No checkpoints selected for validation.")
    try:
        for path, digest, file, fields, binding, row in work.values():
            if row is None:
                publish("running")
                if path != loaded:
                    if model_digest(path) != digest:
                        raise ValueError("Model changed during validation. Review the checkpoint again.")
                    algorithm = runner.ALGORITHMS[config["algorithm"]["name"]]
                    model = algorithm.load(path / "model.zip", device=runner._device(config))
                    loaded = path
                metrics = runner.learned_metrics(config["environment"], fields["traffic_seed"], model)
                row = dict(fields, metrics=metrics)
                _check_metrics(row, demand)
                write_json(file, dict(binding=binding, checksum=_digest([binding, metrics]), metrics=metrics))
                completed += 1
                publish("running")
            rows.append(row)
    except (Exception, KeyboardInterrupt):
        try:
            publish("failed")
        except OSError:
            pass
        raise
    publish("pairs_complete")
    return rows


def finish_progress(run, request_id=None):
    """Mark completion only after the caller has verified and published the result."""
    status = score_progress(run, request_id)
    if status is None or status["state"] != "pairs_complete":
        raise ValueError("Scoring progress does not confirm all pairs.")
    folder = Path(run) if request_id is None else Path(run) / "supplemental" / request_id
    status.update(state="completed", updatedAt=datetime.now(timezone.utc).isoformat())
    write_json(folder / "validation-progress.json", status)


def preview_scores(run, selection):
    from .supplemental import preview_scores as preview
    return preview(run, selection)


def read_scores(run, request_id):
    from .supplemental import read_scores as read
    return read(run, request_id)


def score_checkpoints(run, selection, *, approve, trust=False):
    from .supplemental import score_checkpoints as execute
    return execute(run, selection, approve=approve, trust=trust)
