"""Approve and score retained models on the original validation split only."""

from copy import deepcopy
from hashlib import sha256
import json
import re

from .algorithms import REGISTRY
from .architecture import check_checkpoint_architecture
from .config import normalize
from .housekeeping import _directory, _file, _root
from .storage import lock_run, manifest, policy_directory, read_json, retained_checkpoints, runtime, write_json


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def _select(selection, available):
    fields = selection.keys() - {"policy_seed"}
    if fields == {"latest"} and selection["latest"] is True:
        return available[-1:]
    if fields == {"episodes"}:
        episodes = selection["episodes"]
        if (not isinstance(episodes, list) or not episodes
                or any(type(n) is not int or n < 1 for n in episodes)
                or len(set(episodes)) != len(episodes)):
            raise ValueError("Select a nonempty list of distinct positive saved episode numbers.")
        return episodes
    if fields in ({"start", "end"}, {"start", "end", "stride"}):
        start, end, stride = selection["start"], selection["end"], selection.get("stride", 1)
        if any(type(n) is not int or n < 1 for n in (start, end, stride)) or start > end:
            raise ValueError("Use a positive inclusive episode range and a positive stride over saved checkpoints.")
        return [n for n in available if start <= n <= end][::stride]
    raise ValueError("Choose latest, a list of saved episodes, or a range with an optional stride.")


def _inventory(run, seed):
    folder = policy_directory(run, seed)
    checkpoints = folder / "checkpoints"
    for path in (run / "policies", folder, checkpoints):
        _directory(path)
    pointer = folder / "latest.json"
    _file(pointer)
    latest = read_json(pointer)
    history = latest.get("history")
    if history is not None:
        if not isinstance(history, list) or not all(isinstance(name, str) for name in history):
            raise ValueError("Invalid committed checkpoint list.")
        history = set(history)
    for path in checkpoints.glob("episode-*"):
        if history is None or path.name in history:
            _directory(path)
            _file(path / "state.json")
    name = latest["checkpoint"]
    if not isinstance(name, str) or not re.fullmatch("episode-[0-9]+-[a-f0-9]+", name):
        raise ValueError("Invalid final checkpoint name.")
    final = checkpoints / name
    _directory(final)
    _file(final / "state.json")
    inventory = {}
    for path, count, decisions in retained_checkpoints(final):
        if (type(count) is not int or type(decisions) is not int or decisions < count
                or not re.fullmatch(f"episode-0*{count}-[a-f0-9]+", path.name)):
            raise ValueError("Invalid retained checkpoint counters.")
        inventory[count] = (path, decisions)
    if not inventory or inventory[max(inventory)][0] != final:
        raise ValueError("Missing or inconsistent final checkpoint.")
    return inventory


def _requirements(config, recorded, current):
    provider = REGISTRY[config["algorithm"]["name"]].model
    required = ["stable-baselines3", "torch"]
    if isinstance(provider, str) and provider.startswith("sb3_contrib:"):
        required.append("sb3-contrib")
    packages = current["packages"]
    missing = [name for name in (*required, "numpy", "gymnasium", current["sumo_backend"])
               if not packages.get(name)]
    reasons = ["Install the missing scoring dependencies: " + ", ".join(missing)] if missing else []
    for name in required:
        previous = recorded.get("packages", {}).get(name)
        if previous and packages.get(name) and previous != packages[name]:
            reasons.append(f"Restore the model's {name} version {previous} before scoring.")
    if (recorded.get("lane_occupancy_unit") != "fraction"
            and (config["environment"]["reward"] == "downstream_occupancy"
                 or config["training"].get("recording", {}).get("profile") == "diagnostic")):
        reasons.append("This run used an incompatible downstream occupancy scale.")
    return reasons


def _output(run, request_id):
    parent = run / "supplemental"
    folder = parent / request_id
    for path in (parent, folder):
        try:
            _directory(path)
        except FileNotFoundError:
            break
    _file(folder / "scores.json", missing_ok=True)
    return folder


def _review(run, selection, *, snapshot=None):
    from .scoring import count_cached, model_digest

    if not isinstance(selection, dict) or type(selection.get("policy_seed")) is not int:
        raise ValueError("Choose one policy_seed from this run.")
    selection = deepcopy(selection)
    seed = selection["policy_seed"]
    document = manifest(run)
    config = normalize(document["config"])
    if seed not in config["training"]["policy_seeds"]:
        raise ValueError(f"Policy seed {seed} is outside this run.")
    inventory = _inventory(run, seed)
    available = list(inventory)
    if snapshot is not None:
        # A resumed learner may append checkpoints. Resolve historical latest
        # and ranges against the committed prefix visible at publication.
        prefix = snapshot["availableEpisodes"]
        if (not isinstance(prefix, list) or not prefix
                or any(type(n) is not int for n in prefix)
                or prefix != available[:len(prefix)]):
            raise ValueError("Supplemental checkpoint history no longer matches the run.")
        available = prefix
    episodes = _select(selection, available)
    traffic = config["validation"]["traffic_seeds"]
    current = runtime() if snapshot is None else snapshot["runtime"]
    reasons = [] if episodes else ["No retained checkpoint falls in the requested range."]
    models, targets = [], []
    for count in episodes:
        if count not in inventory:
            reasons.append(f"Episode {count} was not saved. Choose a retained checkpoint.")
            continue
        path, decisions = inventory[count]
        state = read_json(path / "state.json")
        reasons.extend(_requirements(config, state.get("runtime", document.get("runtime", {})), current))
        try:
            check_checkpoint_architecture(config, state)
            digest = model_digest(path)
        except (OSError, ValueError) as error:
            reasons.append(f"Episode {count}: {error}")
            continue
        if "model_sha256" in state and digest != state["model_sha256"]:
            reasons.append(f"Model at episode {count} differs from the saved checkpoint.")
        targets.append((seed, path, count, decisions, digest))
        models.append(dict(checkpoint=path.name, episode=count, decisions=decisions,
                           modelSha256=digest, stateSha256=_digest(state)))
    identity = dict(schemaVersion=1, phase="supplemental", manifestSha256=_digest(document),
                    selection=selection, models=models, runtime=current, trafficSeeds=traffic)
    key = _digest(identity)
    total = len(episodes) * len(traffic)
    folder = _output(run, key)
    completed = 0 if reasons else count_cached(run, config, targets, current, folder=folder)
    preview = dict(identity, requestId=key, policySeed=seed, availableEpisodes=available,
                   selectedEpisodes=episodes, total=total, completed=completed, remaining=total - completed,
                   trustRequired=True, ready=not reasons, reasons=list(dict.fromkeys(reasons)))
    return preview, config, targets, folder


def preview_scores(run, selection):
    """Inspect the original validation workload without loading models or creating files."""
    run, _ = _root(run)
    preview, _, _, folder = _review(run, selection)
    if preview["ready"] and (folder / "scores.json").exists():
        try:
            read_scores(run, preview["requestId"])
        except ValueError as error:
            preview.update(ready=False, reasons=[str(error)])
    return preview


def read_scores(run, request_id):
    """Verify supplemental results against original evidence without importing a learner."""
    from .scoring import cached_rows

    if not isinstance(request_id, str) or not re.fullmatch("[a-f0-9]{64}", request_id):
        raise ValueError("Invalid scoring request ID.")
    run, _ = _root(run)
    folder = _output(run, request_id)
    output = folder / "scores.json"
    try:
        saved = read_json(output)
        preview, config, targets, _ = _review(run, saved["selection"], snapshot=saved)
        if preview["requestId"] != request_id or not preview["ready"] or preview["remaining"]:
            raise ValueError("Supplemental evidence is incomplete or no longer matches the run.")
        rows = cached_rows(run, config, targets, preview["runtime"], folder=folder)
        if _digest(saved) != _digest(dict(preview, pairs=rows)):
            raise ValueError("Supplemental scores disagree with their committed pairs.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Restore {output} and its original evidence from backup. {error}") from error
    return saved


def score_checkpoints(run, selection, *, approve, trust=False):
    """Recheck the exact trusted selection under the writer lock, then publish a separate result."""
    if trust is not True:
        raise ValueError("Explicit trust is required before loading saved models.")
    from .scoring import finish_progress, score_pairs, score_progress

    run, _ = _root(run)
    _file(run / ".lock", missing_ok=True)
    with lock_run(run):
        preview, config, targets, folder = _review(run, selection)
        if approve != preview["requestId"]:
            raise ValueError("Scoring approval differs from the current selection. Preview again.")
        if not preview["ready"]:
            raise ValueError(" ".join(preview["reasons"]))
        if (folder / "scores.json").exists():
            result = read_scores(run, approve)
            progress = score_progress(run, approve)
            if progress and progress["state"] == "pairs_complete":
                finish_progress(run, approve)
            return result
        rows = score_pairs(run, config, targets, preview["runtime"], folder=folder, request_id=approve)
        result = dict(preview, pairs=rows, completed=len(rows), remaining=0)
        if len(rows) != result["total"]:
            raise ValueError("Incomplete supplemental score matrix.")
        output = _output(run, approve) / "scores.json"
        write_json(output, result)
        finish_progress(run, approve)
        return result
