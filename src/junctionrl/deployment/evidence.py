"""Validate Batch training evidence without extracting archives or loading models."""

import json
from math import isfinite
import re

from ..experiments.architecture import check_checkpoint_architecture
from ..experiments.evidence import accounting, validate_checkpoint_rows
from ..experiments.receipts import _OPTIONAL, _REQUIRED
from ..experiments.reporting import METRICS, validate_history_summary, validate_summary
from ..experiments.storage import validate_measurements


def report_filename(name):
    return name in _REQUIRED | _OPTIONAL or re.fullmatch(r"[\w-]+\.svg", name) is not None


def check_worker_runtime(plan, prefix, documents):
    """Check declared worker versions without comparing to the importing installation."""
    for name in ("manifest.json", "validation.json", "checkpoint-validation.json", "evaluation.json"):
        document = documents.get(prefix + name)
        if not isinstance(document, dict) or "runtime" not in document:
            continue  # Older archives have no runtime evidence for some phases.
        runtime = document["runtime"]
        packages = runtime.get("packages", {}) if isinstance(runtime, dict) else None
        if not isinstance(packages, dict) or (
            "junctionrl" in packages and packages["junctionrl"] != plan["junctionrl_version"]
        ):
            raise ValueError(f"Worker runtime differs from the reviewed plan at {prefix}{name}")


def check_report_checksums(prefix, documents, hashes):
    receipt = documents.get(prefix + "report-checksums.json")
    schema = receipt.get("schema_version") if isinstance(receipt, dict) else None
    if type(schema) is not int or schema != 1:
        raise ValueError(f"Missing or invalid report checksums at {prefix or 'results'}")
    expected = receipt.get("sha256")
    required = _REQUIRED | {name for name in _OPTIONAL if prefix + name in documents or prefix + name in hashes}
    report = documents.get(prefix + "report.json")
    if "evidence_version" in receipt and (
        type(receipt["evidence_version"]) is not int or receipt["evidence_version"] != 1
        or not isinstance(report, dict) or report.get("evidence_version") != 1
    ):
        raise ValueError(f"Inconsistent report evidence version at {prefix or 'results'}")
    figures = report.get("figures", []) if isinstance(report, dict) else []
    if not isinstance(figures, list) or any(
        not isinstance(name, str)
        or (name != "comparison.csv" and not re.fullmatch(r"[\w-]+\.svg", name))
        for name in figures
    ):
        raise ValueError(f"Invalid report figure names at {prefix or 'results'}")
    required.update(figures)
    if not isinstance(expected, dict) or not required <= expected.keys():
        raise ValueError(f"Missing report checksums at {prefix or 'results'}")
    for name, value in expected.items():
        if not report_filename(name) or not isinstance(value, str) or hashes.get(prefix + name) != value:
            raise ValueError(f"Missing or inconsistent report file {prefix}{name}")


def _traffic(metrics):
    counts = [metrics.get(key) for key in ("arrived", "inserted", "scheduled")]
    if any(type(value) is not int for value in counts) or not 0 <= counts[0] <= counts[1] <= counts[2]:
        raise ValueError("Inconsistent traffic counts")
    accounting(metrics)
    digest = metrics.get("routes_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Missing or invalid route fingerprint")
    for key in METRICS:
        value = metrics.get(key)
        if value is not None and (type(value) not in (int, float) or not isfinite(value) or value < 0):
            raise ValueError(f"Invalid traffic measurement {key}")
    return counts[2], digest


def _check_measurements(config, phase, document, finals):
    if document["checkpoints"] != finals or not validate_measurements(config, phase, document):
        raise ValueError(f"Inconsistent {phase} checkpoints or demand")
    for pair in document["pairs"]:
        if type(pair["traffic_seed"]) is not int:
            raise ValueError(f"Invalid {phase} traffic seed")
        for group in (pair, pair["dropout"]) if "dropout" in pair else (pair,):
            for metrics in (*group["policies"].values(), *group["baselines"].values()):
                _traffic(metrics)


def _check_scores(document, finals, retained, validation, manifest, histories):
    if document["phase"] != "validation" or document["checkpoints"] != finals:
        raise ValueError("Inconsistent checkpoint validation phase or final checkpoints")
    pairs = document["pairs"]
    traffic = {pair["traffic_seed"]: pair["policies"] for pair in validation["pairs"]}
    if "history" in manifest["config"]["validation"]:
        # Supply every saved checkpoint. The shared reader derives the selected
        # subset from actual episode positions, never from the archive's claims.
        episodes = {seed: dict(history) for seed, history in histories.items()}
        decisions = {seed: {name: retained[seed, name]["decisions"] for name in names}
                     for seed, names in episodes.items()}
        validate_checkpoint_rows(manifest, document, episodes, decisions=decisions)
    elif "history" in document or "selected_checkpoints" in document:
        raise ValueError("Unexpected checkpoint selection for legacy validation")
    elif not isinstance(pairs, list) or len(pairs) != len(retained) * len(traffic):
        raise ValueError("Incomplete checkpoint validation row coverage")
    seen = set()
    for row in pairs:
        seed, checkpoint, traffic_seed = row["policy_seed"], row["checkpoint"], row["traffic_seed"]
        if type(seed) is not int or type(traffic_seed) is not int or not isinstance(checkpoint, str):
            raise ValueError("Invalid checkpoint validation row identity")
        key = (seed, checkpoint, traffic_seed)
        state = retained.get((seed, checkpoint))
        if key in seen or state is None or traffic_seed not in traffic:
            raise ValueError("Duplicate or foreign checkpoint validation row")
        for field in ("completed_episodes", "decisions"):
            if type(row[field]) is not int or row[field] != state[field]:
                raise ValueError(f"Inconsistent checkpoint validation {field}")
        metrics = row["metrics"]
        final_metrics = traffic[traffic_seed][str(seed)]
        if _traffic(metrics) != (final_metrics["scheduled"], final_metrics["routes_sha256"]):
            raise ValueError("Unmatched checkpoint validation demand")
        if finals[str(seed)] == checkpoint and metrics != final_metrics:
            raise ValueError("Final checkpoint validation rows disagree")
        seen.add(key)


def _check_summary(report, config, evaluation, retained):
    seeds = config["training"]["policy_seeds"]
    if "evidence_version" in report and (
        type(report["evidence_version"]) is not int or report["evidence_version"] != 1
    ):
        raise ValueError("Unsupported Batch report evidence version")
    validate_summary(config, evaluation, report)
    for seed, policy in zip(seeds, report["policies"]):
        checkpoint = evaluation["checkpoints"][str(seed)]
        state = retained[(seed, checkpoint)]
        if (policy["checkpoint"] != checkpoint or type(policy["policy_seed"]) is not int
                or any(type(policy[field]) is not int or policy[field] != state[field]
                       for field in ("completed_episodes", "decisions"))):
            raise ValueError("Report summary differs from the evaluated checkpoint")
        if "training_elapsed_s" in policy:
            elapsed = policy["training_elapsed_s"]
            if elapsed != state.get("training_elapsed_s") or (elapsed is not None and (
                type(elapsed) not in (int, float) or elapsed < 0 or not isfinite(elapsed)
            )):
                raise ValueError("Reported training time differs from the evaluated checkpoint")
        if "paired_differences" not in policy:
            raise ValueError("Report summary disagrees with raw evaluation rows")


def _check_episode_trace(training, state):
    """Check the cumulative record, including repeat cycles and rollout overshoot."""
    if "episodes" not in state:
        return
    rows = state["episodes"]
    seeds = training["traffic_seeds"]
    if not isinstance(rows, list) or len(rows) != state["completed_episodes"] or not seeds:
        raise ValueError("Incomplete checkpoint episode history")
    # Some historical records have only an episode number and aggregate metrics.
    has_seeds = any("traffic_seed" in row for row in rows)
    for index, row in enumerate(rows):
        if type(row["episode"]) is not int or row["episode"] != index + 1:
            raise ValueError("Out-of-order checkpoint episode history")
        if has_seeds and (type(row.get("traffic_seed")) is not int
                          or row["traffic_seed"] != seeds[index % len(seeds)]):
            raise ValueError(f"Training traffic differs from the reviewed schedule at episode {index + 1}")


def check_training_evidence(config, prefix, documents, histories, hashes, *, reported):
    """Bind scientific rows to the reviewed configuration and published checkpoints."""
    try:
        manifest = documents[prefix + "manifest.json"]
        # Match worker preflight, including JSON booleans that compare equal to integers in Python.
        if json.dumps(manifest["config"], sort_keys=True, allow_nan=False) != json.dumps(config, sort_keys=True):
            raise ValueError("Manifest differs from the reviewed training configuration")
        retained, finals = {}, {}
        for seed, history in histories.items():
            previous = 0
            for checkpoint, completed in history:
                folder = f"{prefix}policies/{seed}/checkpoints/{checkpoint}/"
                state = documents[folder + "state.json"]
                check_checkpoint_architecture(config, state)
                if "model_sha256" in state and state["model_sha256"] != hashes[folder + "model.zip"]:
                    raise ValueError("Model differs from the saved checkpoint digest")
                count, decisions = state["completed_episodes"], state["decisions"]
                if (type(count) is not int or count != completed or type(decisions) is not int
                        or decisions < count or decisions <= previous):
                    raise ValueError("Inconsistent checkpoint state")
                _check_episode_trace(config["training"], state)
                retained[(seed, checkpoint)] = state
                previous = decisions
            finals[str(seed)] = history[-1][0]
        validation = documents[prefix + "validation.json"]
        _check_measurements(config, "validation", validation, finals)
        if prefix + "checkpoint-validation.json" in documents:
            _check_scores(documents[prefix + "checkpoint-validation.json"], finals, retained, validation,
                          manifest, histories)
        if reported:
            evaluation = documents[prefix + "evaluation.json"]
            _check_measurements(config, "evaluation", evaluation, finals)
            report = documents[prefix + "report.json"]
            _check_summary(report, config, evaluation, retained)
            scheduled = "history" in config["validation"]
            rows = documents.get(prefix + "checkpoint-validation.json", {}).get("pairs", [])
            if scheduled or "checkpoint_validation_rows" in report:
                if (type(report.get("checkpoint_validation_rows")) is not int
                        or report["checkpoint_validation_rows"] != len(rows)):
                    raise ValueError("Report validation count disagrees with raw measurements")
            if scheduled:
                validate_history_summary(report, rows, histories)
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed training evidence at {prefix or 'results'}") from exc
