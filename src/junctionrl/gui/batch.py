"""Workbench adapter for one reviewed Batch variant per trusted local journal."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from ..deployment import budget, operator as batch_operator
from ..deployment.journals import (
    InvalidJournal as _Invalid, binding_digest as _binding, check as _check,
    digest as _digest, exists as _exists, folders as _folders, open_job as _read,
)
from .execution import validated
from .runner import _lease


_TARGET = {"project", "region", "bucket", "image", "service_account"}
_ATTEMPT = {"jobId", "attemptId"}
_FIELDS = {
    "prepare": {"definition", "variant", "target"}, "list": set(),
    "current": {"jobId"}, "history": {"jobId"},
    "submit": _ATTEMPT | {"approved_sha256"}, "retrieve": _ATTEMPT | {"archive"},
    "archives": _ATTEMPT, "refresh": _ATTEMPT, "cancel": _ATTEMPT, "retry": _ATTEMPT, "reconcile": _ATTEMPT,
}
_ARCHIVE = r"artifacts-[0-9a-f]{32}\.tar\.gz"


def _directory(path):
    path.mkdir(exist_ok=True)
    _check(_exists(path, directory=True))
    return path


def _prepare(root, data, account=None):
    target, variant = data["target"], data["variant"]
    _check(isinstance(target, dict) and set(target) == _TARGET
           and all(isinstance(v, str) for v in target.values()), "Check the Batch target.")
    configs, _, definition = validated(data["definition"])
    _check(type(variant) is int and 1 <= variant <= len(configs), "Choose a study variant.")
    config = configs[variant - 1]
    _check(config["algorithm"]["device"] == "cpu", "Choose a CPU configuration.")
    options = data.get("resources", {})
    _check(isinstance(options, dict) and set(options) <= {
        "workers", "estimated_wall_seconds", "estimated_output_bytes",
        "minimum_free_bytes", "wall_time_limit_seconds"}, "Check Batch resource fields.")
    resources = dict(options)
    workers = resources.pop("workers", 1)
    _check(type(workers) is int and 1 <= workers <= min(8, len(config["training"]["policy_seeds"])),
           "Choose one to eight workers, no more than the number of learners.")
    identity = [definition, variant, target, workers]
    kwargs = {}
    if resources:
        identity.append(resources)
        kwargs["resources"] = resources
    if account is not None:
        identity.append(batch_operator.account_digest(account))
        kwargs["account"] = account
    key = _digest(identity)
    folder = root / key
    if _exists(folder, directory=True):
        _, history = _read(folder)
        if not batch_operator.supersedable_review(history[-1]):
            return folder
        # Keep the old journal and its commitments. A new recipe has a fresh
        # review and approval within the original definition's allowance.
        key = _digest([*identity, "storage-guard-v1"])
        folder = root / key
    if not _exists(folder, directory=True):
        # Publish the binding and closed SQLite journal together. Concurrent
        # prepares can only win the rename once because the directory is nonempty.
        with TemporaryDirectory(dir=root) as temporary:
            draft = Path(temporary) / "job"
            draft.mkdir()
            operator = batch_operator.BatchOperator(draft / "job.sqlite", workspace=root.parent)
            receipt = operator.prepare(config, **target, workers=workers, **kwargs,
                                       definition_id=definition, variant=variant)
            review = receipt["review"]
            (draft / (review["job_id"] + ".sha256")).write_text(
                _binding(key, review), encoding="ascii")
            try:
                draft.rename(folder)
            except OSError:
                if not _exists(folder, directory=True):
                    raise
    return folder


def _destination(root, review, *, create=False):
    parent = root
    for name in ("downloads", review["job_id"]):
        parent = parent / name
        if create:
            _directory(parent)
        elif not _exists(parent, directory=True):
            return None
    return parent / review["attempt"]


def _verified(root, receipt):
    name = receipt.get("archive")
    if receipt["state"] != "SUCCEEDED" or not name:
        return None
    _check(re.fullmatch(_ARCHIVE, name))
    folder = _destination(root, receipt["review"])
    if folder and _exists(folder, directory=True) and _exists(folder / name):
        digest = sha256()
        with (folder / name).open("rb") as stream:
            remaining = batch_operator.MAX_DOWNLOAD_BYTES
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                remaining -= len(block)
                if remaining < 0:
                    return None
                digest.update(block)
        if digest.hexdigest() == receipt["archive_sha256"]:
            return folder / name
    return None


def _staging_interrupted(folder, receipt):
    lock = folder / "job.sqlite.lock"
    if not _exists(lock):
        return False
    try:
        with _lease(lock) as idle:
            # A submission could have advanced between the first read and the lock.
            return idle and _read(folder)[1][-1] == receipt
    except OSError:
        return False


def _view(root, receipt, folder=None):
    if folder and receipt["state"] == "STAGING":
        receipt = dict(receipt, staging_interrupted=_staging_interrupted(folder, receipt))
    return dict(receipt, local_verified=_verified(root, receipt) is not None, budget=batch_operator.allowance(root.parent, receipt))


def verified_archive(server, job_id, attempt_id):
    """Return only an existing, digest-verified archive for the current attempt."""
    receipt = dispatch(server, "current", {"jobId": job_id})
    review = receipt["review"]
    _check(review["attempt"] == attempt_id and receipt["local_verified"],
           "Select a verified download for the current attempt.")
    path = server.batch_root / "downloads" / job_id / attempt_id / receipt["archive"]
    # Historical receipts attest the digest. Apply the current scientific
    # checks before handing an archive to the Workbench evidence importer.
    with path.open("rb") as source:
        digest = batch_operator.verify_archive(source, review["files"], attempt_id)
    _check(digest == receipt["archive_sha256"], "The downloaded archive changed after verification.")
    return path, receipt


def _command(root, folder, run, action, data):
    lock = folder / "dispatch.lock"
    _exists(lock)
    # Cover the latest-attempt check as well as refresh(), which takes no ID.
    with _lease(lock) as acquired:
        _check(acquired, "Batch job busy. Reopen the current attempt.")
        operator, receipts = _read(folder, run)
        latest = receipts[-1]
        review = latest["review"]
        attempt = data["attemptId"]
        _check(review["job_id"] == data["jobId"] and review["attempt"] == attempt,
               "Stale Batch attempt. Reopen the current job.")
        if action == "submit":
            allowance = operator.budget()
            _check(allowance["allowed"] and data["approved_sha256"] == allowance["approval"],
                   "Approval must match the pending review and current cloud budget.")
            if "transfer_sha256" in data:
                return operator.submit(data["approved_sha256"], transfer_sha256=data["transfer_sha256"])
            return operator.submit(data["approved_sha256"])
        if action == "refresh":
            return operator.refresh()
        if action == "cancel":
            return operator.cancel(attempt)
        if action == "reconcile":
            return operator.reconcile(attempt)
        if action == "retry":
            _check(budget.read(root.parent)["enabled"], "Cloud spending is off.")
            return operator.retry(attempt)
        if action == "archives":
            _check(latest["state"] == "SUCCEEDED", "Choose a successful attempt to find its archive.")
            return {"archives": operator.archives(attempt)}
        name = data["archive"]
        _check(latest["state"] == "SUCCEEDED" and isinstance(name, str)
               and re.fullmatch(_ARCHIVE, name) and latest.get("archive", name) == name,
               "Choose the exact archive basename for a successful attempt.")
        destination = _destination(root, review, create=True)
        if _exists(destination, directory=True):
            if _verified(root, latest):
                return latest
            # Only an empty directory from an interrupted retrieval may be reused.
            destination.rmdir()
        # Keep the attempt directory unpublished until the operator commits its
        # receipt. An interrupted write leaves the destination free for retry.
        with TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / "result"
            kwargs = {"generation": data["generation"]} if "generation" in data else {}
            operator.retrieve(attempt, name, staged, **kwargs)
            staged.rename(destination)
        return operator.current()


def _dispatch(server, action, data):
    optional = {"prepare": {"resources"}, "retrieve": {"generation"}, "submit": {"transfer_sha256"}}.get(action, set())
    _check(action in _FIELDS and isinstance(data, dict) and set(data) - optional == _FIELDS[action],
           "Invalid Batch action or fields.")
    transport = getattr(server, "batch_run", None)
    if action in {"submit", "refresh", "cancel", "retrieve", "archives"}:
        _check(callable(transport) or (transport is None and getattr(server, "batch_live", False) is True),
               "Batch provider operations are disabled.")
    run = transport
    server.batch_root.parent.mkdir(parents=True, exist_ok=True)
    root = _directory(server.batch_root)
    if action == "prepare":
        folder = _prepare(root, data, getattr(server, "batch_account", None))
        return _view(root, _read(folder, run)[1][-1], folder)
    if action == "list":
        import sqlite3
        jobs, unreadable = [], 0
        for folder in _folders(root):
            try:
                jobs.append(_view(root, _read(folder, run)[1][-1], folder))
            except (OSError, sqlite3.Error, ValueError, KeyError, IndexError, TypeError,
                    AttributeError, RecursionError):
                unreadable += 1
        return {"jobs": jobs, "unreadable": unreadable} if unreadable else {"jobs": jobs}
    job = data["jobId"]
    _check(isinstance(job, str) and re.fullmatch("[a-f0-9]{32}", job), "Invalid Batch job ID.")
    matches = [f for f in _folders(root) if _exists(f / (job + ".sha256"))]
    _check(len(matches) == 1, "Batch job missing or ambiguous.")
    folder = matches[0]
    if action in {"history", "current"}:
        _, receipts = _read(folder, run)
        _check(receipts[-1]["review"]["job_id"] == job)
        if action == "history":
            return {"attempts": [_view(root, r, folder) for r in receipts]}
        return _view(root, receipts[-1], folder)
    result = _command(root, folder, run, action, data)
    return result if action == "archives" else _view(root, result)


def dispatch(server, action, data):
    """Handle a validated local POST, returning JSON-safe receipts only."""
    try:
        return _dispatch(server, action, data)
    except _Invalid:
        raise
    except subprocess.TimeoutExpired:
        raise ValueError("Batch command timed out. Check the current attempt before continuing.") from None
    except subprocess.CalledProcessError:
        raise ValueError("Batch command failed. Check access and the current attempt.") from None
    except OSError:
        raise ValueError("Check Batch storage, permissions and CLI availability.") from None
    except Exception:
        # Provider output, paths and untrusted validation text must stay local.
        raise ValueError("Batch operation failed. Check the study, target and current receipt.") from None
