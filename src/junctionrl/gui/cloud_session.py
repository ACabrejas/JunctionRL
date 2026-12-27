"""Ephemeral Workbench authorisation, independent of workspace spending limits."""
import json
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from tempfile import NamedTemporaryFile
from threading import RLock

from .draft_store import Conflict


def initialize(server, forced):
    server.cloud_guard = RLock()
    server.cloud_forced = forced
    server.cloud_token = token_urlsafe(32)
    server.batch_account = None
    server.cloud_target = None
    server.cloud_ready = None


def capabilities(server):
    live = server.batch_live
    simulated = not live and callable(server.batch_run)
    mode = dict(enabled=server.batch_enabled, live=live, simulated=simulated)
    if live:
        mode["session"] = server.batch_session
    if server.batch_account:
        from ..deployment.operator import account_digest

        mode.update(connected=True, target=server.cloud_target, account=server.batch_account,
                    account_sha256=account_digest(server.batch_account), readiness=server.cloud_ready)
    elif not server.batch_enabled and not simulated:
        mode["connectable"] = True
    return mode


def _preferences(server, target=None):
    from ..deployment.readiness import validate_target

    path = server.batch_root.parent / "batch-target.json"
    if target is None:
        try:
            if path.is_symlink() or path.stat().st_size > 16384:
                return None
            saved = json.loads(path.read_text(encoding="utf8"))
            validate_target(saved)
            return saved
        except (ValueError, TypeError, KeyError, AttributeError, OSError, RecursionError):
            return None
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as tmp:
        json.dump(target, tmp)
    try:
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _invalidate(server):
    server.batch_enabled = server.batch_live = False
    server.batch_account = server.cloud_target = server.batch_session = server.cloud_ready = None
    server.cloud_token = token_urlsafe(32)


def settings(server, action, data, headers):
    from ..deployment import readiness

    if (action not in ("read", "connect", "check", "disconnect") or not isinstance(data, dict)
            or set(data) != ({"target"} if action == "connect" else set())):
        raise ValueError("Check the Cloud settings and try again.")
    with server.cloud_guard:
        forced = server.cloud_forced or server.batch_run is not None
        if action != "read":
            if forced:
                raise ValueError("Offline preview cannot connect. Open a normal Workbench session.")
            if headers != [server.cloud_token]:
                raise Conflict("The Cloud session changed. Reload Settings.")
            if action == "connect":
                _invalidate(server)
                target = data["target"]
                readiness.validate_target(target)
                account = readiness.active_account()
                if not isinstance(account, str) or not account.strip():
                    raise ValueError("Sign in with the Google Cloud CLI, then connect again.")
                _preferences(server, target)
                server.batch_enabled = server.batch_live = True
                server.cloud_target, server.batch_account = target, account
                server.batch_session = token_urlsafe(32)
            elif action == "check":
                if not server.batch_account:
                    raise Conflict("Connect Google Cloud before checking readiness.")
                server.batch_session = token_urlsafe(32)
                server.cloud_token = token_urlsafe(32)
                server.cloud_ready = None
                report = readiness.check(server.cloud_target)
                if report.get("target") != server.cloud_target or report.get("account") != server.batch_account:
                    _invalidate(server)
                    raise Conflict("Google Cloud account or project changed. Reconnect and check readiness again.")
                server.cloud_ready = report
            else:
                _invalidate(server)
        return dict(session=server.cloud_token, forcedOffline=forced, connected=bool(server.batch_account),
                    account=server.batch_account, target=server.cloud_target or _preferences(server),
                    readiness=server.cloud_ready)


def _matches(review, target):
    job = review["job"]
    return (all(review[key] == target[key] for key in ("project", "region", "bucket"))
            and job["allocationPolicy"]["serviceAccount"]["email"] == target["service_account"]
            and job["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["imageUri"] == target["image"])


def _approval(server, raw):
    # Keep the journal and CLI approval stable. A browser confirmation is valid
    # only in the connection and readiness revision in which it was displayed.
    return sha256(f"{server.batch_session}:{raw}".encode()).hexdigest()


def bind_approval(server, reply):
    if server.batch_account:
        for row in (reply, *reply.get("jobs", []), *reply.get("attempts", [])):
            allowance = row.get("budget", {})
            if allowance.get("approval"):
                row["budget"] = dict(allowance, approval=_approval(server, allowance["approval"]))
    return reply


def authorize(server, action, data, headers):
    """Called under cloud_guard through dispatch so a reconnect cannot change a pending call."""
    if headers != ([server.batch_session] if server.batch_live else []) or (
            server.batch_live and server.batch_run is not None):
        raise Conflict("Batch session changed. Reopen Settings and review this attempt again.")
    if not server.batch_live or action in ("list", "history", "current", "open"):
        return
    if not server.batch_account:
        raise ValueError("Connect Google Cloud in Settings before using the provider.")
    if action in ("prepare", "quote", "submit", "retry") and (server.cloud_ready or {}).get("ready") is not True:
        raise Conflict("Check readiness in Settings before approving new Batch work.")
    if action == "prepare":
        if data["target"] != server.cloud_target:
            raise Conflict("The project or worker changed. Reconnect and review again.")
        return
    from .batch import dispatch
    from ..deployment import operator, readiness

    current = dispatch(server, "current", {"jobId": data["jobId"]})
    review = current["review"]
    if (review["attempt"] != data["attemptId"] or not _matches(review, server.cloud_target)
            or (review.get("account_sha256") or action in ("quote", "submit", "retry"))
            and review.get("account_sha256") != operator.account_digest(server.batch_account)):
        raise Conflict("This attempt belongs to a different account or target. Reconnect to the reviewed project.")
    if action == "submit":
        allowance = current["budget"]
        raw = allowance.get("approval")
        if not allowance["allowed"] or not raw or data.get("approved_sha256") != _approval(server, raw):
            raise Conflict("Approval expired. Review the current estimate and spending allowance again.")
        data["approved_sha256"] = raw
    if action in ("submit", "retry", "refresh", "cancel", "archives", "retrieve"):
        if readiness.active_account() != server.batch_account:
            _invalidate(server)
            raise Conflict("The Google Cloud CLI account changed. Reconnect and review again.")
    if action == "retrieve" and (not isinstance(data.get("generation"), str) or not data["generation"].isdigit()):
        raise ValueError("Find the archive again and select its exact generation.")
