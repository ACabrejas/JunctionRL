"""Experimental Batch surface shared by the study CLI and Python client."""
from pathlib import Path
from types import SimpleNamespace

from . import budget

BATCH_ACTIONS = ("budget", "prepare", "list", "current", "history", "submit", "refresh", "cancel",
                 "retry", "archives", "retrieve", "reconcile")
_PROVIDER = {"submit", "refresh", "cancel", "archives", "retrieve"}


def dispatch(workspace: Path, action: str, data: dict) -> dict:
    """Read operator limits and use the same journals as the Workbench.

    Only the trusted operator sets limits and records prices. A live flag selects
    transport, never permission to spend. Reading a receipt does not poll Batch.
    """
    # The headless worker imports the CLI action names without the Workbench.
    from ..gui import batch

    if not isinstance(action, str) or not isinstance(data, dict):
        raise ValueError("Expected a Batch action and a JSON object.")
    if action not in BATCH_ACTIONS:
        raise ValueError("Unsupported Batch action.")
    workspace = Path(workspace)
    if action == "budget":
        if data:
            raise ValueError("Cloud settings are read-only through the study interface.")
        return budget.read(workspace)
    fields = data.copy()
    live = action in _PROVIDER
    if live and fields.pop("live", None) is not True:
        raise ValueError("Explicit live: true is required for a Batch provider action.")
    if action == "prepare":
        live = fields.pop("live", False)
        if type(live) is not bool:
            raise ValueError("Batch prepare live must be a Boolean.")
    server = SimpleNamespace(batch_root=workspace / "batch", batch_live=live, batch_account=None)
    if action == "prepare" and live:
        from .readiness import active_account, validate_target

        if set(fields) - {"resources"} != {"definition", "variant", "target"}:
            raise ValueError("Invalid Batch prepare fields.")
        validate_target(fields["target"])
        server.batch_account = active_account()
    if action == "submit" and set(fields) - {"transfer_sha256"} == {"jobId", "attemptId", "approved_sha256"}:
        # Replaying an already accepted command is a read, even after a disconnect.
        current = batch.dispatch(server, "current", {"jobId": fields["jobId"]})
        if (current["review"]["attempt"] == fields["attemptId"]
                and current.get("approved_sha256")
                and current["approved_sha256"] == fields["approved_sha256"]):
            return current
        review = current["review"]
        allowance = current["budget"]
        if (review["attempt"] != fields["attemptId"] or not allowance["allowed"]
                or allowance["approval"] != fields["approved_sha256"]):
            raise ValueError("Approval must match the current Batch attempt and budget.")
        if not review.get("account_sha256"):
            raise ValueError("Prepare again with live: true to review the active Google Cloud account.")
        from .operator import account_digest, check_transfer
        from .readiness import active_account

        check_transfer(review, fields.get("transfer_sha256"))
        server.batch_account = active_account()
        if account_digest(server.batch_account) != review["account_sha256"]:
            raise ValueError("Google Cloud account changed. Prepare and approve a fresh review.")
    return batch.dispatch(server, action, fields)
