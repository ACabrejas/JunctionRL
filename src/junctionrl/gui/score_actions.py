"""Local, explicit supplemental validation for an already-open learner."""
from threading import Thread
import re

from ..experiments import scoring
from .adapter import load_catalog_entry


def _worker(server, root, selection, key):
    try:
        scoring.score_checkpoints(root, selection, approve=key, trust=True)
    except Exception as exc:
        with server.guard:
            server.score_failures[root, key] = (str(exc) if isinstance(exc, ValueError)
                                                else "Check model dependencies, disk space and run permissions.")
    finally:
        with server.guard:
            server.active_score = None


def _status(server, root, selection, key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid scoring request. Review the selection again.")
    if (root / "supplemental" / key / "scores.json").is_file():
        result = scoring.read_scores(root, key)
        if result["selection"] != selection:
            raise ValueError("Saved scores belong to another selection.")
        return dict(result, state="completed")
    progress = scoring.score_progress(root, key) or {}
    with server.guard:
        if server.active_score == (root, key):
            return dict(progress, requestId=key, state="running")
        failure = server.score_failures.get((root, key))
    return dict(progress, requestId=key, state="failed" if failure else "interrupted",
                message=failure or "No running task or verified result. Review before retrying.")


def scores(server, action, data, source_id):
    index = data["index"]
    selection = data["selection"]
    extra = {"preview": set(), "run": {"approve", "trust"}, "status": {"requestId"}}[action]
    if set(data) != {"source", "index", "selection"} | extra or type(index) is not int:
        raise ValueError("Use an open learner and its original validation settings.")
    with server.guard:
        if not 0 <= index < len(server.runs) or server.runs[index] is None:
            raise ValueError("Open saved results before choosing checkpoints.")
        root, seed = server.runs[index], server.seeds[index]
    item = load_catalog_entry(root, seed)
    if (source_id(item) != data["source"] or not isinstance(selection, dict)
            or type(selection.get("policy_seed")) is not int or selection["policy_seed"] != item["learner"]["seed"]):
        raise ValueError("The selected learner changed. Reopen results and review again.")
    if action == "status":
        return _status(server, root, selection, data["requestId"])
    review = scoring.preview_scores(root, selection)
    key = review["requestId"]
    with server.guard:
        if action == "preview":
            server.score_reviews[index] = (root, key)
            return review
        if (data["trust"] is not True or data["approve"] != key or not review["ready"]
                or server.score_reviews.get(index) != (root, key)
                or index >= len(server.runs) or server.runs[index] != root or server.seeds[index] != seed):
            raise ValueError("Review the current selection and confirm trust in its models.")
        if server.active_score:
            raise ValueError("A local checkpoint review is running. Wait for it to finish.")
        del server.score_reviews[index]
        server.active_score = root, key
        server.score_failures.pop((root, key), None)
        try:
            Thread(target=_worker, args=(server, root, selection, key), daemon=False).start()
        except RuntimeError:
            server.active_score = None
            raise ValueError("Unable to start local scoring. Review and try again.") from None
        return dict(review, state="pending")
