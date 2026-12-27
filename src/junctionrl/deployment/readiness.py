"""Explicit read-only Google Cloud CLI checks. No SDK activity at import time."""

import json
import math
import os
import re
import subprocess

from .resources import batch_machine


_TARGET = {
    "project": (r"[a-z][a-z0-9-]{4,28}[a-z0-9]", "project ID"),
    "region": (r"[a-z]+-[a-z]+[0-9]+", "region"),
    "bucket": (r"[a-z0-9][a-z0-9_-]{1,61}[a-z0-9]", "bucket"),
    "service_account": (r"[a-z0-9-]+@[a-z0-9-]+\.iam\.gserviceaccount\.com", "service account"),
    "image": (r"[a-z0-9-]+\.pkg\.dev/(?:[a-z0-9_-]+/){2,}[a-z0-9_.-]+@sha256:[0-9a-f]{64}",
              "image digest"),
}
_SERVICES = {"batch.googleapis.com", "compute.googleapis.com", "logging.googleapis.com",
             "artifactregistry.googleapis.com", "storage.googleapis.com"}
_OVERRIDES = ("access_token", "access_token_file", "credential_file_override",
              "impersonate_service_account", "disable_credentials")
_ACCOUNT_HELP = ("Select one signed-in gcloud email account and remove credential, token or "
                 "impersonation overrides before reconnecting.")


def validate_target(target):
    """Validate the five Batch fields before passing any user values to the SDK."""
    if not isinstance(target, dict) or target.keys() - _TARGET.keys():
        raise ValueError("Invalid Batch target")
    for key, (pattern, label) in _TARGET.items():
        value = target.get(key)
        if not isinstance(value, str) or not re.fullmatch(pattern, value) or value.startswith("-"):
            raise ValueError(f"Invalid {label}")
    return dict(target)


def _read(run, *args, require_unset=False):
    """Do not echo SDK errors, tokens, local paths or raw provider responses."""
    try:
        if run is None:
            from .operator import _gcloud

            command, run = _gcloud(), subprocess.run
        else:
            command = "gcloud"
        output = "--user-output-enabled" if require_unset else "--format=json"
        result = run([command, *args, "--quiet", output], check=True,
                     capture_output=True, text=True, timeout=15)
        if not getattr(result, "returncode", 0):
            if require_unset:
                return result.stdout in ("", "\n")
            return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, RecursionError):
        pass
    return None


def active_account(*, run=None):
    """Require one effective CLI identity. Application Default Credentials do not select it."""
    if any(os.environ.get("CLOUDSDK_AUTH_" + key.upper()) for key in _OVERRIDES):
        raise ValueError(_ACCOUNT_HELP)
    entries = _read(run, "auth", "list", "--filter=status:ACTIVE")
    if not (isinstance(entries, list) and len(entries) == 1 and isinstance(entries[0], dict)
            and entries[0].get("status") == "ACTIVE"):
        raise ValueError("Cannot verify the active account. Check Google Cloud CLI on PATH. " + _ACCOUNT_HELP)
    account = entries[0].get("account")
    if not isinstance(account, str) or not re.fullmatch(r"[a-zA-Z0-9_.+][-a-zA-Z0-9._+]*@[a-zA-Z0-9.-]+", account):
        raise ValueError(_ACCOUNT_HELP)
    config = _read(run, "config", "list", "auth/", "--account=" + account)
    if not isinstance(config, dict) or config.keys() - {"auth"}:
        raise ValueError(_ACCOUNT_HELP)
    auth = config.get("auth", {})
    if not isinstance(auth, dict) or any(auth.get(key) for key in _OVERRIDES):
        raise ValueError(_ACCOUNT_HELP)
    # The list reference omits this supported property. Ask the SDK independently,
    # accepting only a successful read without a credential path on stdout.
    if not _read(run, "config", "get", "auth/credential_file_override", "--account=" + account,
                 require_unset=True):
        raise ValueError(_ACCOUNT_HELP)
    return account


def _matches_image(image, reference):
    """A describe by pinned reference can return only image_summary.digest."""
    summary = image.get("image_summary") if isinstance(image, dict) else None
    if not isinstance(summary, dict) or not ({"digest", "fully_qualified_digest"} & summary.keys()):
        return None
    path, digest = reference.split("@")
    registry, project, repository, name = path.split("/", 3)
    expected = dict(fully_qualified_digest=reference, digest=digest, registry=registry,
                    project=project, repository=repository, name=name)
    return all(summary[key] == expected[key] for key in expected.keys() & summary.keys())


def _cpu_quota(info, metric, cpus):
    """E2 standard VMs share the regional CPUS pool. The global cap is project-dependent."""
    if not isinstance(info, dict) or not isinstance(info.get("quotas"), list):
        return None
    rows = info["quotas"]
    if not rows or any(not isinstance(row, dict) or not row.get("metric") for row in rows):
        return None
    matches = [row for row in rows if row["metric"] == metric]
    if not matches and metric == "CPUS_ALL_REGIONS":
        return True
    if len(matches) != 1:
        return None
    limit, usage = matches[0].get("limit"), matches[0].get("usage")
    if not all(type(n) in (int, float) and 0 <= n < math.inf for n in (limit, usage)):
        return None
    return limit - usage >= cpus


def check(target, *, run=None, workers=1):
    """Inspect metadata only. A pass is neither a price assurance nor permission to submit."""
    target = validate_target(target)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Select between 1 and 8 workers")
    checks = []

    def record(key, field, result, message, remedy, *, blocking=True):
        status = "unknown" if result is None else ("pass" if result else "fail")
        checks.append(dict(id=key, status=status, field=field, blocking=blocking,
                           message=message, remedy="" if result else remedy))

    try:
        account = active_account(run=run)
    except ValueError as exc:
        record("account", "account", None, "Active Google Cloud CLI account unverified.", str(exc))
        return dict(account=None, target=target, checks=checks, ready=False)
    record("account", "account", True, "One active Google Cloud CLI account.", "")
    project, region = target["project"], target["region"]

    def read(*args):
        return _read(run, *args, "--account=" + account, "--project=" + project)

    billing = read("billing", "projects", "describe", project)
    enabled = (billing.get("billingEnabled") if isinstance(billing, dict)
               and billing.get("projectId") == project else None)
    record("billing", "project", enabled if type(enabled) is bool else None,
           "Billing enabled for the selected project." if enabled is True else "Billing not confirmed.",
           "Check project billing linkage and permission to view billing status.")

    services = read("services", "list", "--enabled")
    missing = None
    if isinstance(services, list) and all(
        isinstance(row, dict) and isinstance(row.get("config"), dict)
        and isinstance(row["config"].get("name"), str) for row in services
    ):
        missing = _SERVICES - {row["config"]["name"] for row in services
                               if row.get("state", "ENABLED") == "ENABLED"}
    record("apis", "project", None if missing is None else not missing,
           "Required services enabled." if missing == set() else "Required services not confirmed.",
           "Ask the project administrator to check " + ", ".join(sorted(missing or _SERVICES))
           + " and access to list enabled services.")

    worker = target["service_account"]
    identity = read("iam", "service-accounts", "describe", worker)
    disabled = (identity.get("disabled", False) if isinstance(identity, dict)
                and identity.get("email") == worker else None)
    record("worker", "service_account", None if type(disabled) is not bool else not disabled,
           "Worker account enabled." if disabled is False else "Worker account not confirmed.",
           "Verify the worker email, enabled state and service account metadata access.")

    bucket = read("storage", "buckets", "describe", "gs://" + target["bucket"], "--raw")
    visible = isinstance(bucket, dict) and bucket.get("name") == target["bucket"]
    record("bucket", "bucket", True if visible else None,
           "Bucket metadata visible." if visible else "Bucket metadata unavailable.",
           "Check the bucket name and operator permission to read bucket metadata.")

    image = read("artifacts", "docker", "images", "describe", target["image"])
    matched = _matches_image(image, target["image"])
    record("image", "image", matched,
           "Registry digest verified." if matched else "Registry digest not confirmed.",
           "Check Artifact Registry, Container Analysis and Service Usage permissions and copy "
           "the full pushed image reference with its digest.")

    cpus = int(batch_machine(workers).rsplit("-", 1)[1])
    location = read("compute", "regions", "describe", region)
    regional = None
    if isinstance(location, dict) and location.get("name") == region and location.get("status"):
        regional = location["status"] == "UP" and _cpu_quota(location, "CPUS", cpus)
    record("region", "region", regional,
           f"Regional quota for {cpus} E2 vCPUs " + ("available." if regional else "not confirmed."),
           "Check region availability, Compute region visibility and unused regional CPUS quota.")
    info = read("compute", "project-info", "describe")
    global_ok = _cpu_quota(info, "CPUS_ALL_REGIONS", cpus)
    record("global_quota", "project", global_ok,
           f"No reported global CPU limit blocks {cpus} vCPUs." if global_ok else "Global quota not confirmed.",
           "Check Compute project visibility and available CPUs (All Regions) quota if applicable.")

    record("iam", "service_account", None, "Effective operator and worker permissions unverified.",
           "Verify Batch create, read and cancel, permission to act as the worker, worker agent reporting, "
           "log writing and image pull access.", blocking=False)
    record("storage", "bucket", None, "Object access and transfer charges unverified.",
           "Verify operator and worker read/write access to the run prefix, storage location and rates.",
           blocking=False)
    record("runtime", "image", None, "Image compatibility unverified.",
           "Verify the pinned Linux AMD64 CPU worker, package version, backend and required extras.",
           blocking=False)
    record("capacity", "region", None, "Scheduling, disk, network and other quotas unverified.",
           "Check machine availability, boot disk and IP quotas, network access and Batch limits.",
           blocking=False)
    record("credits", "project", None, "Credit coverage and final cost unverified.",
           "Check eligible services, expiry and remaining credit. Review gross cost before approval.",
           blocking=False)
    return dict(account=account, target=target, checks=checks,
                ready=all(item["status"] == "pass" for item in checks if item["blocking"]))
