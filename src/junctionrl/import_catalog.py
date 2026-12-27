"""Local, content-addressed catalogue of checked single-junction bundles."""

from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .experiments.housekeeping import _directory, _file
from .experiments.local_storage import check_headroom
from .experiments.storage import lock_run
from .import_bundle import MAX_BUNDLE_BYTES, _canonical as _encode, validate_bundle


_DIGEST = re.compile("[0-9a-f]{64}")
_RECEIPT_BYTES = 8192


def _root(workspace):
    return Path(workspace).expanduser().resolve() / "imports"


def _read(path, limit):
    if _file(path).st_size > limit:
        raise ValueError(f"Saved {path.name} exceeds its size limit.")
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or _encode(value) != raw:
        raise ValueError(f"Unexpected changes to saved {path.name}.")
    return value


def _summary(folder):
    _directory(folder)
    if _file(folder / "bundle.json").st_size > MAX_BUNDLE_BYTES:
        raise ValueError("Oversized saved bundle.")
    row = _read(folder / "receipt.json", _RECEIPT_BYTES)
    checksum = row.pop("checksum", None)
    if (checksum != sha256(_encode(row)).hexdigest() or row.get("sha256") != folder.name
            or not isinstance(row.get("name"), str) or not isinstance(row.get("check"), dict)
            or row["check"].get("ok") is not True):
        raise ValueError("Missing or inconsistent local compatibility receipt.")
    return row


def list_imports(workspace):
    """List intact receipts without parsing XML, loading simulations or opening models."""
    root = _root(workspace)
    try:
        _directory(root)
    except FileNotFoundError:
        return []
    entries = []
    for path in root.iterdir():
        if _DIGEST.fullmatch(path.name):
            try:
                entries.append(_summary(path))
            except (OSError, ValueError, RecursionError):
                # A damaged entry must not prevent opening unrelated scenarios.
                continue
    return sorted(entries, key=lambda row: (row["name"].casefold(), row["sha256"]))


def _load(folder):
    try:
        _directory(folder.parent)
        summary = _summary(folder)
        bundle = validate_bundle(_read(folder / "bundle.json", MAX_BUNDLE_BYTES))
        if bundle["sha256"] != folder.name or bundle["name"] != summary["name"]:
            raise ValueError("Scenario identity differs from its receipt.")
        return summary, bundle
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"Cannot open saved junction {folder.name}. Check the catalogue or restore "
                         f"the original export. {exc}") from exc


def load_import(workspace, digest):
    """Verify stored identity and reconstruct the approved mapping from the original XML."""
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ValueError("Choose the full lowercase SHA256 from the junction catalogue.")
    return _load(_root(workspace) / digest)[1]


def save_import(workspace, bundle):
    """Check a new bundle once and publish the original and its local receipt together."""
    from .import_sumo import check_import

    verified = validate_bundle(bundle)
    payload = _encode(verified)
    digest = verified["sha256"]
    root = _root(workspace)
    root.mkdir(parents=True, exist_ok=True)
    _directory(root)
    _file(root / ".lock", missing_ok=True)
    folder = root / digest
    try:
        with lock_run(root, initializing=True):
            if folder.exists() or folder.is_symlink():
                summary, previous = _load(folder)
                if _encode(previous) != payload:
                    raise ValueError("A different bundle already uses this junction identity.")
                return summary
            check_headroom(root, write_bytes=len(payload) + _RECEIPT_BYTES)
            check = check_import(verified)
            if not isinstance(check, dict) or check.get("ok") is not True:
                raise ValueError("The SUMO compatibility check must pass before saving this junction.")
            summary = dict(name=verified["name"], sha256=digest, check=check)
            receipt = _encode(dict(summary, checksum=sha256(_encode(summary)).hexdigest()))
            if len(receipt) > _RECEIPT_BYTES:
                raise ValueError("The compatibility receipt exceeds its size limit.")
            with TemporaryDirectory(dir=root) as directory:
                staged = Path(directory) / digest
                staged.mkdir()
                (staged / "bundle.json").write_bytes(payload)
                (staged / "receipt.json").write_bytes(receipt)
                staged.rename(folder)
            return summary
    except RuntimeError as exc:
        raise ValueError(f"Could not save the junction. {exc}") from exc
