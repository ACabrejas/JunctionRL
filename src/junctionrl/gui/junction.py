"""Local review of in-memory SUMO sources. No client-selected filesystem paths."""
from base64 import b64decode
from hashlib import sha256
import json


def _source(item, suffix):
    if (not isinstance(item, dict) or set(item) != {"name", "base64"}
            or not isinstance(item["name"], str) or not item["name"].lower().endswith(suffix)
            or not isinstance(item["base64"], str)):
        raise ValueError(f"Choose a {suffix} file.")
    try:
        return b64decode(item["base64"], validate=True).decode("utf-8")
    except ValueError as exc:
        raise ValueError(f"Cannot read {suffix}. Export the original file as UTF-8 XML.") from exc


def review_or_save(workspace, data, save):
    from ..import_bundle import MAX_SOURCE_BYTES, make_bundle, validate_bundle
    from ..import_sumo import review_import
    from ..import_catalog import save_import

    if not isinstance(data, dict):
        raise ValueError("Select a network or a junction bundle.")
    sealed = "bundle" in data
    allowed = {"bundle"} if sealed else {"network", "routes", "settings"}
    if set(data) - allowed - {"name", "sha256"}:
        raise ValueError("Unexpected fields. Review one bundle or one set of XML files.")
    if sealed:
        bundle = validate_bundle(data["bundle"])
        review, settings = bundle["review"], bundle["settings"]
        digest = bundle["sha256"]
    else:
        net = _source(data.get("network"), ".net.xml")
        routes = None if data.get("routes") is None else _source(data["routes"], ".rou.xml")
        if len(net.encode()) + len((routes or "").encode()) > MAX_SOURCE_BYTES:
            raise ValueError("Combined XML exceeds 2 MiB. Export just the controlled junction and its routes.")
        settings = data.get("settings", {})
        if not isinstance(settings, dict):
            raise ValueError("Check traffic and timing selections.")
        review = review_import(net, routes, settings)
        digest = sha256(json.dumps([net, routes, settings, review], sort_keys=True,
                                   allow_nan=False, ensure_ascii=False).encode()).hexdigest()
    if not save:
        return dict(review=review, settings=settings, sha256=digest)
    if data.get("sha256") != digest:
        raise ValueError("The files or choices changed. Update the review and confirm the stages again.")
    if not sealed:
        bundle = make_bundle(data.get("name"), net, routes, settings)
    record = save_import(workspace, bundle)
    return dict(bundle=bundle, check=record["check"])


def read_catalog(workspace, digest=None, starter=False):
    from ..import_catalog import list_imports, load_import
    if digest is None:
        return list_imports(workspace)
    bundle = load_import(workspace, digest)
    if starter:
        from ..import_study import starter_config
        return starter_config(bundle)
    return bundle
