"""Self-contained SUMO junctions. A digest identifies content, not permission to run."""
from hashlib import sha256
import json
import math


MAX_SOURCE_BYTES = 2 * 1024 * 1024
MAX_BUNDLE_BYTES = 3 * 1024 * 1024
_FORMAT = "junctionrl.sumo-junction"
_FIELDS = {"format", "version", "name", "netXml", "routesXml", "settings", "review", "sha256"}


def _source(value, label):
    try:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Supply the original {label} XML text.")
        return value, len(value.encode("utf-8"))
    except UnicodeError:
        raise ValueError(f"Save {label} as UTF-8 and import it again.") from None


def _portable(value):
    """Return a detached JSON tree with the same numeric values after browser export."""
    if type(value) is dict and all(isinstance(key, str) for key in value):
        return {key: _portable(item) for key, item in value.items()}
    if type(value) is list:
        return [_portable(item) for item in value]
    if type(value) is float and math.isfinite(value):
        if not value.is_integer():
            return value
        value = int(value)
    if value is None or type(value) in (bool, str) or (type(value) is int and abs(value) < 2**53):
        return value
    raise ValueError("Use JSON objects with text keys, lists, finite numbers and browser-safe integers.")


def _canonical(value):
    # Bound expansion while encoding. A small YAML document can contain many aliases.
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    data = bytearray()
    try:
        for part in encoder.iterencode(value):
            data.extend(part.encode("utf-8"))
            if len(data) > MAX_BUNDLE_BYTES:
                break
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Use a finite UTF-8 JSON object for the imported junction.") from None
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("The junction bundle exceeds 3 MiB. Simplify the sources and review again.")
    return bytes(data)


def _review(net_xml, routes_xml, settings):
    from .import_sumo import review_import

    return review_import(net_xml, routes_xml, settings)


def make_bundle(name, net_xml, routes_xml, settings):
    """Review the supplied UTF-8 sources without rewriting XML or running SUMO."""
    if not isinstance(name, str) or not name.strip() or len(name) > 80 or not name.isprintable():
        raise ValueError("Name the junction using 1 to 80 printable characters.")
    net_xml, size = _source(net_xml, ".net.xml")
    if routes_xml is not None:
        routes_xml, route_size = _source(routes_xml, ".rou.xml")
        size += route_size
    if size > MAX_SOURCE_BYTES:
        raise ValueError("Reduce the combined .net.xml and .rou.xml sources to 2 MiB or less.")
    if not isinstance(settings, dict):
        raise ValueError("Supply junction settings as a JSON object.")
    _canonical(settings)
    try:
        choices = _portable(settings)
        # Validate original setting types before normalizing whole floats for browsers.
        review = _portable(_review(net_xml, routes_xml, settings))
    except RecursionError:
        raise ValueError("Remove recursive or excessively nested junction settings.") from None
    demand = review["demand"]
    if routes_xml is None:
        if demand["mode"] != "generated" or not any(
                row["vehicles_per_hour"] > 0 for row in demand["approaches"]):
            raise ValueError("Set a positive vehicle volume for at least one approach before saving.")
    elif demand["mode"] != "fixed" or demand["vehicles"] < 1:
        raise ValueError("Supply a .rou.xml with at least one scheduled vehicle.")
    bundle = dict(format=_FORMAT, version=1, name=name, netXml=net_xml, routesXml=routes_xml,
                  settings=choices, review=review)
    bundle["sha256"] = sha256(_canonical(bundle)).hexdigest()
    _canonical(bundle)
    return bundle


def validate_bundle(bundle):
    """Check identity and reconstruct the review, including its original lane and action order."""
    if (not isinstance(bundle, dict) or set(bundle) != _FIELDS or bundle["format"] != _FORMAT
            or type(bundle["version"]) is not int or bundle["version"] != 1):
        raise ValueError("Choose a complete JunctionRL SUMO junction bundle, version 1.")
    _canonical(bundle)
    _portable(bundle["review"])
    payload = {key: value for key, value in bundle.items() if key != "sha256"}
    if bundle["sha256"] != sha256(_canonical(payload)).hexdigest():
        raise ValueError("Junction bundle SHA-256 mismatch. Restore the export or review the sources again.")
    rebuilt = make_bundle(bundle["name"], bundle["netXml"], bundle["routesXml"], bundle["settings"])
    if rebuilt["sha256"] != bundle["sha256"]:
        raise ValueError("Saved junction review differs from the source mapping. Review and save again.")
    return rebuilt
