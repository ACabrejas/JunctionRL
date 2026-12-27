"""Portable identity tests. Parser and simulator behaviour have separate fixtures."""
from hashlib import sha256
import json

import pytest

from junctionrl import import_bundle as bundles


NETWORK = "\ufeff<net>Á</net>\r\n"
ROUTES = "<routes/>\r\n"


def digest(bundle):
    payload = {k: v for k, v in bundle.items() if k != "sha256"}
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode()).hexdigest()


@pytest.fixture
def reviews(monkeypatch):
    calls = []

    def parser(net, routes, settings):
        calls.append((net, routes, settings))
        if net == "<broken>":
            raise ValueError("The movement at link 7 needs a clearance.")
        demand = ({"mode": "fixed", "vehicles": 1} if routes else
                  {"mode": "generated", "approaches": [{"vehicles_per_hour": settings.get("volume", 0)}]})
        return dict(demand=demand, lanes=["t_9", "t_2"], stages=[{"index": 1}, {"index": 4}],
                    geometry=[{"shape": [[-0.0, 1.0], [1e-6, 2.5]]}])

    monkeypatch.setattr(bundles, "_review", parser)
    return calls


def test_exact_sources_review_identity_and_browser_number_roundtrip(reviews):
    settings = {"timing": {"minimum_green_s": 6}}
    bundle = bundles.make_bundle("Á ↔ B", NETWORK.encode(), ROUTES.encode(), settings)
    assert bundle["sha256"] == digest(bundle)
    settings["timing"].clear()
    assert bundle["settings"]["timing"] == {"minimum_green_s": 6}
    assert bundle["netXml"].encode() == NETWORK.encode()
    assert bundle["routesXml"].encode() == ROUTES.encode()
    wire = json.dumps(bundle, sort_keys=True).replace("1e-06", "0.000001")
    assert "[-0.0, 1.0]" not in wire
    restored = bundles.validate_bundle(json.loads(wire))
    assert restored == bundle and len(reviews) == 2
    restored["review"]["lanes"].reverse()
    assert bundle["review"]["lanes"] == ["t_9", "t_2"]


def test_changed_bytes_fail_before_parsing(reviews):
    bundle = bundles.make_bundle("A", NETWORK, ROUTES, {})
    for changes in (dict(version=True), dict(format="other"), dict(netXml=NETWORK.strip()),
                    dict(routesXml=None), dict(name="B"), dict(path="/tmp/a"), dict(sha256="A" * 64)):
        with pytest.raises(ValueError):
            bundles.validate_bundle({**bundle, **changes})
    assert len(reviews) == 1


@pytest.mark.parametrize("field", ["lanes", "stages", "bool", "incomplete"])
def test_rehashing_a_modified_review_cannot_bypass_reconstruction(reviews, field):
    bundle = bundles.make_bundle("A", NETWORK, ROUTES, {})
    if field == "bool":
        bundle["review"]["stages"][0]["index"] = True
    elif field == "incomplete":
        del bundle["review"]["demand"]
    else:
        bundle["review"][field].reverse()
    bundle["sha256"] = digest(bundle)
    with pytest.raises(ValueError, match="review differs"):
        bundles.validate_bundle(bundle)
    assert len(reviews) == 2


def test_generated_template_cannot_be_saved_before_demand_is_chosen(reviews):
    with pytest.raises(ValueError, match="positive"):
        bundles.make_bundle("A", NETWORK, None, {})
    bundle = bundles.make_bundle("A", NETWORK, None, {"volume": 60})
    assert bundles.validate_bundle(bundle)["routesXml"] is None
    with pytest.raises(ValueError, match="link 7"):
        bundles.make_bundle("A", "<broken>", ROUTES, {})


def test_parser_receives_original_types_before_browser_normalization(reviews):
    bundle = bundles.make_bundle("A", NETWORK, None, {"volume": 60.0})
    assert type(reviews[-1][2]["volume"]) is float
    assert type(bundle["settings"]["volume"]) is int
    assert bundles.validate_bundle(bundle) == bundle


def test_utf8_limits_and_combined_wire_limit(reviews):
    text = "á" * (bundles.MAX_SOURCE_BYTES // 2)
    assert bundles.make_bundle("a" * 80, text, None, {"volume": 1})
    with pytest.raises(ValueError, match="2 MiB"):
        bundles.make_bundle("A", text, ROUTES, {})
    with pytest.raises(ValueError, match="3 MiB"):
        bundles.make_bundle("A", "<net>" + "\n" * (1700 * 1024) + "</net>", ROUTES, {})
    with pytest.raises(ValueError, match="UTF-8"):
        bundles.make_bundle("A", NETWORK, b"\xff", {})


def test_only_printable_names_and_portable_settings(reviews):
    for name in ("", " ", "A\nB", "A" * 81, 1):
        with pytest.raises(ValueError, match="printable"):
            bundles.make_bundle(name, NETWORK, ROUTES, {})
    for value in (float("nan"), {1: "bad key"}, 2**53, (3, 2), object()):
        with pytest.raises(ValueError, match="JSON"):
            bundles.make_bundle("A", NETWORK, ROUTES, {"bad": value})
    assert not reviews


def test_oversized_alias_expansion_and_recursive_settings_fail_before_parser(reviews):
    value = "x" * 4096
    for _ in range(20):
        value = [value, value]
    with pytest.raises(ValueError, match="3 MiB"):
        bundles.make_bundle("A", NETWORK, ROUTES, {"extra": value})
    recursive = {}
    recursive["settings"] = recursive
    with pytest.raises(ValueError, match="finite"):
        bundles.make_bundle("A", NETWORK, ROUTES, recursive)
    assert not reviews
