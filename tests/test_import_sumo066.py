"""Boundary checks for the import review and local SUMO compatibility probe."""
from pathlib import Path
import subprocess

import pytest

from junctionrl import import_sumo
from junctionrl.import_bundle import MAX_SOURCE_BYTES, make_bundle
from junctionrl.import_xml import parse_xml


@pytest.mark.parametrize("source", [
    '<!DOCTYPE net [<!ENTITY e "x">]><net>&e;</net>',
    '<?xml-stylesheet href="local"?><net/>',
    '<?xml version="1.0" encoding="ISO-8859-1"?><net/>',
    '<net><include href="external"/></net>',
    '<net xmlns="urn:test"/>',
    '<net><location projParameter="+nadgrids=remote"/></net>',
    '<net xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    'xsi:noNamespaceSchemaLocation="file:///other.xsd"/>',
    '<net><edge file="more"/></net>',
    '<net/>\x00',
    '<routes/>',
    '<net>',
])
def test_standalone_xml(source):
    with pytest.raises(ValueError, match=r"\.net\.xml"):
        parse_xml(source, "net")


def test_combined_source_limit():
    with pytest.raises(ValueError, match=f"{MAX_SOURCE_BYTES:,}"):
        import_sumo.review_import("<net/>", " " * MAX_SOURCE_BYTES, {})


@pytest.fixture(scope="module")
def sources():
    pytest.importorskip("sumolib")
    examples = Path(__file__).resolve().parents[1] / "examples" / "junctions"
    return tuple((examples / name).read_text(encoding="utf-8")
                 for name in ("three.net.xml", "three.rou.xml"))


def test_review_editable_template(sources):
    review = import_sumo.review_import(sources[0], None, {
        "timing": {"minimum_green_s": 8, "maximum_green_s": 32, "fixed_green_s": 19},
    })
    assert review["timing"] == dict(minimum_green_s=8, maximum_green_s=32, amber_s=3, all_red_s=2)
    assert review["fixed_green_s"] == 19
    assert review["stage_indices"] == [0, 1, 2]
    assert [row["vehicles_per_hour"] for row in review["demand"]["approaches"]] == [0, 0, 0]


@pytest.mark.parametrize("settings,reason", [
    ({"stage_indices": [0, 1]}, "serving link"),
    ({"stage_indices": [0, 1, 1]}, "source order"),
    ({"stage_indices": [1, 0, 2]}, "source order"),
    ({"timing": {"amber_s": 1}}, "yellow"),
    ({"timing": {"minimum_green_s": True}}, "whole seconds"),
    ({"timing": {"fixed_green_s": 46}}, "whole seconds"),
    ({"timing": {"maximum_green_s": 2**53}}, "whole seconds"),
    ({"demand": {}}, "either"),
])
def test_reject_ambiguous_controls(sources, settings, reason):
    with pytest.raises(ValueError, match=reason):
        import_sumo.review_import(*sources, settings)


@pytest.mark.parametrize("failure,reason", [
    ("timeout", "timed out"), ("missing", "installation"), ("invalid", "bad route"),
    ("short", "did not complete"), ("broken", "Local SUMO check failed"),
])
def test_probe_failures_are_actionable_and_cleaned_up(sources, monkeypatch, failure, reason):
    bundle = make_bundle("Fixture", *sources, {})
    roots = []

    def run(command, *, cwd, timeout, capture_output):
        roots.append(cwd)
        assert command[0] == "fake-sumo" and timeout == 20 and capture_output
        assert (cwd / "input.rou.xml").read_bytes() == sources[1].encode()
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, timeout)
        if failure == "missing":
            raise FileNotFoundError()
        if failure == "invalid":
            return subprocess.CompletedProcess(command, 1, stderr=b"bad route")
        summary = "<summary><step/></summary>" if failure == "short" else "<summary>"
        (cwd / "summary.xml").write_text(summary, encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(import_sumo, "sumo_binary", lambda: "fake-sumo")
    monkeypatch.setattr(import_sumo.subprocess, "run", run)
    with pytest.raises(ValueError, match=reason):
        import_sumo.check_import(bundle)
    assert len(roots) == 1 and not roots[0].exists()
