"""Provider-free discovery and generation-bound transfers across reconnects."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from junctionrl.deployment import operator as batch
from test_deployment_operator import ARCHIVE, pair, succeeded


GENERATION = "9007199254740993"


def test_archive_discovery_checks_scope_and_ambiguity(succeeded):
    operator, cloud, receipt = succeeded
    attempt = receipt["review"]["attempt"]
    row = dict(bucket="test-output", name=f"runs/{attempt}/{ARCHIVE}", generation=GENERATION, size="42")
    second = ARCHIVE.replace("1", "2")
    calls = []

    def transport(args, **options):
        assert args[1:8] == ["storage", "objects", "list", cloud.prefix + "artifacts-*.tar.gz",
                              "--raw", "--format=json(bucket,name,generation,size)", "--limit=101"]
        calls.append(args)
        return SimpleNamespace(stdout=response)

    operator.run = transport
    with pytest.raises(ValueError, match="current successful"):
        operator.archives("other")
    assert not calls
    response = "[]"
    assert operator.archives(attempt) == []
    response = json.dumps([dict(row, name=f"runs/{attempt}/{second}", size=1), row])
    assert operator.archives(attempt) == [
        dict(archive=ARCHIVE, generation=GENERATION, size=42),
        dict(archive=second, generation=GENERATION, size=1),
    ]
    for invalid in (None, {}, [row] * 101, [row, dict(row, generation="123")],
                    [dict(row, bucket="other")], [dict(row, name=f"runs/other/{ARCHIVE}")],
                    [dict(row, name=f"runs/{attempt}/../{ARCHIVE}")], [dict(row, generation="01")],
                    [dict(row, size=batch.MAX_DOWNLOAD_BYTES + 1)], [dict(row, size=None)]):
        response = json.dumps(invalid)
        with pytest.raises(ValueError):
            operator.archives(attempt)
    response = '[{"size":1,"size":2}]'
    with pytest.raises(ValueError, match="Cannot list"):
        operator.archives(attempt)
    assert operator.current() == receipt


def test_selected_generation_timeout_and_reconnect(succeeded, tmp_path, monkeypatch):
    operator, cloud, receipt = succeeded
    attempt = receipt["review"]["attempt"]
    uri = cloud.prefix + ARCHIVE
    source = tmp_path / "object"
    cloud(["gcloud", "storage", "cp", uri, str(source), "--project=test-project", "--quiet"],
          check=True, timeout=120)
    data = source.read_bytes()
    info = dict(generation=GENERATION, size=batch.MAX_DOWNLOAD_BYTES)
    copies = []

    def transport(args, **options):
        if args[2] == "objects":
            assert args[3:5] == ["describe", uri]
            return SimpleNamespace(stdout=json.dumps(info))
        assert args[1:4] == ["storage", "cp", uri + "#" + GENERATION]
        assert "--do-not-decompress" in args
        copies.append(options["timeout"])
        Path(args[4]).write_bytes(data)
        if len(copies) == 1:
            raise subprocess.TimeoutExpired(args, options["timeout"])
        return SimpleNamespace(stdout="")

    operator.run = transport
    destination = tmp_path / "interrupted"
    with pytest.raises(ValueError, match="Invalid archive generation"):
        operator.retrieve(attempt, ARCHIVE, destination, generation=int(GENERATION))
    with pytest.raises(ValueError, match="generation changed"):
        operator.retrieve(attempt, ARCHIVE, destination, generation="123")
    assert not copies and not destination.exists()
    monkeypatch.setattr(batch.shutil, "disk_usage", lambda _: SimpleNamespace(free=batch.MAX_DOWNLOAD_BYTES))
    with pytest.raises(subprocess.TimeoutExpired):
        operator.retrieve(attempt, ARCHIVE, destination, generation=GENERATION)
    assert copies == [1120] and not list(destination.iterdir()) and operator.current() == receipt
    info["size"] = len(data)
    reopened = batch.BatchOperator(operator.journal, run=transport)
    result = reopened.retrieve(attempt, ARCHIVE, tmp_path / "verified", generation=GENERATION)
    assert copies == [1120, 121] and result.read_bytes() == data
    saved = batch.BatchOperator(operator.journal, run=transport).current()
    assert saved["archive_generation"] == GENERATION
    assert saved["archive_size"] == len(data)
    assert saved["archive_sha256"] == sha256(data).hexdigest()
