"""Exercise the Linux worker verifier without a Docker daemon."""

import json
import subprocess

import pytest

from examples import verify_container


@pytest.fixture
def worker(monkeypatch):
    data = {
        "Id": "sha256:" + "a" * 64, "Architecture": "amd64", "Os": "linux",
        "Config": {
            "Labels": {"org.opencontainers.image.revision": "b" * 40,
                       "org.junctionrl.extra": "experiment"},
            "Env": ["RL_TSC_BACKEND=traci"],
        },
    }

    def inspect(cmd, **kwargs):
        assert cmd == ["docker", "image", "inspect", "--", "local:test"]
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps([data]))

    monkeypatch.setattr(subprocess, "run", inspect)
    return data


@pytest.mark.parametrize("backend", ["traci", "libsumo"])
def test_worker_uses_local_image_id(worker, backend, monkeypatch, tmp_path):
    worker["Config"]["Env"] = ["RL_TSC_BACKEND=" + backend]
    image = verify_container.inspect_worker("local:test", backend, "experiment", "b" * 40)
    assert image == worker["Id"]
    for function in ("getuid", "getgid"):
        monkeypatch.setattr(verify_container.os, function, lambda: 1000, raising=False)
    command = verify_container.docker_run(image, tmp_path, "/work", "config.yaml")
    assert command[-2] == image
    assert {"--network=none", "--pull=never"}.issubset(command)


@pytest.mark.parametrize("change, error", [
    ({"Architecture": "arm64"}, "linux/amd64"),
    ({"Id": "local:test"}, "image ID"),
    ({"Os": "windows"}, "linux/amd64"),
])
def test_wrong_image(worker, change, error):
    worker.update(change)
    with pytest.raises(ValueError, match=error):
        verify_container.inspect_worker("local:test", "traci", "experiment", "b" * 40)


@pytest.mark.parametrize("backend, extra, revision, error", [
    ("traci", "experiment", "c" * 40, "revision"),
    ("traci", "experiment", "b" * 7, "revision"),
    ("traci", "advanced", "b" * 40, "extra"),
    ("libsumo", "experiment", "b" * 40, "backend"),
])
def test_wrong_build_inputs(worker, backend, extra, revision, error):
    with pytest.raises(ValueError, match=error):
        verify_container.inspect_worker("local:test", backend, extra, revision)
