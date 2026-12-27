"""Bounded Batch archive fixtures with no simulator or cloud transport."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import tarfile

import pytest

from junctionrl.deployment import build_plan
from junctionrl.deployment.operator import verify_archive
from junctionrl.experiments.receipts import _REQUIRED
from junctionrl.experiments.reporting import _differences, service_by_draw


RUN = "results/task-train/run/"
ATTEMPT = "jr-" + "1" * 32


@pytest.fixture
def sweep():
    return _sweep_bundle()


def _sweep_bundle(schedule=None):
    episodes = 5 if schedule else 2
    files = build_plan({
        "root": "local", "seed": 9, "tasks": [
            {"id": "train", "kind": "train", "config": {
                "environment": {"kind": "junction", "scenario": "protected_cross", "duration_s": 12},
                "algorithm": {"name": "ppo", "device": "cpu"},
                "training": {"episodes": episodes, "checkpoint_every_episodes": 1},
                **({"validation": {"history": schedule}} if schedule else {}),
            }, "seed_counts": {"policies": 2, "training": episodes, "validation": 2, "evaluation": 2}},
            {"id": "evaluate", "kind": "evaluate", "train_task": "train"},
        ],
    }, target="batch")
    files.pop("job.json")
    plan = json.loads(files["plan.json"])["resolved"]
    config = next(task["config"] for task in plan["tasks"] if task["kind"] == "train")
    seeds = config["training"]["policy_seeds"]
    metrics = {"scheduled": 10, "inserted": 8, "arrived": 6, "routes_sha256": "a" * 64}
    scores = []
    checkpoints = {}
    documents = {RUN + "manifest.json": {"config": config}}
    for index, seed in enumerate(seeds):
        # The learners can finish rollouts at different actual save positions.
        positions = (1, 3, 5) if schedule else (1, 2)
        history = [f"episode-{number:06d}-abcd" for number in positions[index:]]
        checkpoints[str(seed)] = history[-1]
        policy = RUN + f"policies/{seed}/"
        documents[policy + "latest.json"] = {"checkpoint": history[-1], "history": history}
        for checkpoint in history:
            completed = int(checkpoint.split("-")[1])
            state = dict(completed_episodes=completed, decisions=completed * 4)
            documents[policy + f"checkpoints/{checkpoint}/state.json"] = {
                **state, **({"model_sha256": sha256(b"opaque").hexdigest()} if schedule else {})
            }
            documents[policy + f"checkpoints/{checkpoint}/model.zip"] = b"opaque"
            for traffic_seed in config["validation"]["traffic_seeds"]:
                scores.append(dict(policy_seed=seed, checkpoint=checkpoint, traffic_seed=traffic_seed,
                                   metrics=metrics.copy(), **state))
    documents[RUN + "checkpoint-validation.json"] = dict(phase="validation", checkpoints=checkpoints, pairs=scores)
    for phase in ("validation", "evaluation"):
        documents[RUN + f"{phase}.json"] = dict(phase=phase, checkpoints=checkpoints, pairs=[
            dict(traffic_seed=seed, policies={str(learner): metrics.copy() for learner in seeds},
                 baselines={key: metrics.copy() for key in ("fixed", "queue")} if phase == "evaluation" else {})
            for seed in config[phase]["traffic_seeds"]
        ])
    evaluation = documents[RUN + "evaluation.json"]
    report = dict(
        environment=config["environment"], algorithm=config["algorithm"]["name"], requested_episodes=episodes,
        routes_verified=True, figures=["plots.svg"], evaluation_traffic_seeds=config["evaluation"]["traffic_seeds"], policies=[
            dict(policy_seed=seed, checkpoint=checkpoints[str(seed)], completed_episodes=episodes, decisions=episodes * 4,
                 paired_differences={name: _differences(evaluation["pairs"], str(seed), name)
                                     for name in ("fixed", "queue")})
            for seed in seeds
        ],
    )
    documents.update({RUN + name: b"report text" for name in ("report.html", "report.csv", "summary.md", "plots.svg")})
    documents[RUN + "report.json"] = report
    rows = [dict(id=task["id"], kind=task["kind"], status="complete", result={"run": "archive"})
            for task in plan["tasks"]]
    documents.update({f"results/task-{row['id']}/result.json": row for row in rows})
    documents["results/summary.json"] = dict(tasks=rows, counts=dict(complete=2, failed=0, blocked=0))
    documents["results/sweep.json"] = plan
    return files, documents


def _archive(files, documents, *, tamper=None, omit_checksum=None, omit_payload=None):
    members = {name: value.encode() for name, value in files.items()}
    members.update({name: value if isinstance(value, bytes) else json.dumps(value).encode()
                    for name, value in documents.items()})
    names = _REQUIRED | {name for name in ("validation.json", "checkpoint-validation.json",
                                         "comparison.csv", "plots.svg")
                         if RUN + name in members}
    names.discard(omit_checksum)
    members[RUN + "report-checksums.json"] = json.dumps({
        "schema_version": 1, "sha256": {name: sha256(members[RUN + name]).hexdigest() for name in names}
    }).encode()
    if tamper:
        members[RUN + tamper] = b"corrupted"
    if omit_payload:
        del members[RUN + omit_payload]
    members.update({"exit-code.txt": b"0\n", "attempt-id.txt": (ATTEMPT + "\n").encode()})
    source = BytesIO()
    with tarfile.open(fileobj=source, mode="w:gz") as tar:
        for name, data in members.items():
            entry = tarfile.TarInfo("./" + name)
            entry.size = len(data)
            tar.addfile(entry, BytesIO(data))
    source.seek(0)
    return source


@pytest.mark.parametrize("historical", [False, True])
def test_nested_batch_report(sweep, historical):
    files, documents = sweep
    if historical:
        del documents[RUN + "checkpoint-validation.json"]
    source = _archive(files, documents)
    assert verify_archive(source, files, ATTEMPT) == sha256(source.getvalue()).hexdigest()


@pytest.mark.parametrize("schedule, selected", [
    ({"mode": "final"}, [5]),
    ({"mode": "periodic", "every_episodes": 2}, [3, 5]),
    ({"mode": "all"}, [1, 3, 5]),
])
def test_batch_selection_uses_saved_episodes_and_preserves_all_models(schedule, selected):
    files, documents = _sweep_bundle(schedule)
    scores = documents[RUN + "checkpoint-validation.json"]
    scores["history"] = schedule
    scores["selected_checkpoints"] = {
        seed: [name for name in documents[RUN + f"policies/{seed}/latest.json"]["history"]
               if int(name.split("-")[1]) in selected]
        for seed in scores["checkpoints"]
    }
    scores["pairs"] = [row for row in scores["pairs"] if row["completed_episodes"] in selected]
    report = documents[RUN + "report.json"]
    report["checkpoint_validation_rows"] = len(scores["pairs"])
    for policy in report["policies"]:
        learner = str(policy["policy_seed"])
        retained = documents[RUN + f"policies/{learner}/latest.json"]["history"]
        points = [int(name.split("-")[1]) for name in scores["selected_checkpoints"][learner]]
        policy["validation_history"] = dict(source="checkpoint-validation.json", retained=len(retained),
                                            completed_episodes=points, scores=2 * len(points))
    source = _archive(files, documents)
    assert verify_archive(source, files, ATTEMPT) == sha256(source.getvalue()).hexdigest()

    # Recomputed checksums cannot make a contradictory selection authoritative.
    seed = next(iter(scores["checkpoints"]))
    if schedule["mode"] == "periodic":
        # Both advertised selection and rows omit the same required, rounded save.
        forged = deepcopy(documents)
        subset = forged[RUN + "checkpoint-validation.json"]
        subset["selected_checkpoints"][seed].remove("episode-000003-abcd")
        subset["pairs"] = [row for row in subset["pairs"]
                           if row["policy_seed"] != int(seed) or row["completed_episodes"] != 3]
        with pytest.raises(ValueError, match="scheduled checkpoints"):
            verify_archive(_archive(files, forged), files, ATTEMPT)
    for fault in ("missing", "selection", "schedule", "decisions", "model", "digest", "document",
                  "row_count", "retained_count"):
        changed = deepcopy(documents)
        saved = changed[RUN + "checkpoint-validation.json"]
        if fault == "row_count":
            changed[RUN + "report.json"]["checkpoint_validation_rows"] += 1
        elif fault == "retained_count":
            changed[RUN + "report.json"]["policies"][0]["validation_history"]["retained"] += 1
        elif fault == "document":
            del changed[RUN + "checkpoint-validation.json"]
        elif fault == "missing":
            saved["pairs"].pop()
        elif fault == "selection":
            saved["selected_checkpoints"][seed] = []
        elif fault == "schedule":
            del saved["history"]
        elif fault == "decisions":
            saved["pairs"][0]["decisions"] += 1
        elif fault == "digest":
            changed[RUN + f"policies/{seed}/checkpoints/episode-000001-abcd/model.zip"] = b"changed"
        else:
            del changed[RUN + f"policies/{seed}/checkpoints/episode-000001-abcd/model.zip"]
        with pytest.raises(ValueError):
            verify_archive(_archive(files, changed), files, ATTEMPT)


def test_batch_report_verifies_paired_comparison_csv(sweep):
    files, documents = sweep
    documents[RUN + "comparison.csv"] = b"traffic_seed,controller\n41,Fixed\n"
    report = documents[RUN + "report.json"]
    report["figures"].append("comparison.csv")
    source = _archive(files, documents)
    assert verify_archive(source, files, ATTEMPT) == sha256(source.getvalue()).hexdigest()

    for fault in ("tamper", "omit_checksum", "omit_payload"):
        with pytest.raises(ValueError, match="report (file|checksums)"):
            verify_archive(_archive(files, documents, **{fault: "comparison.csv"}), files, ATTEMPT)

    for name in ("other.csv", "../comparison.csv", "../plots.svg"):
        report["figures"][-1] = name
        with pytest.raises(ValueError, match="Invalid report figure names"):
            verify_archive(_archive(files, documents), files, ATTEMPT)


def test_versioned_batch_report_rejects_contradictory_service_evidence(sweep):
    files, documents = sweep
    report = documents[RUN + "report.json"]
    # Check legacy and versioned verification through the same archive boundary.
    for versioned in (False, True):
        if versioned:
            report.update(evidence_version=1, independent_learner_seeds=len(report["policies"]),
                          service_by_draw=service_by_draw(documents[RUN + "evaluation.json"]["pairs"]))
        source = _archive(files, documents)
        assert verify_archive(source, files, ATTEMPT) == sha256(source.getvalue()).hexdigest()
    for field in ("service_by_draw", "independent_learner_seeds"):
        original = report[field]
        if field == "service_by_draw":
            report[field] = deepcopy(original)
            report[field][0]["baselines"]["fixed"]["inserted"] -= 1
        else:
            report[field] += 1
        # Rebuild the bundle and its checksums around the contradictory report.
        with pytest.raises(ValueError, match="traffic service or learner count"):
            verify_archive(_archive(files, documents), files, ATTEMPT)
        report[field] = original


@pytest.mark.parametrize("tamper, omitted", [
    ("report.html", None), ("plots.svg", None), (None, "validation.json"), (None, "plots.svg"),
])
def test_nested_report_checksums_reject_incomplete_or_changed_payload(sweep, tamper, omitted):
    files, documents = sweep
    with pytest.raises(ValueError, match="report (file|checksums)"):
        verify_archive(_archive(files, documents, tamper=tamper, omit_checksum=omitted), files, ATTEMPT)


@pytest.mark.parametrize("case, message", [
    ("missing", "row coverage"), ("duplicate", "Duplicate or foreign"), ("foreign", "Duplicate or foreign"),
    ("phase", "validation phase"), ("decisions", "validation decisions"), ("route", "Unmatched"),
    ("traffic", "traffic counts"), ("final", "validation rows disagree"), ("summary", "raw evaluation rows"),
])
def test_batch_rejects_contradictory_evidence_with_valid_checksums(sweep, case, message):
    files, documents = sweep
    scores = documents[RUN + "checkpoint-validation.json"]
    rows = scores["pairs"]
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows[-1] = deepcopy(rows[0])
    elif case == "foreign":
        rows[-1]["traffic_seed"] = -1
    elif case == "phase":
        scores["phase"] = "evaluation"
    elif case == "decisions":
        rows[-1]["decisions"] += 1
    elif case == "route":
        rows[0]["metrics"]["routes_sha256"] = "b" * 64
    elif case == "traffic":
        rows[0]["metrics"]["arrived"] = 9
    elif case == "final":
        rows[-1]["metrics"]["arrived"] = 7
    else:
        documents[RUN + "report.json"]["policies"][0]["paired_differences"]["fixed"]["arrived"]["mean_delta"] = 7
    with pytest.raises(ValueError, match=message):
        verify_archive(_archive(files, documents), files, ATTEMPT)
