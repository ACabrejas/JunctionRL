"""Review scheduler resources without requiring a provider or a runtime benchmark."""

from importlib.resources import files
from shlex import quote
from sys import float_info

from ..estimate import MAX_GLOBAL_BYTES

WALL_TIME_LIMIT_SECONDS = 900
MAX_BATCH_SECONDS = 1_209_600
_EXAMPLE_RECORD_BYTES = 2_500  # Sensitivity scenario only. Actual JSON sizes vary.
DEFAULT_MINIMUM_FREE_BYTES = 64 * 1024**2
BATCH_MEMORY_MIB_PER_WORKER = 3072
SLURM_MEMORY_MIB_PER_WORKER = 4096


def batch_machine(workers):
    cpus = next(cpus for cpus in (2, 4, 8) if cpus >= workers)
    return f"e2-standard-{cpus}"


def review_resources(target, workers, *, estimated_wall_seconds=None, estimated_output_bytes=None,
                     minimum_free_bytes=DEFAULT_MINIMUM_FREE_BYTES, wall_time_limit_seconds=WALL_TIME_LIMIT_SECONDS):
    """Record optional operator estimates and the storage limits used by the recipes."""
    if type(wall_time_limit_seconds) is not int or not 1 <= wall_time_limit_seconds <= MAX_BATCH_SECONDS:
        raise ValueError(f"Batch wall time limit must be a whole number from 1 to {MAX_BATCH_SECONDS} seconds.")
    if target != "batch" and wall_time_limit_seconds != WALL_TIME_LIMIT_SECONDS:
        raise ValueError("A custom wall time limit is supported only for Batch.")
    if type(minimum_free_bytes) is not int or minimum_free_bytes < 0:
        raise ValueError("Minimum free space must be a nonnegative whole number of bytes.")
    if estimated_wall_seconds is not None and (
        type(estimated_wall_seconds) not in (int, float)
        or not 0 < estimated_wall_seconds <= float_info.max
    ):
        raise ValueError("Estimated wall time must be positive and finite.")
    if estimated_output_bytes is not None and (
        type(estimated_output_bytes) is not int or estimated_output_bytes < 0
    ):
        raise ValueError("Estimated output size must be a nonnegative whole number of bytes.")

    batch = target == "batch"
    allocation = {
        "nodes": 1,
        "cpus": workers,
        "memory_mib": workers * (BATCH_MEMORY_MIB_PER_WORKER if batch else SLURM_MEMORY_MIB_PER_WORKER),
        "machine_type": batch_machine(workers) if batch else None,
    }
    warnings = []
    if estimated_wall_seconds is None:
        warnings.append("Wall time is unknown. Use measurements from a comparable workload and allocation.")
    elif estimated_wall_seconds >= wall_time_limit_seconds:
        warnings.append(f"Estimated wall time reaches or exceeds the {wall_time_limit_seconds}-second scheduler limit.")
    if estimated_output_bytes is None:
        warnings.append("Output size is unknown. The recipe checks actual capacity at runtime.")
    elif estimated_output_bytes >= MAX_GLOBAL_BYTES:
        warnings.append("Estimated output reaches or exceeds the 100 GB job storage ceiling before temporary copies.")
    if batch:
        warnings.append("Batch scratch must hold the inputs, output and local archive together. "
                        "Archive publication also needs room for the destination copy. "
                        "The mounted volume check cannot verify cloud quotas.")
    return {
        "wall_time_limit_seconds": wall_time_limit_seconds,
        "allocation": allocation,
        "minimum_free_bytes": minimum_free_bytes,
        "max_job_storage_bytes": MAX_GLOBAL_BYTES,
        "estimated_wall_seconds": estimated_wall_seconds,
        "estimated_output_bytes": estimated_output_bytes,
        "warnings": warnings,
    }


def _scratch_estimates(resources, download_limit, expanded_limit, warnings):
    from ..experiments.local_storage import DEFAULT_RESERVE_BYTES

    # Use the worker default, independent of any local environment override.
    reserve = max(resources["minimum_free_bytes"], DEFAULT_RESERVE_BYTES)
    output = resources["estimated_output_bytes"]
    warnings.append(f"Check actual worker disk space after the OS and image. The job ceiling does not "
                    f"allocate space. Budget {reserve:,} bytes of reserve including the default "
                    f"{DEFAULT_RESERVE_BYTES >> 20} MiB Python write reserve.")
    if output is None:
        warnings.append("Scratch size is unknown. Budget output plus a local archive and a possible staging "
                        "copy. Allow extra for inputs, logs and temporary files.")
        return None, None
    scratch = 2 * output + reserve
    staged = scratch + output
    warnings.append(f"Scratch assumes output and an equal-size local archive plus reserve. A staged upload "
                    f"could need {staged:,} bytes including a third copy. Allow extra for inputs, logs and "
                    "temporary files.")
    if 2 * output >= resources["max_job_storage_bytes"]:
        warnings.append("Output and archive together may exceed the job storage ceiling.")
    if output >= expanded_limit:
        warnings.append("Estimated output reaches the expanded archive limit. Review recording and saves.")
    elif output >= download_limit:
        warnings.append("Check compression before submission. The archive may exceed the download limit.")
    return scratch, staged


def review_workload(config, resources):
    """Summarize a resolved CPU variant for a manual quote, without assuming a wall-clock rate."""
    from ..experiments.algorithms import REGISTRY
    from ..experiments.exposure import exposure
    from .operator import MAX_ARCHIVE_MEMBERS, MAX_DOWNLOAD_BYTES, MAX_EXPANDED_BYTES, _MAX_METADATA_BYTES

    plan = exposure(config)
    training = plan["training"]
    learners = training["learners"]
    workers = resources["allocation"]["cpus"]
    if not 1 <= workers <= min(8, learners):
        raise ValueError("Batch workers must be between one and eight and cannot exceed the learner count.")
    saves = plan["checkpoints"]["count_per_learner"]
    completed = training["completed_episodes_per_learner"]
    validation = plan["validation"]
    pairs = validation["total_with_retained_checkpoints"]
    evaluation = plan["evaluation"]["total"]
    durations = training["total_simulated_s"], pairs["simulated_s"], evaluation["simulated_s"]
    warnings = []
    calls = plan["learning"]["training_calls_per_learner"]
    calls = None if calls is None else calls * learners
    replay = 0
    if REGISTRY[config["algorithm"]["name"]].off_policy:
        replay = None if saves is None else saves * learners
        copies = "" if replay is None else f" ({replay:,} files)"
        warnings.append(f"Every off-policy checkpoint stores a compressed replay buffer{copies}. "
                        "Measure a populated buffer and review save frequency against the download limit. "
                        "Reducing validation history alone leaves these copies unchanged.")
    if calls or calls is None:
        frequency = "Frequent updates" if calls is None else f"{calls:,} planned training calls"
        warnings.append(f"{frequency} can grow diagnostics.jsonl and the report even with recording off. "
                        "Include both in the output estimate.")

    if config["training"].get("recording", {}).get("profile") == "minimal":
        warnings.append("Minimal recording can still collect extra fields for rewards. Measure episode files "
                        "with the same reward and recording cadence before estimating output.")

    # Each retained state repeats the complete episode prefix. Rollout rounding
    # can increase this lower bound, including for a truncated schedule preview.
    rows = sensitivity = None
    if saves is not None:
        every = plan["checkpoints"]["every_episodes"]
        rows = learners * (every * saves * (saves - 1) // 2 + completed)
        sensitivity = rows * _EXAMPLE_RECORD_BYTES
        if sensitivity >= _MAX_METADATA_BYTES:
            warnings.insert(0, f"Retrieval risk. At an illustrative {_EXAMPLE_RECORD_BYTES:,} bytes per record, "
                            f"at least {rows:,} cumulative episode records would use {sensitivity:,} bytes. "
                            f"The {_MAX_METADATA_BYTES >> 20} MiB metadata limit allows at most "
                            f"{_MAX_METADATA_BYTES // rows:,} bytes per record before other metadata. "
                            "Record sizes vary. Measure a shorter matching pilot and review save frequency "
                            "before spending. Scoring fewer checkpoints leaves these state files unchanged.")
    else:
        warnings.append("Save count is uncertain. Measure cumulative state.json sizes in a shorter matching "
                        "pilot and review save frequency against the metadata limit before spending.")
    scratch, staged = _scratch_estimates(resources, MAX_DOWNLOAD_BYTES, MAX_EXPANDED_BYTES, warnings)
    if pairs["episodes"] is not None and pairs["episodes"] >= MAX_ARCHIVE_MEMBERS:
        warnings.append("Validation receipts alone reach the archive member limit. Review validation history.")
    return dict(
        learners=learners, workers=workers, requested_episodes_per_learner=training["requested_episodes_per_learner"],
        completed_episodes_per_learner=completed, saved_checkpoints_per_learner=saves,
        checkpoint_episode_rows_minimum=rows, validation_pairs=pairs["episodes"],
        reused_final_pairs=validation["reused_final"]["episodes"],
        additional_validation_pairs=validation["additional_simulations"]["episodes"],
        evaluation_episodes=evaluation["episodes"],
        total_simulated_seconds=None if None in durations else sum(durations),
        metadata_sensitivity_bytes=sensitivity, replay_files=replay, training_calls=calls,
        estimated_scratch_bytes=scratch, staged_scratch_bytes=staged,
        retrieval=dict(max_download_bytes=MAX_DOWNLOAD_BYTES, max_expanded_bytes=MAX_EXPANDED_BYTES,
                       max_members=MAX_ARCHIVE_MEMBERS, max_metadata_bytes=_MAX_METADATA_BYTES),
        warnings=warnings,
    )


def guard_arguments(resources):
    """Embed a self-contained guard in the shell recipe for installed workers."""
    source = files(__package__).joinpath("_storage_guard.py").read_text(encoding="utf-8")
    reserve = quote(str(resources["minimum_free_bytes"]))
    return f'-I -c {quote(source)} --reserve {reserve} --ceiling {MAX_GLOBAL_BYTES}'
