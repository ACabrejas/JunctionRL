"""Choose validation points independently of the checkpoints kept for recovery."""


def normalize_history(training, history):
    """Validate an explicit schedule without adding a default to legacy plans."""
    if not isinstance(history, dict) or history.get("mode") not in ("all", "final", "periodic"):
        raise ValueError("validation.history.mode must be all, final or periodic")
    periodic = history["mode"] == "periodic"
    if history.keys() - ({"mode", "every_episodes"} if periodic else {"mode"}):
        raise ValueError("validation.history accepts only mode and, for periodic, every_episodes")
    if periodic:
        every = history.get("every_episodes")
        if type(every) is not int or every < 1:
            raise ValueError("validation.history.every_episodes must be a positive integer")
        save = training.get("checkpoint_every_episodes")
        if type(save) is not int or save < 1:
            raise ValueError("training.checkpoint_every_episodes must be a positive integer")
        if every % save:
            raise ValueError(
                "validation.history.every_episodes must be a multiple of training.checkpoint_every_episodes "
                f"({save}). Choose a matching interval or save more often."
            )
    return dict(history)


def selected_indices(training, history, completed_episodes):
    """Return indices into one learner's ordered, actual retained checkpoints.

    A rollout may cross several save and scoring thresholds before a model is
    published. Use that model once, and always include the final model once.
    """
    schedule = normalize_history(training, history) if history is not None else {"mode": "all"}
    every = schedule.get("every_episodes")
    selected = []
    previous = 0
    last = None
    for index, completed in enumerate(completed_episodes):
        if type(completed) is not int or completed <= previous:
            raise ValueError("Retained checkpoint episodes must be strictly increasing positive integers")
        if schedule["mode"] == "all" or (every and completed // every > previous // every):
            selected.append(index)
        previous = completed
        last = index
    if last is not None and (not selected or selected[-1] != last):
        selected.append(last)
    return selected
