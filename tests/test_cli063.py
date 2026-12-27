"""Local scoring commands must preserve the operator's selection and approval."""

import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from junctionrl.cli import main


class ScoringCommands(TestCase):
    run_dir = Path("local run").resolve()
    score = ["score-checkpoints", "--run", str(run_dir), "--policy-seed", "15"]

    def setUp(self):
        self.engine = Mock(spec=["preview_scores", "score_checkpoints", "score_progress"])
        modules = patch.dict(sys.modules, {"junctionrl.experiments.scoring": self.engine})
        modules.start()
        self.addCleanup(modules.stop)

    def invoke(self, args):
        with redirect_stdout(StringIO()) as output:
            main(args)
        return json.loads(output.getvalue())

    def test_selection_previews_only(self):
        preview = {"requestId": "reviewed", "remaining": 2}
        self.engine.preview_scores.return_value = preview
        for flags, selection in (
            (["--latest"], {"latest": True}),
            (["--episodes", "5", "23"], {"episodes": [5, 23]}),
            (["--range", "5", "23", "--stride", "2"], {"start": 5, "end": 23, "stride": 2}),
        ):
            self.assertEqual(self.invoke(self.score + flags), preview)
            self.engine.preview_scores.assert_called_with(self.run_dir, dict(selection, policy_seed=15))
        self.engine.score_checkpoints.assert_not_called()

    def test_explicit_approval_and_trust(self):
        self.engine.score_checkpoints.return_value = {"completed": 2}
        flags = ["--episodes", "5", "23", "--approve", "reviewed", "--trust-models"]
        self.assertEqual(self.invoke(self.score + flags), {"completed": 2})
        self.engine.score_checkpoints.assert_called_once_with(
            self.run_dir, {"policy_seed": 15, "episodes": [5, 23]}, approve="reviewed", trust=True)

    def test_invalid_arguments_never_dispatch(self):
        for flags in (
            ["--latest", "--approve", "id"],
            ["--latest", "--trust-models"],
            ["--latest", "--approve", "id", "--trust"],
            ["--latest", "--approve", "id", "--approve", "other", "--trust-models"],
            ["--latest", "--stride", "2"],
            ["--latest", "--episodes", "5"],
            ["--episodes", "5", "--episodes", "10"],
        ):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(self.score + flags)
            self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.engine.method_calls)

    def test_progress_is_read_only(self):
        args = ["score-progress", "--run", str(self.run_dir)]
        self.engine.score_progress.return_value = None
        self.assertIsNone(self.invoke(args))
        self.engine.score_progress.assert_called_once_with(self.run_dir, request_id=None)
        progress = {"requestId": "reviewed", "completed": 1, "total": 2}
        self.engine.score_progress.return_value = progress
        self.assertEqual(self.invoke(args + ["--request-id", "reviewed"]), progress)
        self.engine.score_progress.assert_called_with(self.run_dir, request_id="reviewed")
        self.engine.score_checkpoints.assert_not_called()
