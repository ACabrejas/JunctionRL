"""Workbench schedule and approval boundaries, with no model or simulator."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from junctionrl.gui import execution, score_actions
from junctionrl.gui.app import source_id


class Schedules(unittest.TestCase):
    def test_starter_workspace_and_expanded_drafts(self):
        starter = execution.starter()
        self.assertEqual(source_id(starter), "8e88dfbd95f0dc0d49cc71c8cbef8efd69515db446772d342e228e99665a8f02")
        config = starter["config"]
        self.assertEqual(config["validation"]["history"], {"mode": "final"})
        config["training"]["episodes"] = 10001
        row, = execution.preview_variants([config], {"mode": "automatic"})
        self.assertFalse(row["errors"])
        self.assertEqual(len(row["config"]["training"]["traffic_seeds"]), 10001)
        self.assertEqual(row["exposure"]["validation"]["additional_simulations"]["episodes"], 0)
        self.assertEqual(execution.resolve_draft([config])[0]["training"]["traffic_seeds"], list(range(101, 107)))
        config["training"]["episodes"] = 10 ** 9
        issue = execution.preview_variants([config], {"mode": "automatic"})[0]["errors"][0]
        self.assertIn("CLI", issue["message"])

    def test_review_field_links(self):
        config = execution.starter()["config"]
        row, = execution.preview_variants([config], dict(mode="automatic", validation=0))
        self.assertEqual(row["errors"][0]["path"], "seedPolicy.validation")
        config["validation"]["history"] = dict(mode="periodic", every_episodes=3)
        config["training"]["checkpoint_every_episodes"] = 2
        row, = execution.preview_variants([config])
        self.assertEqual(row["errors"][0]["path"], "validation.history.every_episodes")


class ScoringActions(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.server = SimpleNamespace(guard=RLock(), runs=[self.root], seeds=[None],
                                      score_reviews={}, score_failures={}, active_score=None)
        self.key = "d" * 64
        self.data = dict(index=0, source="run", selection=dict(policy_seed=11, latest=True))
        self.approval = dict(approve=self.key, trust=True)
        self.api = self.enter_patch("scoring")
        self.enter_patch("load_catalog_entry").return_value = dict(learner=dict(seed=11))
        self.api.preview_scores.return_value = dict(requestId=self.key, ready=True)
        self.api.score_progress.return_value = dict(state="pairs_complete", total=3, completed=3)

    def enter_patch(self, name):
        context = patch.object(score_actions, name)
        self.addCleanup(context.stop)
        return context.start()

    def action(self, op, **fields):
        return score_actions.scores(self.server, op, dict(self.data, **fields), lambda item: "run")

    def test_no_implicit_or_stale_approval(self):
        with self.assertRaises(ValueError):
            self.action("run", **self.approval)
        for override in (dict(index=-1), dict(index=False), dict(source="other"), dict(path="outside"),
                         dict(selection=dict(policy_seed=12, latest=True))):
            with self.assertRaises(ValueError):
                self.action("preview", **override)
        self.action("preview")
        for override in (dict(trust=1), dict(trust=False), dict(approve="other")):
            with self.assertRaises(ValueError):
                self.action("run", **dict(self.approval, **override))
        self.api.preview_scores.return_value["requestId"] = "f" * 64
        with self.assertRaises(ValueError):
            self.action("run", **self.approval)
        self.api.score_checkpoints.assert_not_called()

    def test_progress_alone_never_proves_completion(self):
        self.assertEqual(self.action("status", requestId=self.key)["state"], "interrupted")
        self.action("preview")
        hold = Event()
        started = Event()
        def work(*args, **kwargs):
            started.set()
            hold.wait(5)
        self.api.score_checkpoints.side_effect = work
        try:
            self.assertEqual(self.action("run", **self.approval)["state"], "pending")
            self.assertTrue(started.wait(3))
            self.assertEqual(self.action("status", requestId=self.key)["state"], "running")
            with self.assertRaises(ValueError):
                self.action("run", **self.approval)
        finally:
            hold.set()
        self.api.score_checkpoints.assert_called_once_with(self.root, self.data["selection"],
                                                           approve=self.key, trust=True)
        output = self.root / "supplemental" / self.key / "scores.json"
        output.parent.mkdir(parents=True)
        output.touch()
        self.api.read_scores.return_value = dict(selection=self.data["selection"], pairs=[1, 2, 3])
        self.assertEqual(self.action("status", requestId=self.key)["state"], "completed")
        self.api.read_scores.side_effect = ValueError("Corrupt receipt")
        with self.assertRaisesRegex(ValueError, "Corrupt receipt"):
            self.action("status", requestId=self.key)
