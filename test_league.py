import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import league
from arena import Frame, KEYS, OBS_SIZE, Player
from brain import Brain, Policy
from evaluation import Evaluation, append, read


class Stub:
    """Stands for brain.Policy: a tiny JSON file instead of weights."""

    loads = []

    def __init__(self, digest, seen):
        self.digest, self.seen, self.version = digest, seen, league.brain.VERSION

    @classmethod
    def load(cls, path):
        cls.loads.append(Path(path).name)
        return cls(**json.loads(Path(path).read_text()))


def row(model, digest, score=0.5):
    return dict(model=model, digest=digest, label="x", signature="s", complete=True, matches=3,
                known=3, wins=1, placement=2.0, score=score, ko_balance=0.0, time="t")


class LeagueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        patch = mock.patch.object(league.brain, "Policy", Stub, create=True)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        league.loaded.clear()
        Stub.loads = []

    def put(self, name, seen, digest=None):
        path = self.folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(digest=digest or name, seen=seen)))
        return path

    def test_nothing_at_all(self):
        with self.assertRaisesRegex(ValueError, "Ligue impossible"):
            league.choose(self.folder, [], 0)

    def test_baseline_only_is_explicit(self):
        self.put("reference-initiale.npz", 0)
        old, strong = league.choose(self.folder, [], 0)
        self.assertEqual((old["role"], strong["role"]), ("ancienne", "meilleure"))
        self.assertEqual({old["model"], strong["model"]}, {"reference-initiale.npz"})
        self.assertIn("référence initiale", old["fallback"])
        self.assertIn("référence initiale", strong["fallback"])

    def test_one_archive_faces_the_baseline(self):
        self.put("reference-initiale.npz", 0)
        self.put("generation-000010.npz", 100)
        old, strong = league.choose(self.folder, [], 0)
        self.assertEqual((old["model"], strong["model"]), ("reference-initiale.npz", "generation-000010.npz"))
        self.assertIn("la plus récente", strong["fallback"])

    def test_older_half_rotates_and_best_evaluated_wins(self):
        for i, prefix in enumerate(("generation", "autojeu", "ligue", "generation", "generation", "autojeu")):
            self.put(f"{prefix}-{i:06}.npz", i * 100)
        older = ["generation-000000.npz", "autojeu-000001.npz", "ligue-000002.npz"]
        seen = [league.choose(self.folder, [], match)[0]["model"] for match in range(6)]
        self.assertEqual(sorted(seen[:3]), sorted(older))
        self.assertEqual(seen[:3], seen[3:])
        old, strong = league.choose(self.folder, [row("generation-000003.npz", "generation-000003.npz")], 0)
        self.assertEqual(strong["model"], "generation-000003.npz")
        self.assertIsNone(strong["fallback"])
        self.assertIsNone(old["fallback"])

    def test_the_two_seats_differ_when_possible(self):
        self.put("generation-000001.npz", 1)
        self.put("generation-000002.npz", 2)
        rows = [row("generation-000001.npz", "generation-000001.npz", 1.0)]
        old, strong = league.choose(self.folder, rows, 0)
        self.assertEqual((old["model"], strong["model"]), ("generation-000002.npz", "generation-000001.npz"))
        self.assertIn("autre archive", old["fallback"])
        (self.folder / "generation-000002.npz").unlink()
        old, strong = league.choose(self.folder, rows, 1)
        self.assertEqual(old["model"], strong["model"])
        self.assertIn("même politique", old["fallback"])

    def test_auto_v2_references_and_manual_saves_are_ignored(self):
        for name in ("auto.npz", "episode-000001-2.npz", "references/v2-auto.npz",
                     "references/generation-000001.npz"):
            self.put(name, 999)
        self.put("generation-000001.npz", 1)
        picked = league.choose(self.folder, [], 0)
        self.assertEqual({p["model"] for p in picked}, {"generation-000001.npz"})
        self.assertEqual(set(Stub.loads), {"generation-000001.npz"})

    def test_broken_archives_are_skipped_and_mentioned(self):
        self.put("reference-initiale.npz", 0)
        (self.folder / "generation-000009.npz").write_text("broken")
        old, strong = league.choose(self.folder, [], 0)
        self.assertIn("generation-000009.npz", old["fallback"])
        self.assertIn("generation-000009.npz", strong["fallback"])
        self.assertEqual(strong["model"], "reference-initiale.npz")

    def test_policies_are_cached_until_the_file_changes(self):
        path = self.put("generation-000001.npz", 1)
        first = league.choose(self.folder, [], 0)[1]["policy"]
        self.assertIs(league.choose(self.folder, [], 1)[1]["policy"], first)
        self.assertEqual(len(Stub.loads), 1)
        self.put("generation-000001.npz", 2)
        os.utime(path, ns=(1, 1))
        self.assertEqual(league.choose(self.folder, [], 2)[1]["policy"].seen, 2)
        self.assertEqual(len(Stub.loads), 2)


if __name__ == "__main__":
    unittest.main()


class RealPolicyTest(unittest.TestCase):
    """End to end with brain.Policy: archive, evaluation, history, league."""

    def test_a_frozen_152_input_player_reads_the_prefix_of_154_values(self):
        league.loaded.clear()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Brain(152, len(KEYS), 3).save_policy(folder / "generation-000001.npz")
            policy = league.choose(folder, [], 0)[1]["policy"]
        self.assertEqual(policy.size, 152)
        obs = np.random.default_rng(0).random(154, np.float32)
        action, q, activations = policy.act(obs)
        self.assertEqual((action, q, activations), policy.act(obs[:152]))

    def test_the_evaluated_archive_takes_the_best_seat(self):
        league.loaded.clear()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for seed, name in enumerate(("reference-initiale.npz", "generation-000010.npz", "ligue-000020.npz")):
                Brain(OBS_SIZE, len(KEYS), seed).save_policy(folder / name)
            policy = Policy.load(folder / "generation-000010.npz")
            run = Evaluation("generation-000010.npz", policy, 3, "niv 5")
            players = [Player(i, 0.3 * (i + 1), 0.0, lives=3, character=i, team=i, cpu=i > 0) for i in range(2)]
            frame = Frame(players[0], (players[1],), 0.5, 0.5)
            obs = frame.obs(None, None)
            for _ in range(3):
                run.frame(frame)
                action, _, activations = policy.act(obs)
                run.decision(action, activations, obs)
                run.end("win", 1)
            append(folder / "evaluations.jsonl", run.summary(True))
            old, strong = league.choose(folder, read(folder / "evaluations.jsonl"), 0)
            self.assertEqual((strong["model"], strong["fallback"]), ("generation-000010.npz", None))
            self.assertNotEqual(old["policy"].digest, strong["policy"].digest)
