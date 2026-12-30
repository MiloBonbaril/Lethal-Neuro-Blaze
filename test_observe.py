import tempfile
import unittest
from pathlib import Path

from arena import KEYS, MASKS
from main import Session
from test_session import duel, end


class ObservationTests(unittest.TestCase):
    def test_suggest_without_actions_training_or_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Session("live", Path(tmp), observe=True)
            for data in (duel(1), duel(2, lives=4), end(3)):
                self.assertEqual(session.packet(data), 0)
            self.assertEqual(len(session.state["q"]), len(KEYS))
            snapshot = session.snapshot()
            self.assertEqual(snapshot["players"][0]["kind"], "human")
            self.assertEqual(snapshot["players"][0]["label"], "J1")
            self.assertEqual(session.model._seen, 0)
            for cmd in ("training", "save", "end"):
                with self.assertRaises(ValueError):
                    session.control(cmd, True)
            self.assertFalse(list(session.path.iterdir()))

    def test_human_keys_stay_unknown_but_ale_knows_hers(self):
        for observe in (True, False):
            with self.subTest(observe=observe), tempfile.TemporaryDirectory() as tmp:
                session = Session("live", Path(tmp), observe=observe)
                session.packet(duel(1))
                self.assertFalse(session.pending[1][143:152].any())
                played = MASKS[session.state["action"]]
                session.packet(duel(2))
                keys = session.pending[1][143:152]
                self.assertEqual(keys[8], not observe)
                self.assertEqual(sum(1 << k for k in range(8) if keys[k]), 0 if observe else played)
