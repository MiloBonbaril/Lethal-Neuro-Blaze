import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from main import MASKS, Session
from test_session import duel, end, packet, player


GAPS = np.array([.35, .15, .05, .25])  # horizontal distance of each seat to the ball
STILL = .001 * GAPS  # guide of one step without moving: (1 - gamma) * 0.1 * distance


def board(seq, lives=(4, 4, 4, 4), kills=(0, 0, 0, 0), owner=99, struck=None, **ball):
    return packet(seq, *(player(i, .15+.2*i, lives=lives[i], kills=kills[i], pause=0 if i == struck else 4,
                               cpu=i != 0, character=i) for i in range(4)), owner=owner, **ball)


class SelfPlayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.session = Session("live", self.root, selfplay=True)

    def send(self, data):
        result = self.session.packet(data)
        if self.session.feedback is not None:
            self.session.update_four()
        return result

    def test_four_perspectives_and_rewards(self):
        a = self.session
        with patch.object(a.model, "act", side_effect=[(i, [0.0]*len(MASKS), [0.0]*192) for i in range(4)]):
            a.model.explored = False
            self.assertEqual(self.send(board(1)), bytes(MASKS[:4]))
        self.send(board(2, owner=3, struck=3, flight=(6, 0, 0, 0, 9, 1, 0, .05)))  # Ale 4 strikes
        self.assertEqual(a.state["samples"], [1]*4)
        self.assertEqual(a.model._seen, 0)  # Three-step returns mature two decisions later.
        self.send(board(3, owner=3, flight=(0, 51, 1, 0, 9, 1, 0, 0)))  # and the ball leaves
        self.send(board(4, owner=3))
        self.assertEqual((a.state["samples"], a.model._seen), ([3]*4, 4))
        np.testing.assert_allclose(a.model._obs[:4, 0], [.15, .35, .55, .75])
        np.testing.assert_array_equal(a.model._actions[:4], range(4))
        guide = STILL * (1 + .99 + .99**2)
        np.testing.assert_allclose(a.model._rewards[:4], guide + [0, 0, 0, .99 * .15], rtol=1e-5)
        self.assertTrue(all(p["kind"] == "ale" for p in a.snapshot()["players"]))

    def test_elimination_saves_and_keeps_other_trajectories(self):
        a = self.session
        self.send(board(1))
        args = ((0, 4, 4, 4), (0, 1, 0, 0))
        self.assertEqual(self.send(board(2, *args))[0], 0)
        np.testing.assert_array_equal(a.model._dones[:4], [True, True, False, False])
        # Potential falls to zero at the end of a life or on a KO.
        np.testing.assert_allclose(a.model._rewards[:2], [-2, 2] + .1 * GAPS[:2], rtol=1e-6)
        np.testing.assert_array_equal(a.model._rewards[2:4], [0, 0])  # not mature yet
        self.send(board(3, *args))
        self.assertEqual(a.state["samples"], [1, 1, 2, 2])
        self.assertEqual(self.send(end(4)), 1)
        self.assertEqual(a.matches[-1]["placement"], 4)
        self.assertIsNone(a.pending)
        live = Session("live", self.root)
        self.assertEqual(live.model._seen, 6)
        self.assertEqual(live.matches, [])
        self.assertEqual(live.history, [])

    def test_guards_and_pause(self):
        a = self.session
        with self.assertRaises(ValueError):
            Session("live", self.root, observe=True, selfplay=True)
        self.assertEqual(self.send(duel(1)), bytes(4))
        self.send(board(2))
        a.control("pause")
        self.send(board(3))
        a.control("resume")
        self.send(board(4))
        self.send(board(6))
        self.assertEqual(a.model._seen, 0)
        a.control("training", False)
        self.send(board(7))
        self.send(board(8))
        self.assertEqual(a.model._seen, 0)

    def test_delivery_deadline_and_pause(self):
        a = self.session
        with patch("main.time.monotonic", return_value=10), patch("main.waiting", return_value=False), \
                patch("main.socket.socket") as sock:
            a.exchange(board(1), "peer", sock, 10)
            self.assertEqual(len(sock.sendto.call_args.args[0]), 8)
            sock.reset_mock()
            a.exchange(board(2), "peer", sock, 9.99)
            sock.sendto.assert_not_called()
            self.assertEqual(a.state["samples"], [1]*4)
            a.exchange(board(3), "peer", sock, 10)
            self.assertEqual(a.state["samples"], [1]*4)
            a.control("pause")
            a.exchange(board(4), "peer", sock, 10)
            sock.sendto.assert_called_with(board(4)[:4] + bytes(4), "peer")

    def test_low_space_preserves_auto_without_pinning_new_generation(self):
        a = self.session
        a.state["episode"] = 10
        self.send(board(1))
        with patch("main.shutil.disk_usage") as usage:
            usage.return_value.free = 40 << 20
            self.send(board(2, lives=(3, 4, 4, 4)))
        self.assertIn("Espace faible", a.snapshot()["message"])
        self.assertFalse((a.path / "autojeu-000010.npz").exists())
        # Only Ale 1 lost a life. The other three trajectories are still open.
        self.assertEqual(Session("live", self.root).model._seen, 1)
        a.close()
        self.assertEqual(Session("live", self.root).model._seen, 4)
