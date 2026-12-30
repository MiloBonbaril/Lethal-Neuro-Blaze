import base64
import io
import json
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

import arena
import main
from PIL import Image
from arena import CHARACTERS, IDENTITY, INPUTS, KEYS, OBS_SIZE, SLOT, VERSION, Drill, decode, score
from brain import Brain
from main import MASKS, Session

FULL = 2418337.5


def player(index, x, y=0.1, hp=1.0, lives=5, kills=0, deaths=0, character=0, team=None, cpu=True, active=True,
           state=0, pause=4, body=0b0011001, jumps=1, energy=0.0, charge=0.0, clock=0.0, stun=0.0):
    team = index if team is None else team
    flags = cpu * 1 | active * 2
    return struct.pack("<4B6f", index, character, team, flags, x, y, hp * FULL, lives, kills, deaths) + struct.pack(
        "<4B4f", state, pause, body, jumps, energy, charge, clock, stun)


def packet(seq, *players, ball=(0.5, 0.5), owner=99, active=1, flight=(0, 51, 1, 0, 0, 0, 0, 0)):
    head = struct.pack("<i4B8f", seq, VERSION, 0, 0, len(players), 0, 0, 1, 1, *ball, owner, active)
    head += struct.pack("<4B4f", *flight)
    return head + b"".join(players)


def duel(seq, lives=5, cpu=5, hp=1.0, x=0.2, owner=99):
    return packet(seq, player(0, x, hp=hp, lives=lives, cpu=False), player(1, 0.8, lives=cpu), owner=owner)


def end(seq):
    return struct.pack("<i4B", seq, VERSION, 1, 0, 0)


class DecodeTests(unittest.TestCase):
    def test_sizes_and_identities(self):
        for n in (2, 3, 4):
            frame = decode(packet(1, *(player(i, 0.2 * i, character=11 - i, cpu=i == 1) for i in range(n))))
            self.assertEqual(len(packet(1, *(player(i, 0) for i in range(n)))), 60 + 48 * n)
            rows = frame.roster()
            self.assertEqual([r["label"] for r in rows], ["ALE", "CPU 2", "J3", "J4"][:n])
            self.assertEqual([r["kind"] for r in rows], ["ale", "cpu", "human", "human"][:n])
            self.assertEqual([r["character"] for r in rows], ["bag", "graf", "skate", "electro"][:n])
            json.dumps(rows, allow_nan=False)

    def test_non_contiguous_seats(self):
        frame = decode(packet(1, player(0, 0.2), player(3, 0.8)))
        self.assertEqual([p.index for p in frame.others], [3])

    def test_rejects_malformed_packets(self):
        good = packet(1, player(0, 0.2), player(1, 0.8))
        bad = [
            good[:-1],
            good + b"\0",
            good[:4] + b"\x01" + good[5:],
            good[:4] + b"\x02" + good[5:],
            b"",
            good[:7],
            packet(1, player(0, 0.2, energy=float("nan")), player(1, 0.8)),
            packet(1, player(0, 0.2), player(1, 0.8), flight=(0, 51, 1, 0, float("inf"), 0, 0, 0)),
            packet(1, player(0, 0.2)),
            packet(1, player(1, 0.2), player(2, 0.8)),
            packet(1, player(0, 0.2), player(0, 0.8)),
            packet(1, player(0, 0.2), player(4, 0.8)),
            packet(1, player(0, float("nan")), player(1, 0.8)),
            packet(1, player(0, 0.2), player(1, 0.8), ball=(float("inf"), 0)),
        ]
        for data in bad:
            with self.assertRaises(ValueError):
                decode(data)


class ObservationTests(unittest.TestCase):
    def test_first_24_inputs_keep_the_v1_meaning(self):
        old = decode(packet(1, player(0, 0.2, 0.1, 0.5), player(1, 0.6, 0.3, 0.75), ball=(0.4, 0.5)))
        new = decode(packet(2, player(0, 0.21, 0.1, 0.5), player(1, 0.58, 0.3, 0.75), ball=(0.45, 0.5), owner=1))
        strike = list(MASKS).index(32)
        expected = [0.21, 0.1, 0.58, 0.3, 0.45, 0.5, 0.24, 0.4, 0.24, 0.4, 0.37, 0.2,
                    0.1, 0, -0.2, 0, 0.5, 0, 0.5, 0.75, 0, 1, 1, 1]
        np.testing.assert_allclose(new.obs(old, strike)[:24], expected, atol=1e-5)

    def test_layout_characters_and_empty_slots(self):
        self.assertEqual((OBS_SIZE, SLOT, IDENTITY), (162, 22, 13))
        self.assertEqual(sum(size for _, size in INPUTS[:-1]), 154)  # those of V3.3
        self.assertEqual(sum(size for _, size in INPUTS), OBS_SIZE)
        self.assertEqual(sum(size for _, size in INPUTS[:6]), 105)
        far, near = player(1, 0.9, character=4, cpu=False), player(3, 0.3, character=200, lives=2)
        frame = decode(packet(1, player(0, 0.2, character=11, lives=4), far, near, owner=3))
        obs = frame.obs(None, 0)
        self.assertEqual((obs.shape, obs.dtype), ((OBS_SIZE,), np.float32))
        self.assertAlmostEqual(obs[24], 0.4)
        self.assertAlmostEqual(obs[25], 2 / 3, places=6)
        self.assertEqual(obs[26:39].argmax(), 11)
        first, second, third = (obs[39 + 22 * k : 61 + 22 * k] for k in range(3))
        self.assertAlmostEqual(first[1], 0.1, places=6)  # nearest first
        self.assertEqual((first[0], first[7], first[8], first[9:].argmax()), (1, 1, 1, 12))
        self.assertEqual((second[7], second[8], second[9:].argmax()), (0, 0, 4))
        self.assertFalse(third.any())

    def test_body_and_ball_inputs(self):
        me = player(0, 0.2, state=1, pause=2, body=0b1100011, jumps=1, energy=0.5, charge=0.25, clock=0.1, stun=0.2)
        # A rival's private state must not reach the network.
        rivals = [player(1, 0.8, **extra) for extra in ({}, dict(state=4, energy=1, charge=1, body=0x7F, stun=1))]
        frozen = (6, 0, 0, 0, 31, -0.6, 0.8, 0.3)
        obs, same = (decode(packet(1, me, r, flight=frozen)).obs(None, None) for r in rivals)
        np.testing.assert_array_equal(obs, same)
        parts, at = {}, 0
        for name, size in INPUTS:
            parts[name] = obs[at : at + size]
            at += size
        np.testing.assert_array_equal(np.flatnonzero(parts["État d'Ale"]), [1, 10 + 2])
        np.testing.assert_allclose(parts["Corps d'Ale"], [1, 1, 0, -1, 0, 0.5, 0.2], atol=1e-6)
        np.testing.assert_allclose(parts["Énergie et charge"], [1, 0.5, 1, 0.25, 0.1], atol=1e-6)
        np.testing.assert_array_equal(parts["État de la balle"], [0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(parts["Vol de la balle"], [0, 0.5, -0.6, 0.8, 0.3], atol=1e-6)

    def test_every_game_state_is_encoded_once(self):
        for phase in range(29):
            frame = decode(packet(1, player(0, 0.2), player(1, 0.8), flight=(phase, 51, 1, 0, 0, 0, 0, 0)))
            self.assertEqual(frame.obs(None, 0)[131:138].sum(), 1, phase)
        # Outside any hit pause no cell is lit.
        self.assertFalse(decode(duel(1)).obs(None, 0)[115:119].any())

    def test_held_keys_and_unknown_controller(self):
        frame = decode(duel(1))
        for action, mask in enumerate(MASKS):
            keys = frame.obs(None, action)[143:152]
            self.assertEqual(sum(1 << k for k in range(8) if keys[k]), mask)
            self.assertEqual(keys[8], 1)
            self.assertEqual(frame.obs(None, action)[23], bool(mask & 32))
        unknown = frame.obs(None, None)
        self.assertFalse(unknown[143:152].any())
        self.assertEqual(unknown[23], 0)

    def test_actions_keep_the_first_thirteen(self):
        self.assertEqual(MASKS[:13], [0, 1, 2, 16, 32, 64, 128, 17, 18, 40, 36, 33, 34])
        self.assertEqual(MASKS[13:], [4, 8, 41, 42, 65, 66, 72])
        self.assertEqual((len(KEYS), len(set(MASKS))), (20, 20))
        self.assertEqual(list(KEYS)[9], "Frappe basse")

    def test_velocity_follows_the_player_when_the_order_changes(self):
        old = decode(packet(1, player(0, 0.5), player(1, 0.7), player(2, 0.2)))
        new = decode(packet(2, player(0, 0.5), player(1, 0.71), player(2, 0.31)))
        obs = new.obs(old, 0)
        self.assertAlmostEqual(obs[39 + 3], 1.0, places=5)  # player 2, clipped 0.11 * 10
        self.assertAlmostEqual(obs[61 + 3], 0.1, places=5)  # player 1

    def test_drill_uses_the_same_inputs(self):
        self.assertEqual(Drill(1).frame.obs(None, 0).shape, (OBS_SIZE,))


class VisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for target, value in (("PORTRAITS", self.folder), ("faces", {})):
            patch = mock.patch.object(arena, target, value)
            patch.start()
            self.addCleanup(patch.stop)

    def pixels(self, *players):
        url = decode(packet(1, *players, active=0)).vision(None)
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as im:
            return im.convert("RGB")

    def test_portrait_replaces_the_rectangle_and_falls_back(self):
        Image.new("RGBA", (400, 400), (10, 200, 30, 255)).save(self.folder / "boom.png")
        (self.folder / "croc.png").write_bytes(b"not an image")
        # Player 0 has a portrait, 1 a broken file, 2 no file, 3 an unknown identity.
        im = self.pixels(*(player(i, 0.2 + 0.2 * i, 0.4, character=c) for i, c in enumerate((3, 4, 5, 250))))
        y = round(245 - 220 * 0.4) - 12
        seen = [im.getpixel((round(20 + 440 * (0.2 + 0.2 * i)), y)) for i in range(4)]
        self.assertEqual(seen[0], (10, 200, 30))
        self.assertEqual(seen[1:], [(34, 139, 231), (229, 208, 68), (73, 224, 73)])

    def test_colours_follow_the_team_then_the_seat(self):
        frame = decode(packet(1, player(0, 0.2, team=2), player(1, 0.5, team=0), player(2, 0.8, team=4)))
        self.assertEqual([p["color"] for p in frame.roster()], ["#e5d044", "#e64638", "#e5d044"])

    def test_ball_and_trail_take_the_last_hitter_colour(self):
        seats = player(0, 0.1), player(1, 0.9)
        old = decode(packet(1, *seats, ball=(0.4, 0.7)))
        for owner, expected in ((0, (230, 70, 56)), (1, (34, 139, 231)), (99, (255, 255, 255)), (-1, (255, 255, 255))):
            url = decode(packet(2, *seats, ball=(0.6, 0.7), owner=owner)).vision(old)
            with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as im:
                for x in (0.6, 0.5):  # ball, then trail
                    self.assertEqual(im.convert("RGB").getpixel((round(20 + 440 * x), round(245 - 220 * 0.7))), expected)

    def test_portrait_is_read_once_and_can_arrive_later(self):
        self.assertIsNone(arena.face(0))
        Image.new("RGBA", (400, 400), "red").save(self.folder / "kid.png")
        first = arena.face(0)
        (self.folder / "kid.png").unlink()
        self.assertIs(arena.face(0), first)


class ScoreTests(unittest.TestCase):
    def score(self, before, after, **owners):
        a = decode(packet(1, *before, owner=owners.get("was", 99)))
        b = decode(packet(2, *after, owner=owners.get("now", 99)))
        return score(a, b)

    def test_free_for_all_credits_only_ale(self):
        before = [player(0, 0.2), player(1, 0.5), player(2, 0.8)]
        hit = [player(0, 0.2), player(1, 0.5, hp=0.75), player(2, 0.8)]
        self.assertAlmostEqual(self.score(before, hit, was=0, now=0)[0], 0.25)
        self.assertEqual(self.score(before, hit, was=2, now=2), (0.0, None))
        gone = [player(0, 0.2), player(1, 0.5, lives=4), player(2, 0.8, kills=1)]
        self.assertEqual(self.score(before, gone, was=2, now=2), (0.0, None))
        mine = [player(0, 0.2, kills=1), player(1, 0.5, lives=4), player(2, 0.8)]
        self.assertEqual(self.score(before, mine, was=0, now=0), (2.0, "win"))
        lost = [player(0, 0.2, lives=4, kills=1), player(1, 0.5), player(2, 0.8)]
        self.assertEqual(self.score(before, lost), (-2.0, "loss"))


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.agent = Session("live", self.root)

    def test_round(self):
        a = self.agent
        self.assertEqual(a.packet(duel(1, x=-10)), 0)
        self.assertEqual(a.state["step"], 0)
        self.assertIn(a.packet(duel(2)), MASKS)
        self.assertTrue(a.snapshot()["vision"].startswith("data:image/png;base64,"))
        self.assertEqual(len(a.state["neurons"]), 192)
        a.packet(duel(3, owner=0))
        a.packet(duel(4, hp=0.75, owner=0))
        self.assertAlmostEqual(a.state["reward_events"], -0.25)  # taking the ball pays nothing
        self.assertAlmostEqual(a.state["reward"], -0.25 + 2 * (0.99 * -0.03 + 0.03))  # the guide
        a.packet(duel(5, lives=4, x=-10))
        self.assertEqual(a.history[-1]["result"], "loss")
        self.assertAlmostEqual(a.history[-1]["events"], -2.25)
        self.assertAlmostEqual(a.history[-1]["reward"], -2.25 + 0.0006 + 0.03)
        self.assertEqual(a.model._seen, 3)
        b = Session("live", self.root)
        self.assertEqual(b.model._seen, 3)
        self.assertEqual(b.state["episode"], 2)

    def test_older_folders_are_never_touched(self):
        folders = [self.root / name for name in ("live", "live-v2", "live-v3", "live-v3.1", "live-v3.2", "live-v3.3")]
        for old in folders:
            old.mkdir()
            (old / "auto.npz").write_bytes(b"old")
        former = folders[-1] / "auto.npz"
        Brain(OBS_SIZE, len(KEYS), 7).save(former)  # the only one that is read
        before = {old: (old / "auto.npz").read_bytes() for old in folders}
        a = Session("live", self.root)
        a.packet(duel(1))
        a.packet(duel(2, cpu=4))
        for old in folders:
            self.assertEqual([p.name for p in old.iterdir()], ["auto.npz"])
            self.assertEqual((old / "auto.npz").read_bytes(), before[old])
        self.assertTrue((self.root / "live-v3.4/auto.npz").exists())

    def test_four_player_match_with_elimination(self):
        a = self.agent
        cast = [dict(character=c, cpu=c != 5) for c in (0, 3, 5, 11)]

        def board(seq, *lives, owner=99, kills=0):
            return packet(seq, *(
                player(i, 0.2 + 0.2 * i, lives=n, kills=kills if i == 0 else 0, **cast[i])
                for i, n in enumerate(lives)), owner=owner)

        self.assertIn(a.packet(board(1, 1, 1, 1, 1)), MASKS)
        a.packet(board(2, 1, 0, 1, 1, kills=1, owner=0))
        self.assertEqual(a.history[-1]["result"], "win")
        self.assertIn(a.packet(board(3, 1, 0, 1, 1, kills=1)), MASKS)
        a.packet(board(4, 0, 0, 1, 1, kills=1))
        self.assertEqual(a.history[-1]["result"], "loss")
        self.assertEqual(a.packet(board(5, 0, 0, 1, 1, kills=1)), 0)
        self.assertEqual(a.state["placement"], 3)
        self.assertIn("éliminée", a.state["message"])
        a.packet(board(6, 0, 0, 0, 1, kills=1))
        self.assertEqual(a.state["placement"], 3)  # Later eliminations cannot improve our rank.

    def test_match_results(self):
        a = self.agent
        three = lambda seq, *lives: packet(seq, *(player(i, 0.2 + 0.3 * i, lives=n) for i, n in enumerate(lives)))
        a.packet(three(1, 1, 0, 1))
        a.packet(three(2, 1, 0, 0))
        self.assertEqual(a.packet(end(3)), 1)
        self.assertEqual({k: a.matches[-1][k] for k in ("result", "placement", "players")},
                         dict(result="win", placement=1, players=3))
        a.packet(three(4, 2, 2, 2))
        self.assertIsNone(a.state["placement"])
        a.packet(end(5))
        self.assertEqual(a.matches[-1]["result"], "unknown")

    def test_respawning_opponent_does_not_stop_play(self):
        a = self.agent
        a.packet(packet(1, player(0, 0.2), player(1, 0.5), player(2, 0.8)))
        self.assertIn(a.packet(packet(2, player(0, 0.2), player(1, -9), player(2, 0.8))), MASKS)
        self.assertIsNotNone(a.pending)
        a.packet(packet(3, player(0, 0.2), player(1, -9), player(2, -9)))
        self.assertIsNone(a.pending)

    def test_teams_and_old_bridge_are_refused(self):
        a = self.agent
        self.assertEqual(a.packet(packet(1, player(0, 0.2, team=1), player(1, 0.5, team=1), player(2, 0.8))), 0)
        self.assertIn("Équipes", a.state["message"])
        self.assertEqual(a.packet(struct.pack("<I16f", 2, *[0] * 16)), 0)
        self.assertEqual(a.packet(struct.pack("<I", 3)), 0)
        self.assertIn("ancienne", a.state["message"])
        self.assertFalse(a.matches)

    def test_rematch_and_pause(self):
        a = self.agent
        a.packet(duel(1, cpu=1))
        a.packet(duel(2, cpu=0))
        self.assertEqual(a.packet(end(3)), 1)
        self.assertEqual(a.matches[-1]["result"], "win")
        a.control("pause")
        self.assertEqual(a.packet(duel(4)), 0)
        self.assertEqual(a.packet(end(5)), 0)
        a.control("resume")
        a.packet(duel(6))
        a.packet(duel(8, hp=0))
        self.assertEqual(a.state["reward"], 0)

    def test_eval_is_frozen(self):
        a = Session("lab", self.root)
        a.control("training", False)
        for _ in range(100):
            a.lab()
        self.assertTrue(a.history)
        self.assertEqual(a.model._seen, 0)
        a.control("save")
        a.control("load", a.state["checkpoints"][0])
        for cmd, val in [("epsilon", float("nan")), ("load", "../live/auto.npz"), ("speed", 2), ("training", 1)]:
            with self.assertRaises(ValueError):
                a.control(cmd, val)

    def test_generation_survives_auto_save(self):
        a = self.agent
        a.state["episode"] = 10
        a.packet(duel(1))
        a.packet(duel(2, cpu=4))
        generation = a.path / "generation-000010.npz"
        data = generation.read_bytes()
        a.packet(duel(3, cpu=4))
        a.packet(duel(4, cpu=3))
        self.assertEqual(data, generation.read_bytes())
        self.assertNotEqual(data, (a.path / "auto.npz").read_bytes())

    def test_portraits_are_local_and_allowlisted(self):
        folder = self.root / "portraits"
        folder.mkdir()
        (folder / "kid.png").write_bytes(b"\x89PNG test")
        (folder / "secret.png").write_bytes(b"no")
        with mock.patch.object(main, "PORTRAITS", folder), ThreadingHTTPServer(
            ("127.0.0.1", 0), main.handler(self.agent)
        ) as http:
            threading.Thread(target=http.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{http.server_port}/portrait/"
            with urllib.request.urlopen(base + "kid.png") as reply:
                self.assertEqual(reply.headers["Content-Type"], "image/png")
                self.assertEqual(reply.read(), b"\x89PNG test")
            for name in ("robot.png", "secret.png", "../portraits/kid.png", "%2e%2e/kid.png"):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(base + name)
                self.assertEqual(caught.exception.code, 404)
                caught.exception.close()
            http.shutdown()
        self.assertEqual(len(CHARACTERS), 12)


if __name__ == "__main__":
    unittest.main()
