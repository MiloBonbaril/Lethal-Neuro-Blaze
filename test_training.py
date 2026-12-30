"""Integration of the V3 learner, evaluation and league in a Session. No game, no real run."""

import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import brain
import main
from arena import KEYS, OBS_SIZE
from brain import Brain, Policy
from main import MASKS, REFERENCE, Session
from test_selfplay import board
from test_session import duel, end, packet, player


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "live-v3.4"
        free = mock.patch.object(main, "waiting", return_value=False)  # sockets are mocks here
        free.start()
        self.addCleanup(free.stop)

    def patient(self):
        """A deadline that a slow test machine always meets."""
        patch = mock.patch.object(main, "DEADLINE", 60)
        patch.start()
        self.addCleanup(patch.stop)

    def four(self, session, *packets):
        for data in packets:
            session.packet(data)
            if session.feedback is not None:
                session.update_four()

    def archive(self, name, seed, seen=0):
        self.folder.mkdir(exist_ok=True)
        model = Brain(OBS_SIZE, len(KEYS), seed)
        model._seen = seen
        model.save_policy(self.folder / name)
        return model.policy().digest

    def match(self, session, seq, cpu=0):
        """One whole duel, won by Ale, and its rematch."""
        session.packet(duel(seq, lives=2, cpu=1))
        session.packet(duel(seq + 1, lives=2, cpu=1))
        session.packet(duel(seq + 2, lives=2, cpu=cpu))
        return session.packet(end(seq + 3))


class LearningTests(Base):
    def test_three_step_returns_reach_the_replay(self):
        a = Session("live", self.root)
        for seq, hp in ((1, 1), (2, .9), (3, .7), (4, .6)):
            a.packet(duel(seq, hp=hp))
        self.assertEqual(a.model._seen, 1)
        g = a.model.gamma
        still = .1 * abs(float(a.model._obs[0][6])) * (1 - g)  # guidance of a step without movement
        self.assertAlmostEqual(float(a.model._rewards[0]), -.1 - .2 * g - .1 * g * g + still * (1 + g + g * g),
                               places=5)
        self.assertAlmostEqual(float(a.model._discounts[0]), g ** 3, places=6)
        a.packet(duel(6, hp=.1))  # a lost packet cuts the windows, its damage is not learned
        a.drain()
        self.assertEqual(a.model._seen, 3)
        self.assertFalse(a.model._dones[:3].any())
        self.assertAlmostEqual(float(a.model._rewards[2]), -.1 + still, places=5)

    def test_the_game_is_answered_before_learning(self):
        self.patient()
        a, order = Session("live", self.root), []
        sock = mock.Mock()
        sock.sendto.side_effect = lambda *_: order.append("reply")
        learn = a.model.learn
        with mock.patch.object(a.model, "learn", side_effect=lambda *x: order.append("learn") or learn(*x)):
            for seq in range(1, 6):
                a.exchange(duel(seq), "peer", sock, time.monotonic())
        self.assertEqual(order, ["reply"] * 4 + ["learn", "reply", "learn"])

    def test_a_knockout_is_answered_before_the_save(self):
        self.patient()
        a, order = Session("live", self.root), []
        sock = mock.Mock()
        sock.sendto.side_effect = lambda data, _: order.append(data[4])
        a.packet(duel(1))
        a.packet(duel(2))
        keep = a.keep
        with mock.patch.object(a, "keep", side_effect=lambda **_: order.append("save") or keep()):
            a.exchange(duel(3, cpu=4), "peer", sock, time.monotonic())
        self.assertEqual(order, [0, "save"])
        self.assertEqual((a.history[-1]["result"], a.history[-1]["events"]), ("win", 2.0))
        self.assertEqual((a.model._seen, a.state["episode"], a.state["reward"]), (2, 2, 0.0))
        self.assertTrue(a.model._dones[:2].all())
        self.assertEqual(Session("live", self.root).model._seen, 2)
        a.exchange(duel(4, cpu=4), "peer", sock, time.monotonic())  # the next life starts clean
        self.assertEqual((a.model._seen, a.steps), (2, 1))

    def test_seats_never_mix(self):
        a = Session("live", self.root, selfplay=True)
        self.four(a, *(board(i) for i in range(1, 6)), board(7))
        a.drain()
        n = a.model._count
        self.assertEqual(n, 16)
        np.testing.assert_allclose(a.model._obs[:n, 0], a.model._next_obs[:n, 0])
        np.testing.assert_allclose(np.sort(a.model._obs[:n, 0]), np.repeat([.15, .35, .55, .75], 4), atol=1e-6)

    def test_older_folders_are_never_opened(self):
        for name in ("live", "live-v2"):
            (self.root / name).mkdir()
            (self.root / name / "auto.npz").write_bytes(b"old")
        self.match(Session("live", self.root), 1)
        for name in ("live", "live-v2"):
            self.assertEqual([p.name for p in (self.root / name).iterdir()], ["auto.npz"])
            self.assertEqual((self.root / name / "auto.npz").read_bytes(), b"old")

    def test_reference_is_the_untrained_network_and_stays(self):
        a = Session("live", self.root)
        first = (self.folder / REFERENCE).read_bytes()
        self.assertEqual(Policy.load(self.folder / REFERENCE).digest, a.model.policy().digest)
        self.match(a, 1)
        a.close()
        Session("live", self.root)
        self.assertEqual((self.folder / REFERENCE).read_bytes(), first)
        self.assertLess(len(first), 300_000)

    def test_damaged_save_falls_back_on_the_previous_one(self):
        a = Session("live", self.root)
        self.match(a, 1)
        seen = a.model._seen
        a.keep()
        auto = self.folder / "auto.npz"
        auto.write_bytes(auto.read_bytes()[:1000])
        b = Session("live", self.root)
        self.assertEqual(b.model._seen, seen)
        self.assertTrue(list(self.folder.glob("auto-illisible-*.npz")))
        self.assertIn("précédente", b.snapshot()["message"])
        self.match(b, 1)
        self.assertGreater(Session("live", self.root).model._seen, seen)

    def test_foreign_checkpoint_stops_instead_of_being_replaced(self):
        self.folder.mkdir()
        Brain(24, 13).save(self.folder / "auto.npz")
        data = (self.folder / "auto.npz").read_bytes()
        with self.assertRaises(ValueError):
            Session("live", self.root)
        self.assertEqual((self.folder / "auto.npz").read_bytes(), data)

    def test_full_disk_keeps_training_and_the_last_file(self):
        a = Session("live", self.root)
        self.match(a, 1)
        data = (self.folder / "auto.npz").read_bytes()
        with mock.patch.object(brain.tempfile, "mkstemp", side_effect=OSError(28, "No space left on device")):
            self.match(a, 10)
        self.assertIn("Sauvegarde impossible", a.snapshot()["message"])
        self.assertEqual((self.folder / "auto.npz").read_bytes(), data)
        self.match(a, 20)
        self.assertNotIn("impossible", a.snapshot()["message"])

    def test_loading_an_archive_keeps_the_current_learner(self):
        a = Session("live", self.root)
        self.match(a, 1)
        seen = a.model._seen
        a.control("load", REFERENCE)
        self.assertEqual((a.model._seen, a.model._count), (0, 0))
        a.control("load", "avant-chargement.npz")
        self.assertEqual(a.model._seen, seen)


class TelemetryTests(Base):
    def check(self, view, q, action):
        advantage = view["decision"]["advantage"]
        self.assertAlmostEqual(advantage, q[action] - sum(q) / len(q), places=4)
        first, second = view["layers"]
        recall = sum(view["recall"]["contributions"])
        for value in (second["bias"] + sum(second["contributions"]),
                      first["bias"] + sum(first["contributions"]) + recall,
                      view["inputs"]["bias"] + sum(g["contribution"] for g in view["inputs"]["groups"])):
            self.assertAlmostEqual(value, advantage, places=4)

    def test_published_contributions_add_up(self):
        a = Session("live", self.root)
        for seq in range(1, 5):
            a.packet(duel(seq, x=.1 * seq))
        s = a.snapshot()
        json.dumps(s, allow_nan=False)
        view = s["brain"]
        self.check(view, s["q"], s["action"])
        self.assertEqual([row["size"] for row in view["layers"]], [128, 64])
        self.assertEqual(sum((row["values"] for row in view["layers"]), []), s["neurons"])
        self.assertEqual((view["role"], view["model"], view["window"]), ("apprenante", "auto.npz", 4))
        self.assertAlmostEqual(view["recall"]["values"][0], .4, places=5)
        self.assertEqual(sorted(i for g in view["recall"]["groups"] for i in g["indices"]), list(range(24)))
        self.assertEqual(view["inputs"]["groups"][-1]["stop"], OBS_SIZE)
        self.assertEqual(len(view["inputs"]["values"]), OBS_SIZE)
        self.assertEqual(view["inputs"]["values"][:24], view["recall"]["values"])
        self.assertIsNone(s["learning"]["loss"])

    def test_viewed_seat(self):
        a = Session("live", self.root, selfplay=True)
        a.control("view", 2)
        self.four(a, board(1))
        s = a.snapshot()
        self.assertEqual((s["brain"]["seat"], s["brain"]["label"]), (2, "Ale 3"))
        self.assertAlmostEqual(s["brain"]["recall"]["values"][0], .55, places=5)
        self.check(s["brain"], s["q"], s["action"])
        self.assertEqual(s["players"][2]["move"], s["actions"][s["action"]])
        for bad in (4, True, "1"):
            with self.assertRaises(ValueError):
                a.control("view", bad)

    def test_deadline(self):
        a = Session("live", self.root, league=True)
        times = []
        for seq in range(1, 200):
            start = time.perf_counter()
            a.packet(board(seq))
            times.append(time.perf_counter() - start)
            a.update_four()
        # The bridge waits 6 ms. Half of it is a margin for a busy machine.
        self.assertLess(sorted(times)[len(times) // 2], .003)


class EvaluationTests(Base):
    def test_one_flag_measures_the_initial_model_without_touching_auto(self):
        a = Session("live", self.root)
        self.match(a, 1)
        a.close()
        before = {p.name: p.read_bytes() for p in self.folder.iterdir() if p.is_file()}
        b = Session("live", self.root, evaluate=REFERENCE, matches=2, label="CPU 5")
        self.assertEqual((b.state["training"], b.state["epsilon"]), (False, 0.0))
        self.match(b, 1)
        self.assertEqual(b.snapshot()["evaluation"]["done"], 1)
        self.assertEqual(b.snapshot()["brain"]["role"], "evaluee")
        self.match(b, 10)
        self.assertIsNone(b.snapshot()["evaluation"])
        row = b.evaluations[-1]
        self.assertEqual((row["model"], row["complete"], row["wins"], row["matches"]), (REFERENCE, True, 2, 2))
        self.match(b, 20)  # play goes on, still frozen
        for command, value in (("training", True), ("save", None), ("load", REFERENCE), ("epsilon", 1), ("end", None)):
            with self.assertRaises(ValueError):
                b.control(command, value)
        b.close()
        after = {p.name: p.read_bytes() for p in self.folder.iterdir() if p.is_file()}
        self.assertTrue(after.pop("evaluations.jsonl"))
        self.assertEqual(after, before)
        self.assertEqual(b.model._seen, 0)

    def test_choices_are_greedy_and_reproducible(self):
        runs = []
        for _ in range(2):
            a = Session("live", self.root, evaluate=REFERENCE)
            runs.append([a.packet(duel(seq, x=.04 * seq)) for seq in range(1, 20)])
            self.assertFalse(a.state["explored"])
        self.assertEqual(*runs)

    def test_evaluation_during_training_waits_then_gives_the_learner_back(self):
        a = Session("live", self.root)
        a.packet(duel(1))
        a.packet(duel(2))
        a.control("evaluate", dict(model=REFERENCE, matches=1, label=""))
        seen, weights, epsilon = a.model._seen, a.model._theta.copy(), a.explore
        a.packet(duel(3))
        self.assertTrue(a.snapshot()["evaluation"]["waiting"])
        a.packet(end(4))
        self.assertEqual(a.evaluation.state()["done"], 0)
        self.match(a, 5)
        self.assertIsNone(a.evaluation)
        self.assertEqual((a.state["training"], a.state["epsilon"]), (True, epsilon))
        self.assertEqual(a.model._seen, seen)
        np.testing.assert_array_equal(a.model._theta, weights)
        self.assertFalse(a.history and a.history[-1]["training"] is False)
        self.match(a, 10)
        self.assertGreater(a.model._seen, seen)

    def test_a_finished_series_stops_asking_for_rematches(self):
        self.patient()
        a, replies = Session("live", self.root, evaluate=REFERENCE, matches=2), []
        sock = mock.Mock()
        sock.sendto.side_effect = lambda data, _: replies.append(data[4])
        def match(seq):
            for i, cpu in enumerate((1, 1, 0)):
                a.exchange(duel(seq + i, lives=2, cpu=cpu), "peer", sock, time.monotonic())
            a.exchange(end(seq + 3), "peer", sock, time.monotonic())
            return replies[-1]
        self.assertEqual((match(1), match(5)), (1, 0))
        self.assertIsNone(a.evaluation)
        self.assertEqual(a.state["message"], main.OVER)
        digest = a.kept[1].digest
        self.assertEqual(match(9), 0)  # a rematch by hand still plays, frozen, only once
        self.assertEqual(len(a.evaluations), 1)
        a.control("evaluate", dict(model=REFERENCE, matches=2, label="suite"))
        self.assertEqual((match(13), match(17)), (1, 0))
        self.assertEqual([r["matches"] for r in a.evaluations], [2, 2])
        self.assertEqual(a.kept[1].digest, digest)
        self.assertEqual((a.model._seen, (self.folder / "auto.npz").exists()), (0, False))

    def test_an_uncounted_match_is_replayed(self):
        a = Session("live", self.root, evaluate=REFERENCE, matches=1)
        a.packet(packet(1, player(0, .2, cpu=False, deaths=1), player(1, .8)))
        self.assertEqual(a.packet(end(2)), 1)
        self.assertEqual(self.match(a, 3), 0)

    def test_training_goes_on_after_an_evaluation_from_the_interface(self):
        a = Session("live", self.root)
        a.control("evaluate", dict(model=REFERENCE, matches=1, label=""))
        self.assertEqual(self.match(a, 1), 1)
        self.assertTrue(a.state["training"])
        self.assertEqual(self.match(a, 5), 1)

    def test_match_left_without_rematch_does_not_cost_the_next_one(self):
        for before, pause in ((dict(lives=3, cpu=2), 0), (dict(lives=5, cpu=5), 5)):
            with self.subTest(before=before), tempfile.TemporaryDirectory() as tmp:
                a = Session("live", Path(tmp))
                a.packet(duel(1, **before))
                a.packet(duel(2, **before))
                a.control("evaluate", dict(model=REFERENCE, matches=1, label=""))
                a.packet(duel(3, **before))
                self.assertFalse(a.ready)  # still the same match
                a.last_packet -= pause
                a.packet(duel(4))
                self.assertTrue(a.ready)
                a.packet(duel(5, cpu=0))
                a.packet(end(6))
                self.assertEqual((a.evaluations[-1]["matches"], a.evaluations[-1]["wins"]), (1, 1))

    def test_a_silence_inside_a_started_match_is_not_a_new_match(self):
        a = Session("live", self.root)
        a.packet(duel(1, hp=.5))
        a.control("evaluate", dict(model=REFERENCE, matches=1, label=""))
        a.last_packet -= 60
        a.packet(duel(2, hp=.5))
        self.assertFalse(a.ready)

    def test_refusals_and_partial_result(self):
        a = Session("live", self.root)
        for value in (None, 3, dict(model="../x"), dict(model=REFERENCE, matches=0),
                      dict(model=REFERENCE, matches=1, label="a\nb")):
            with self.assertRaises(ValueError):
                a.control("evaluate", value)
        self.assertTrue(a.state["training"])
        a.control("evaluate", dict(model=REFERENCE, matches=3, label=""))
        self.match(a, 1)
        a.control("evaluate", None)
        self.assertEqual((a.evaluations[-1]["complete"], a.evaluations[-1]["matches"]), (False, 1))
        for options in (dict(observe=True), dict(selfplay=True), dict(league=True)):
            with self.assertRaises(ValueError):
                Session("live", self.root, evaluate=REFERENCE, **options)
            with self.assertRaises(ValueError):
                Session("live", self.root, **options).control("evaluate", dict(model=REFERENCE))


class LeagueTests(Base):
    def test_two_learn_and_two_stay_frozen(self):
        for i in range(4):
            self.archive(f"generation-{i:06}.npz", i, seen=i)
        a = Session("live", self.root, league=True)
        self.assertEqual([a.seat(i)[0] for i in range(4)], ["apprenante"] * 2 + ["ancienne", "meilleure"])
        frozen = [row["policy"].digest for row in a.opponents]
        self.assertEqual(len(a.packet(board(1))), 4)
        a.update_four()
        self.four(a, board(2, lives=(3, 4, 3, 4)), board(3, lives=(3, 4, 3, 4)))
        self.assertEqual(a.state["samples"], [1, 2, 0, 0])
        a.drain()
        self.assertLess(float(a.model._obs[: a.model._count, 0].max()), .5)  # seats 1 and 2 only
        self.assertEqual([row["policy"].digest for row in a.opponents], frozen)
        s = a.snapshot()
        self.assertIn("aucune évaluation", s["league"]["seats"][3]["fallback"])
        self.assertEqual(s["players"][3]["role"], "meilleure")
        a.packet(end(4))
        self.assertEqual(a.matches[-1]["opponents"][1]["role"], "ancienne")
        self.assertTrue((self.folder / "league/matches.jsonl").exists())

    def test_first_league_falls_back_on_the_reference(self):
        a = Session("live", self.root, league=True)
        for seat in a.snapshot()["league"]["seats"][2:]:
            self.assertEqual(seat["model"], REFERENCE)
            self.assertTrue(seat["fallback"])

    def test_v2_weights_can_never_enter(self):
        extra = self.folder / "references"
        extra.mkdir(parents=True)
        Brain(OBS_SIZE, len(KEYS), 9).save_policy(extra / "v2-auto.npz")
        digest = Policy.load(extra / "v2-auto.npz").digest
        self.archive("generation-000010.npz", 1, seen=5)
        row = dict(model="references/v2-auto.npz", digest=digest, label="", signature="s", complete=True,
                   matches=50, known=50, wins=50, placement=1, score=1, ko_balance=9, time="")
        (self.folder / "evaluations.jsonl").write_text(json.dumps(row) + "\n")
        a = Session("live", self.root, league=True)
        self.assertNotIn(digest, [r["policy"].digest for r in a.opponents])
        self.assertIn("references/v2-auto.npz", a.state["evaluables"])
        self.assertNotIn("references/v2-auto.npz", a.state["checkpoints"])
        with self.assertRaises(ValueError):
            a.control("load", "references/v2-auto.npz")


    def test_v2_file_renamed_as_an_archive_is_ignored(self):
        self.archive("generation-000010.npz", 1, seen=5)
        size = 105 * 128 + 128 + 128 * 64 + 64 + 64 * 13 + 13
        meta = dict(format="lethal-neuro-blaze-brain", version=1, size=105, actions=13,
                    hidden=[128, 64], seen=99, updates=9)
        path = self.folder / "generation-000020.npz"
        np.savez(path, meta=np.array(json.dumps(meta)), online=np.zeros(size, np.float32))
        old = Policy.load(path)
        self.assertEqual(old.version, 1)
        row = dict(model=path.name, digest=old.digest, label="", signature="s", complete=True, matches=50,
                   known=50, wins=50, placement=1, score=1, ko_balance=9, time="")
        (self.folder / "evaluations.jsonl").write_text(json.dumps(row) + "\n")
        a = Session("live", self.root, league=True)
        self.assertNotIn(path.name, [r["model"] for r in a.opponents])
        self.assertIn(path.name, a.opponents[1]["fallback"])


class OriginTests(Base):
    """V3.4 starts from the V3.3 weights alone, whose folder is never written."""

    def old(self, name="auto.npz", seed=9, size=154):
        folder = self.root / "live-v3.3"
        folder.mkdir(exist_ok=True)
        model = Brain(size, len(KEYS), seed, warmup=8, capacity=100)
        rng = np.random.default_rng(seed)
        for _ in range(120):
            model.learn(rng.random(size), 3, 1.0, rng.random(size), False)
        model.save(folder / name)
        return model

    def bytes(self):
        return {p.relative_to(self.root): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in (self.root / "live-v3.3").rglob("*") if p.is_file()}

    def test_weights_alone_are_taken_and_the_former_folder_is_untouched(self):
        old = self.old()
        before = self.bytes()
        a = Session("live", self.root)
        weights, bias = a.model._online[0]
        np.testing.assert_array_equal(weights[:154], old._online[0][0])
        self.assertFalse(weights[154:].any())
        obs = np.random.default_rng(1).random(OBS_SIZE, np.float32)
        np.testing.assert_allclose(a.model.act(obs, 0)[1], old.act(obs[:154], 0)[1], rtol=1e-5)
        self.assertEqual((a.model._seen, a.model._count, a.model._updates, a.model._adam_t), (0, 0, 0, 0))
        self.assertFalse(a.model._m.any() or a.model._v.any())
        np.testing.assert_array_equal(a.model._target_theta, a.model._theta)
        self.assertEqual((a.model.capacity, a.model.lr, a.model.warmup), (200_000, 1e-4, main.WARMUP))
        self.assertEqual((a.explore, a.state["epsilon"]), (.15, .15))
        origin = a.state["origin"]
        self.assertEqual((origin["source"], origin["seen"], origin["exploration"]), ("live-v3.3/auto.npz", 120, .15))
        frozen = Policy.load(self.folder / REFERENCE)
        self.assertEqual((frozen.digest, frozen.info["digest"]), (origin["digest"], old.policy().digest))
        self.match(a, 1)
        a.close()
        self.assertEqual(self.bytes(), before)

    def test_restart_never_goes_back_to_the_former_version(self):
        self.old()
        a = Session("live", self.root)
        reference = (self.folder / REFERENCE).read_bytes()
        digest = a.model.policy().digest
        self.old(seed=77)  # V3.3 went on meanwhile: V3.4 has already begun
        b = Session("live", self.root)
        self.assertEqual(b.model.policy().digest, digest)
        self.match(b, 1)
        b.model._theta += .01
        b.close()
        c = Session("live", self.root)
        for name, array in b.model._arrays(b.model._count).items():
            np.testing.assert_array_equal(array, c.model._arrays(c.model._count)[name], err_msg=name)
        self.assertGreater(c.model._seen, 0)
        self.assertAlmostEqual(c.explore, b.explore, places=6)
        self.assertEqual((self.folder / REFERENCE).read_bytes(), reference)

    def test_lost_reference_is_not_rebuilt_over_a_trained_model(self):
        self.old()
        a = Session("live", self.root)
        self.match(a, 1)
        a.close()
        (self.folder / REFERENCE).unlink()
        b = Session("live", self.root)
        self.assertEqual(b.model._seen, a.model._seen)
        self.assertFalse((self.folder / REFERENCE).exists())

    def test_starting_point_is_evaluable_at_once(self):
        self.old()
        a = Session("live", self.root, evaluate=REFERENCE, matches=1)
        digest = a.model.policy().digest
        self.assertEqual(self.match(a, 1), 0)
        a.close()
        self.assertEqual(a.evaluations[0]["digest"], digest)
        self.assertFalse((self.folder / "auto.npz").exists())
        self.assertEqual(Session("live", self.root).model.policy().digest, digest)

    def test_damaged_former_version_uses_its_backup_or_stops(self):
        self.old("auto-precedent.npz")
        (self.root / "live-v3.3/auto.npz").write_bytes(b"broken")
        a = Session("live", self.root)
        self.assertEqual(a.state["origin"]["source"], "live-v3.3/auto-precedent.npz")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "live-v3.3").mkdir()
            (Path(tmp) / "live-v3.3/auto.npz").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "illisible"):
                Session("live", Path(tmp))
            self.assertEqual([p for p in (Path(tmp) / "live-v3.4").rglob("*") if p.is_file()], [])

    def test_observation_shows_former_weights_without_writing(self):
        self.old()
        before = self.bytes()
        a = Session("live", self.root, observe=True)
        a.packet(duel(1))
        self.assertEqual((a.state["epsilon"], a.state["origin"]["source"]), (0.0, "live-v3.3/auto.npz"))
        self.assertEqual(a.snapshot()["brain"]["model"], "live-v3.3/auto.npz")
        a.close()
        self.assertEqual([p for p in self.folder.rglob("*") if p.is_file()], [])
        self.assertEqual(self.bytes(), before)
        self.assertIsNone(a.snapshot()["metrics"])

    def test_without_former_version_everything_starts_at_random(self):
        a = Session("live", self.root)
        self.assertEqual((a.state["epsilon"], a.state["origin"]["source"]), (1.0, None))
        self.old()  # a V3.3 appearing later does not replace this start
        self.assertEqual(Session("live", self.root).state["origin"]["source"], None)
        lab = Session("lab", self.root)
        self.assertTrue((self.root / "lab-v3.4").is_dir())
        self.assertEqual((lab.state["origin"], lab.snapshot()["metrics"], lab.model._seen), (None, None, 0))

    def test_league_only_plays_its_own_folder(self):
        self.old("generation-000010.npz")
        self.old()
        a = Session("live", self.root, league=True)
        self.assertEqual({r["model"] for r in a.opponents}, {REFERENCE})


class OptionTests(Base):
    """Learning options never share a memory."""

    def test_each_choice_has_its_folder(self):
        for options, name in (({}, "live-v3.4"), (dict(lr=5e-4), "live-v3.4-lr0.0005"),
                              (dict(mirror=True, approach=False, danger=False, redo=False, memory=20_000),
                               "live-v3.4-memoire20000-miroir-sans-approche-sans-danger-sans-redo")):
            a = Session("live", self.root, **options)
            self.assertEqual((a.path.name, a.snapshot()["options"]["folder"]), (name, name))
        self.assertEqual((a.model.capacity, a.model.redo), (20_000, False))

    def test_a_folder_moved_by_hand_is_refused(self):
        Session("live", self.root, danger=False).close()
        (self.root / "live-v3.4-sans-danger").rename(self.folder)
        with self.assertRaisesRegex(ValueError, "autres options"):
            Session("live", self.root)

    def test_the_rate_of_the_process_wins_over_the_file(self):
        a = Session("live", self.root)
        self.match(a, 1)
        a.model.lr = .5
        a.close()
        self.assertEqual(Session("live", self.root).model.lr, 1e-4)

    def test_rewards_follow_the_options(self):
        strikes = [packet(1, player(0, .5, cpu=False, pause=0), player(1, .8), owner=0, ball=(.55, .12), flight=(6, 0, 1, 0, 9, 1, 0, .05)),
                   packet(2, player(0, .5, cpu=False), player(1, .8), owner=0, ball=(.6, .12), flight=(0, 51, 1, 0, 9, 1, 0, 0))]
        got = []
        for options in ({}, dict(danger=False)):
            a = Session("live", self.root, **options)
            for data in strikes:
                a.packet(data)
            parts = a.rows()[0]["reward"]["parts"]
            got.append((parts["danger"], a.state["reward"], a.state["reward_events"]))
        self.assertGreater(got[0][0], 0)
        self.assertEqual(got[1][0], 0)
        self.assertAlmostEqual(got[0][1] - got[1][1], got[0][0])
        self.assertAlmostEqual(got[0][2], got[1][2])  # never in the comparable score


class MetricTests(Base):
    def test_a_match_is_summed_up_and_saved(self):
        a = Session("live", self.root)
        self.match(a, 1)
        shown = a.snapshot()["metrics"]
        json.dumps(shown, allow_nan=False)
        self.assertEqual((shown["scope"], len(shown["seats"])), ("match", 1))
        row = json.loads((self.folder / "matches.jsonl").read_text())["metrics"][0]
        self.assertEqual((row["seat"], row["role"], row["steps"]), (0, "apprenante", 2))
        self.assertAlmostEqual(row["reward"]["parts"]["ko"], 2.0)
        self.assertAlmostEqual(sum(row["reward"]["parts"].values()), row["reward"]["total"])
        self.assertIn("sums", row)
        a.packet(duel(9))
        self.assertEqual(a.snapshot()["metrics"]["seats"][0]["steps"], 0)

    def test_real_steps_are_not_multiplied_by_three_step_returns(self):
        a = Session("live", self.root)
        for seq, hp in ((1, 1), (2, .9), (3, .7), (4, .6), (5, .6)):
            a.packet(duel(seq, hp=hp))
        self.assertAlmostEqual(a.rows()[0]["reward"]["parts"]["degats_subis"], -.4, places=5)
        self.assertEqual(a.rows()[0]["steps"], 4)

    def test_guidance_reaches_the_learner_with_the_right_discount(self):
        a = Session("live", self.root)
        for seq in range(1, 5):
            a.packet(duel(seq))
        gap, g = abs(float(a.model._obs[0][6])), a.model.gamma
        self.assertGreater(gap, 0)
        self.assertEqual(g, main.GUIDE)
        # The three potentials telescope: gamma^3 Phi(last) - Phi(first), with a still ball.
        self.assertAlmostEqual(float(a.model._rewards[0]), .1 * gap * (1 - g ** 3), places=5)

    def test_guidance_is_kept_out_of_the_event_total(self):
        a = Session("live", self.root)
        for seq in range(1, 42):
            a.packet(duel(seq))
        # Standing still far from the ball: the raw total grows, nothing happened.
        self.assertGreater(a.state["reward"], 0)
        self.assertAlmostEqual(a.state["reward_events"], 0, places=9)
        row = a.rows()[0]["reward"]
        self.assertAlmostEqual(row["total"], a.state["reward"], places=9)
        self.assertAlmostEqual(row["events"], 0, places=9)
        a.packet(duel(42, cpu=4))
        self.assertAlmostEqual(a.history[-1]["events"], 2.0)
        self.assertEqual((a.state["reward"], a.state["reward_events"]), (0, 0))

    def test_seats_never_mix_even_on_a_knockout(self):
        a = Session("live", self.root, selfplay=True)
        self.four(a, board(1), board(2), board(3))
        self.assertEqual([m["steps"] for m in a.rows()], [2] * 4)
        self.assertEqual([m["seat"] for m in a.snapshot()["metrics"]["seats"]], [0, 1, 2, 3])

    def test_evaluation_is_measured_without_learning(self):
        a = Session("live", self.root, evaluate=REFERENCE, matches=2)
        self.match(a, 1)
        s = a.snapshot()
        self.assertEqual(s["metrics"]["scope"], "evaluation")
        self.assertEqual(s["evaluation"]["metrics"]["steps"], 2)
        self.match(a, 5)
        self.assertEqual(a.evaluations[0]["metrics"]["steps"], 4)
        self.assertEqual((a.model._seen, (self.folder / "auto.npz").exists()), (0, False))


class Corner(Base):
    """Duels with Ale in a corner. DT is real time between packets."""

    DT = .05
    CORNER = .05

    def setUp(self):
        super().setUp()
        self.now = 1000.0
        clock = mock.patch.object(main.time, "monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def play(self, a, first, count, x=None, **change):
        for seq in range(first, first + count):
            self.now += self.DT
            a.packet(duel(seq, x=self.CORNER if x is None else x, **change))
            if a.feedback is not None:
                a.update_four()
        return first + count

    def malus(self, a, seat=0):
        return a.rows()[seat]["reward"]["parts"].get("inactivite", 0.0)


class IdleTests(Corner):
    """Inactivity in a corner, from the packets to the replay."""

    def test_doses_and_strict_thresholds(self):
        a = Session("live", self.root)
        seq = self.play(a, 1, 21)  # the first packet only anchors: exactly 1 s
        self.assertAlmostEqual(a.idle[0].seconds, 1.0)
        self.assertEqual((self.malus(a), a.snapshot()["players"][0]["idle"]["active"]), (0, False))
        seq = self.play(a, seq, 1)
        self.assertAlmostEqual(self.malus(a), -.001)
        self.assertTrue(a.snapshot()["players"][0]["idle"]["active"])
        seq = self.play(a, seq, 39)  # exactly 3 s
        self.assertAlmostEqual(self.malus(a), -.040)
        self.play(a, seq, 10)
        self.assertAlmostEqual(self.malus(a), -.060)

    def test_learned_but_kept_out_of_the_events(self):
        a = Session("live", self.root)
        self.play(a, 1, 60)
        a.interrupt()
        a.drain()
        g, gap = a.model.gamma, .5 - self.CORNER
        still = .1 * gap * (1 - g)
        rewards = a.model._rewards[:a.model._count]
        self.assertAlmostEqual(float(rewards[0]), still * (1 + g + g * g), places=6)
        self.assertAlmostEqual(float(rewards[30]), (still - .001) * (1 + g + g * g), places=6)
        self.assertAlmostEqual(a.state["reward_events"], 0, places=9)
        row = a.rows()[0]["reward"]
        self.assertAlmostEqual(row["events"], 0, places=9)
        self.assertAlmostEqual(row["total"], a.state["reward"], places=9)
        # The network is told, the obs of the last step says how long.
        self.assertAlmostEqual(float(a.model._next_obs[a.model._count - 1][152]), 59 * self.DT / 3, places=5)

    def test_nothing_outside_a_corner_or_close_to_the_ball(self):
        a = Session("live", self.root)
        self.play(a, 1, 60, x=.2)
        self.assertEqual((self.malus(a), a.rows()[0]["idle"]["seconds"]), (0, 0))

    def test_every_break_starts_again(self):
        breaks = dict(
            lost=lambda a, seq: (setattr(self, "now", self.now + .15), seq + 3)[-1],
            pause=lambda a, seq: (a.control("pause"), a.control("resume"), seq)[-1],
            silence=lambda a, seq: (setattr(self, "now", self.now + 1), seq)[-1],
            knockout=lambda a, seq: self.play(a, seq, 1, cpu=4),
        )
        for name, cut in breaks.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                a = Session("live", Path(tmp))
                seq = cut(a, self.play(a, 1, 40))
                paid = self.malus(a)
                self.assertLess(paid, 0)
                change = dict(cpu=4) if name == "knockout" else {}
                seq = self.play(a, seq, 21, **change)
                self.assertAlmostEqual(self.malus(a), paid)
                self.play(a, seq, 1, **change)
                self.assertAlmostEqual(self.malus(a), paid - .001)

    def test_the_signal_goes_out_with_the_play(self):
        ends = dict(
            pause=lambda a, seq: a.control("pause"),
            end=lambda a, seq: a.packet(end(seq)),
            service=lambda a, seq: a.packet(packet(seq, player(0, self.CORNER, cpu=False), player(1, .8), active=0)),
            unreadable=lambda a, seq: a.exchange(b"\0" * 4 + duel(seq)[4:-1], "peer", mock.Mock(), self.now),
        )
        modes = dict(training={}, selfplay=dict(selfplay=True), evaluation=dict(evaluate=REFERENCE, matches=1))
        for mode, options in modes.items():
            for name, stop in ends.items():
                if mode == "selfplay" and name == "service":
                    continue  # a duel packet is refused there, which cuts as well
                with self.subTest(mode=mode, end=name), tempfile.TemporaryDirectory() as tmp:
                    a = Session("live", Path(tmp), **options)
                    if mode == "selfplay":
                        for seq in range(1, 41):
                            self.now += self.DT
                            self.four(a, packet(seq, *(player(i, self.CORNER, cpu=i != 0) for i in range(4))))
                    else:
                        self.play(a, 1, 40)
                    lit = a.snapshot()
                    self.assertTrue(lit["players"][0]["idle"]["active"])
                    self.assertTrue(lit["metrics"]["seats"][0]["idle"]["active"])
                    stop(a, 41)
                    s = a.snapshot()
                    for row in s["players"]:
                        self.assertIn(row["idle"], (None, dict(seconds=0.0, active=False)))
                    for row in s["metrics"]["seats"]:
                        self.assertFalse(row["idle"].get("active"))
                        self.assertFalse(row["idle"].get("current"))

    def test_the_knockout_step_pays_nothing(self):
        a = Session("live", self.root)
        seq = self.play(a, 1, 40)
        paid = self.malus(a)
        self.play(a, seq, 1, cpu=4)
        self.assertAlmostEqual(self.malus(a), paid)
        self.assertAlmostEqual(a.history[-1]["events"], 2.0)

    def test_seats_are_followed_separately(self):
        a = Session("live", self.root, selfplay=True)
        def four(seq, lives=(4, 4, 4, 4), kills=(0, 0, 0, 0)):
            self.now += self.DT
            self.four(a, packet(seq, *(player(i, x, lives=lives[i], kills=kills[i], cpu=i != 0, character=i)
                                       for i, x in enumerate((.05, .5, .95, .3)))))
        for seq in range(1, 41):
            four(seq)
        self.assertEqual([self.malus(a, i) < 0 for i in range(4)], [True, False, True, False])
        self.assertEqual([p["idle"]["active"] for p in a.snapshot()["players"]], [True, False, True, False])
        # Ale 1 loses a life to Ale 2: the count of Ale 3 goes on.
        four(41, (3, 4, 4, 4), (0, 1, 0, 0))
        self.assertAlmostEqual(a.idle[2].seconds, 40 * self.DT)
        self.assertEqual(a.idle[0].seconds, 0)

    def test_observation_and_lab_never_pay(self):
        a = Session("live", self.root, observe=True)
        self.play(a, 1, 60)
        s = a.snapshot()
        self.assertEqual((s["reward"], s["metrics"], s["players"][0]["idle"]), (0, None, None))
        self.assertGreater(s["brain"]["inputs"]["values"][152], .9)
        lab = Session("lab", self.root)
        for _ in range(5):
            lab.lab()
        self.assertEqual(lab.state["brain"]["inputs"]["values"][152:154], [0, 0])

    def test_evaluation_measures_without_learning(self):
        a = Session("live", self.root, evaluate=REFERENCE, matches=1)
        seq = self.play(a, 1, 60)
        a.packet(end(seq))
        row = a.evaluations[0]["metrics"]
        self.assertAlmostEqual(row["idle"]["longest"], 59 * self.DT, places=6)
        self.assertLessEqual(row["idle"]["seconds"], row["seconds"])
        self.assertAlmostEqual(row["idle"]["malus"], -.039)
        self.assertEqual(a.model._seen, 0)


class AttributionTests(Base):
    """Whose figures are shown, whatever happens to the displayed seat."""

    KEYS = "seat", "label", "role", "frozen", "epsilon"

    def owner(self, a):
        return tuple(a.snapshot()["brain"][k] for k in self.KEYS)

    def blanked(self, a):
        s = a.snapshot()
        self.assertEqual((s["brain"], s["q"], s["neurons"], s["action"], s["explored"]), (None, [], [], None, None))

    def test_focus_moves_with_the_play_and_comes_back(self):
        a = Session("live", self.root, selfplay=True)
        self.four(a, board(1))
        s = a.snapshot()
        self.assertEqual((s["brain"]["label"], s["brain"]["character"]), ("Ale 1", s["players"][0]["character"]))
        # Ale 1 is out: the lowest seat still playing takes over, the record stays Ale 1's.
        self.four(a, board(2, lives=(0, 4, 4, 4)), board(3, lives=(0, 4, 4, 4)))
        s = a.snapshot()
        self.assertEqual((s["brain"]["label"], s["brain"]["character"]), ("Ale 2", s["players"][1]["character"]))
        self.assertEqual((a.history[-1]["result"], a.history[-1]["events"]), ("loss", -2.0))
        # A chosen seat wins while it plays, and only the next decision changes the owner.
        a.control("view", 3)
        self.assertEqual(self.owner(a)[0], 1)
        self.four(a, board(4, lives=(0, 4, 4, 4)))
        self.assertEqual(self.owner(a)[0], 3)
        self.four(a, board(5, lives=(0, 4, 4, 0)), board(6, lives=(0, 4, 4, 0)))
        self.assertEqual((self.owner(a)[0], a.snapshot()["view_seat"]), (1, 3))
        self.four(a, board(7, active=0, lives=(0, 4, 4, 0)))
        self.assertEqual(a.snapshot()["status"], "waiting")
        self.blanked(a)

    def test_an_episode_only_counts_what_ale_1_played(self):
        a = Session("live", self.root, selfplay=True)
        self.four(a, *(board(i) for i in range(1, 6)), board(6, lives=(0, 4, 4, 4)))
        self.assertEqual((a.history[-1]["steps"], a.state["step"]), (5, 23))
        self.four(a, *(board(i, lives=(0, 4, 4, 4)) for i in range(7, 10)))
        a.packet(end(10))  # the others went on without her: no empty episode in her record
        self.assertEqual([e["result"] for e in a.history], ["loss"])
        self.assertEqual((len(a.matches), a.matches[0]["result"]), (1, "loss"))
        self.assertTrue((self.folder / "auto.npz").exists())

    def test_no_ghost_episode_after_ale_1_is_out(self):
        a = Session("live", self.root, selfplay=True)
        out = (0, 4, 4, 4), (0, 0, 1, 0)
        self.four(a, board(1), board(2, *out), board(3, *out))
        self.assertEqual(a.state["samples"], [1, 2, 1, 2])  # the others go on learning
        a.packet(end(4))
        self.assertEqual([(e["episode"], e["result"], e["events"], e["steps"]) for e in a.history],
                         [(1, "loss", -2.0, 1)])
        self.assertEqual(a.state["episode"], 2)
        self.assertEqual(len((self.folder / "selfplay/episodes.jsonl").read_text().splitlines()), 1)
        # Every experience is learned and saved at the end of the match all the same.
        self.assertEqual((a.model._seen, int(a.model._dones[:6].sum())), (6, 2))
        self.assertEqual(Policy.load(self.folder / "auto.npz").seen, 6)

    def test_frozen_league_seat_shows_its_own_exploration(self):
        a = Session("live", self.root, league=True)
        for seat, role in ((1, "apprenante"), (2, "ancienne"), (3, "meilleure")):
            a.control("view", seat)
            self.four(a, board(seat))
            brain, frozen = a.snapshot()["brain"], seat > 1
            self.assertEqual((brain["seat"], brain["role"], brain["frozen"]), (seat, role, frozen))
            self.assertGreater(a.state["epsilon"], 0)
            if frozen:
                self.assertEqual((brain["epsilon"], brain["explored"]), (0, False))
            else:
                self.assertGreater(brain["epsilon"], 0)
        self.assertEqual(a.state["samples"][2:], [0, 0])

    def test_last_decision_keeps_its_owner_when_the_play_stops(self):
        a = Session("live", self.root)
        a.packet(packet(1, player(0, .2, character=3, cpu=False), player(1, .8)))
        shown = self.owner(a), a.snapshot()["brain"]["character"]
        a.control("pause")
        self.assertEqual((a.state["status"], (self.owner(a), a.snapshot()["brain"]["character"])), ("paused", shown))
        a.control("resume")
        a.packet(packet(2, player(0, .2, character=5, cpu=False), player(1, .8), active=0))  # another cast, not served
        s = a.snapshot()
        self.assertEqual(s["status"], "waiting")
        self.assertEqual(s["brain"]["character"], shown[1])
        self.assertNotEqual(s["players"][0]["character"], shown[1])
        a.control("evaluate", dict(model=REFERENCE, matches=1))
        self.blanked(a)

    def test_observation_names_the_weights_it_shows(self):
        a = Session("live", self.root)
        a.model.save_policy(self.folder / "generation-000010.npz")
        b = Session("live", self.root, observe=True)
        b.packet(duel(1))
        self.assertEqual(self.owner(b), (0, "J1", "observatrice", True, 0))
        self.assertEqual(b.snapshot()["brain"]["model"], REFERENCE)
        b.control("load", "generation-000010.npz")
        self.blanked(b)
        b.packet(duel(2))
        self.assertEqual(b.snapshot()["brain"]["model"], "generation-000010.npz")
        a.keep()
        c = Session("live", self.root, observe=True)
        c.packet(duel(1))
        self.assertEqual(c.snapshot()["brain"]["model"], "auto.npz")


class HoleTests(Corner):
    """Holes of the link: nothing is learned across them, short ones keep the counters."""

    def test_a_short_hole_keeps_the_counters_and_cuts_the_learning(self):
        for name, hole in dict(
                lost=lambda a, seq: (setattr(self, "now", self.now + self.DT), seq + 1)[-1],
                late=lambda a, seq: (setattr(self, "now", self.now + self.DT), a.exchange(
                    duel(seq, x=self.CORNER), "peer", mock.Mock(), self.now - .0061), seq + 1)[-1],
                unreadable=lambda a, seq: (setattr(self, "now", self.now + self.DT), a.exchange(
                    duel(seq)[:-1], "peer", mock.Mock(), self.now), seq + 1)[-1]).items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                a = Session("live", Path(tmp))
                seq = hole(a, self.play(a, 1, 40))
                before, idle, paid = a.rows()[0]["seconds"], a.idle[0].seconds, self.malus(a)
                if name != "lost":  # that one is only known with the next packet
                    self.assertIsNone(a.pending)
                    self.assertFalse(a.snapshot()["players"][0]["idle"]["active"])
                self.play(a, seq, 1)
                waited = self.DT if name == "late" else 2 * self.DT  # a late packet was still seen
                self.assertAlmostEqual(a.idle[0].seconds, idle + waited, delta=.0062)
                self.assertAlmostEqual(a.rows()[0]["seconds"], before + waited, delta=.0062)
                self.assertEqual(self.malus(a), paid)  # counted, never paid over the hole
                obs = a.pending[1]
                self.assertFalse(obs[143:152].any())  # the keys are forgotten
                self.assertFalse(obs[12:18].any())  # and so are the speeds
                a.drain()
                self.assertFalse(a.model._dones[:a.model._count].any())
                link = a.snapshot()["link"]
                self.assertEqual((link["cuts"], link["bridged"]), (1, 1))
                self.play(a, seq + 1, 1)
                self.assertLess(self.malus(a), paid)

    def test_a_long_hole_or_another_situation_starts_again(self):
        def after(a, seq, wait, **change):
            self.now += wait - self.DT
            self.play(a, seq, 1, **change)
            return a.idle[0].seconds
        for wait, change in ((.151, {}), (.1, dict(x=.4)), (.1, dict(cpu=4)), (.1, dict(lives=4))):
            with self.subTest(wait=wait, **change), tempfile.TemporaryDirectory() as tmp:
                a = Session("live", Path(tmp))
                seq = self.play(a, 1, 40)
                self.assertEqual(after(a, seq + 1, wait, **change), 0)
                link = a.snapshot()["link"]
                self.assertEqual((link["holes"], link["missing"], link["bridged"]), (1, 1, 0))

    def test_every_seat_goes_on_over_a_short_hole(self):
        a = Session("live", self.root, selfplay=True)
        def four(seq):
            self.now += self.DT
            self.four(a, packet(seq, *(player(i, x, lives=4, cpu=i != 0) for i, x in enumerate((.05, .5, .95, .3))),
                                flight=(0, 51, 1, 0, 9, 0, 1, 0)))
        for seq in range(1, 41):
            four(seq)
        longest = a.rows()[0]["vertical"]["longest"]
        level, count = a.vertical.level, a.state["samples"][:]
        self.now += self.DT
        four(42)
        self.assertEqual(a.state["samples"], count)
        self.assertAlmostEqual(a.idle[2].seconds, 41 * self.DT)
        self.assertAlmostEqual(a.rows()[0]["vertical"]["longest"], longest + 2 * self.DT)
        self.assertGreaterEqual(a.vertical.level, level)

    def test_a_packet_that_waited_in_the_queue_was_never_played(self):
        a, sock = Session("live", self.root, selfplay=True), mock.Mock()
        for seq in (1, 2):
            self.now += self.DT
            a.exchange(board(seq), "peer", sock, self.now, self.now)
        sock.reset_mock()
        self.now += self.DT
        a.exchange(board(3), "peer", sock, self.now - .030, self.now)  # read at once, but 30 ms too late
        sock.sendto.assert_not_called()
        self.assertIsNone(a.pending)
        self.assertEqual(a.state["samples"], [2] * 4)  # what was played before still counts
        a.exchange(board(4), "peer", sock, self.now + .001, self.now + .001)
        self.assertEqual(a.state["samples"], [2] * 4)
        link = a.snapshot()["link"]
        self.assertEqual((link["packets"], link["answered"], link["late"], link["missing"]), (4, 3, 1, 0))
        self.assertEqual(link["wait"]["max"], 30)


class SavingTests(Base):
    """run() saves from a thread. The game and the learner never wait for the disk."""

    def test_the_game_goes_on_while_a_save_is_written(self):
        a = Session("live", self.root)
        a.background = True
        gate, write = threading.Event(), a.write
        with mock.patch.object(a, "write", side_effect=lambda **task: gate.wait(20) and write(**task)):
            a.packet(duel(1))
            a.packet(duel(2))
            a.packet(duel(3, cpu=4))  # KO: the save starts
            self.assertTrue(a.snapshot()["saving"]["active"])
            self.assertFalse((self.folder / "auto.npz").exists())
            seen = a.model._seen
            for seq in range(4, 12):
                a.packet(duel(seq, cpu=4))
            self.assertGreater(a.model._seen, seen)
            gate.set()
            a.settle()
        saved = Brain(OBS_SIZE, len(KEYS), capacity=main.MEMORY)
        saved.load(self.folder / "auto.npz")
        self.assertEqual(saved._seen, seen)  # the state of the KO, not of the writing
        self.assertEqual((a.warning, a.snapshot()["saving"]["active"]), ("", False))
        a.close()
        self.assertEqual(Session("live", self.root).model._seen, a.model._seen)

    def test_a_failure_in_the_thread_is_shown(self):
        a = Session("live", self.root)
        a.background = True
        with mock.patch.object(brain.tempfile, "mkstemp", side_effect=OSError(28, "No space left on device")):
            self.match(a, 1)
            a.settle()
        self.assertIn("Sauvegarde impossible", a.snapshot()["saving"]["error"])
        self.assertIn("Sauvegarde impossible", a.snapshot()["message"])

    def test_generations_are_compared_on_a_fixed_sample(self):
        with mock.patch.object(main, "SAMPLE_AFTER", 40), mock.patch.object(main, "SAMPLE", 30):
            a = Session("live", self.root, selfplay=True)
            self.four(a, *(board(i) for i in range(1, 20)))
            self.assertFalse(a.snapshot()["stability"]["ready"])
            a.keep(archive="autojeu-000010.npz")
            first = a.snapshot()["stability"]
            self.assertTrue(first["ready"])
            self.assertEqual((first["last"]["agreement"], first["last"]["reference"]), (None, 1))
            a.keep(archive="autojeu-000020.npz")
            self.assertEqual(a.snapshot()["stability"]["last"]["agreement"], 1)
            a.model._theta[:] = np.random.default_rng(3).normal(size=a.model._theta.size)
            a.keep(archive="autojeu-000030.npz")
            self.assertLess(a.snapshot()["stability"]["last"]["agreement"], 1)
            again = Session("live", self.root, selfplay=True)
            self.assertEqual(len(again.snapshot()["stability"]["history"]), 3)
            self.assertEqual(again.state["checkpoints"], ["auto-precedent.npz", "auto.npz", "autojeu-000010.npz",
                                                          "autojeu-000020.npz", "autojeu-000030.npz", REFERENCE])

    def test_old_rows_are_encoded_once_and_the_state_is_unchanged(self):
        a = Session("live", self.root, selfplay=True, exams=1)
        for first in (1, 10, 20):
            self.four(a, *(board(i) for i in range(first, first + 5)), end(first + 5))
        self.assertEqual(json.loads(a.encode()).keys(), a.snapshot().keys())
        expected = json.loads(json.dumps(a.snapshot()))
        got = json.loads(a.encode())
        for state in (expected, got):
            state["saving"].pop("age")
        self.assertEqual(got, expected)


class ExamTests(Base):
    """A regular match against three fixed references, which leaves no trace in the training."""

    def play(self, a, seq, **last):
        self.four(a, *(board(i) for i in range(seq, seq + 6)))
        self.four(a, board(seq + 6, **(last or dict(lives=(4, 0, 0, 0), kills=(3, 0, 0, 0)))), end(seq + 7))
        return seq + 8

    def test_measure_is_isolated(self):
        a = Session("live", self.root, selfplay=True, exams=1)
        seq = self.play(a, 1)
        self.assertIsNone(a.exam)
        a.drain()
        a.model._theta += .001  # no longer the reference
        model = a.model
        def trace():
            return (model._seen, model._count, model._updates, model.policy().digest, a.explore, a.state["step"],
                    a.state["episode"], a.state["samples"][:], a.steps, len(a.history), len(a.matches),
                    model.rng.bit_generator.state, (a.path / "selfplay/matches.jsonl").read_bytes(),
                    (a.path / "selfplay/episodes.jsonl").read_bytes())
        before = trace()
        self.four(a, *(board(i) for i in range(seq, seq + 3)))
        shown = a.snapshot()
        self.assertEqual([p["role"] for p in shown["players"]], ["evaluee"] + ["reference"] * 3)
        self.assertEqual((shown["exam"]["active"], shown["metrics"]["scope"], shown["redo"]["active"]),
                         (True, "mesure", False))
        self.assertTrue(shown["brain"]["frozen"])
        self.assertEqual(shown["brain"]["epsilon"], 0)
        self.four(a, board(seq + 3, lives=(4, 0, 0, 0), kills=(3, 0, 0, 0)), end(seq + 4))
        self.assertEqual(trace(), before)
        row = a.snapshot()["exam"]["last"]
        self.assertEqual((row["matches"], row["placement"], row["wins"], row["updates"]), (1, 1, 1, model._updates))
        self.assertEqual(row["reference"], Policy.load(self.folder / REFERENCE).digest)
        self.assertEqual(row["digest"], model.policy().digest)
        self.assertEqual(len((self.folder / "mesures.jsonl").read_text().splitlines()), 1)
        self.assertFalse((self.folder / "evaluations.jsonl").exists())
        self.four(a, *(board(i) for i in range(seq + 5, seq + 10)))  # and training goes on
        self.assertIsNone(a.exam)
        self.assertGreater(a.model._seen, before[0])

    def test_an_unfinished_measure_is_not_kept_and_is_played_again(self):
        a = Session("live", self.root, selfplay=True, exams=1)
        seq = self.play(a, 1)
        self.four(a, *(board(i) for i in range(seq, seq + 3)), end(seq + 3))  # nobody is out
        self.assertEqual((a.exams, len(a.matches)), ([], 1))
        self.four(a, board(seq + 4))
        self.assertIsNotNone(a.exam)
        self.four(a, board(seq + 5, lives=(3, 4, 4, 4), kills=(0, 1, 0, 0)), board(seq + 6))  # left, a new board
        self.assertTrue(a.exam[0].counting)
        self.assertEqual(a.exam[0].results, [])
        self.play(a, seq + 7)
        self.assertEqual(len(a.exams), 1)

    def test_nothing_changes_the_learner_during_a_measure(self):
        a = Session("live", self.root, selfplay=True, exams=1)
        seq = self.play(a, 1)
        self.four(a, board(seq))
        digest, explore = a.model.policy().digest, a.explore
        for command, value in (("load", REFERENCE), ("training", False), ("epsilon", .9), ("save", None), ("end", None),
                               ("speed", 4), ("evaluate", dict(model=REFERENCE, matches=1, label=""))):
            with self.subTest(command), self.assertRaisesRegex(ValueError, "Mesure en cours"):
                a.control(command, value)
        self.assertEqual((a.model.policy().digest, a.explore, a.state["training"]), (digest, explore, True))
        a.control("view", 2)
        self.four(a, board(seq + 1))
        self.assertEqual(a.snapshot()["brain"]["role"], "reference")
        self.play(a, seq + 2)
        self.assertEqual(len(a.exams), 1)
        a.control("epsilon", .2)  # free again

    def test_a_paused_measure_is_played_again(self):
        a = Session("live", self.root, selfplay=True, exams=1)
        seq = self.play(a, 1)
        self.four(a, board(seq))
        a.control("pause")
        self.four(a, board(seq + 1))
        a.control("resume")
        seq = self.play(a, seq + 2)
        self.assertEqual((a.exams, len(a.matches)), ([], 1))
        self.play(a, seq)
        self.assertEqual((len(a.exams), len(a.matches)), (1, 1))

    def test_matches_without_learning_do_not_count(self):
        a = Session("live", self.root, selfplay=True, exams=2)
        seq = self.play(a, 1)
        a.control("training", False)
        for _ in range(3):
            seq = self.play(a, seq)
        self.assertEqual((a.played, a.exams, len(a.matches), a.snapshot()["exam"]["next"]), (1, [], 4, 1))
        a.control("training", True)
        seq = self.play(a, seq)
        self.play(a, seq)
        self.assertEqual((a.played, len(a.exams)), (0, 1))

    def test_interval(self):
        a, active = Session("live", self.root, selfplay=True, exams=2), []
        seq = 1
        for _ in range(7):
            self.four(a, board(seq))
            active.append(bool(a.exam))
            seq = self.play(a, seq + 1)
        self.assertEqual(active, [False, False, True, False, False, True, False])
        none = Session("live", self.root, selfplay=True, exams=0)
        self.play(none, self.play(none, 1))
        self.assertIsNone(none.exam)
        self.assertEqual(none.snapshot()["exam"]["next"], None)

    def test_league_keeps_its_draw(self):
        a = Session("live", self.root, league=True, exams=1)
        seq = self.play(a, 1)
        draw, match = a.opponents, a.match
        self.play(a, seq)
        self.assertEqual(len(a.exams), 1)
        self.assertIs(a.opponents, draw)
        self.assertEqual(a.match, match)


class ReceptionTests(unittest.TestCase):
    def test_arrival_is_the_one_of_the_machine(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, \
                socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
            sock.bind(("127.0.0.1", 0))
            sock.settimeout(5)
            sock.setsockopt(socket.SOL_SOCKET, main.TIMESTAMP, 1)
            for _ in range(200):  # Linux turns the arrival times on a little after the request
                peer.sendto(b"warm", sock.getsockname())
                time.sleep(.005)
                _, _, received, read = main.receive(sock)
                if read - received > .004:
                    break
            self.assertFalse(main.waiting(sock))
            peer.sendto(b"abc", sock.getsockname())
            time.sleep(.05)
            self.assertTrue(main.waiting(sock))
            data, _, received, read = main.receive(sock)
            self.assertEqual(data, b"abc")
            self.assertTrue(.049 <= read - received < 1, read - received)


class RedoTests(Base):
    """Dormant neurons are recycled while the learner trains, and never otherwise."""

    def setUp(self):
        super().setUp()
        for name, value in (("REDO_EVERY", 2), ("REDO_TAU", 0.5)):
            patch = mock.patch.object(brain, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def session(self, **options):
        a = Session(options.pop("mode", "live"), self.root, **options)
        a.model.warmup, a.model.train_every = 4, 1
        return a

    def test_training_recycles_and_a_restart_remembers(self):
        a = self.session(selfplay=True)
        self.four(a, *(board(i) for i in range(1, 9)))
        redo = a.snapshot()["redo"]
        self.assertTrue(redo["enabled"] and redo["active"])
        self.assertGreater(redo["total"], 0)
        self.assertEqual(redo["updates"], a.model._updates)
        self.assertEqual(redo["next"], redo["last"]["update"] + 2)
        self.assertEqual([row["size"] for row in redo["last"]["layers"]], [128, 64])
        json.dumps(redo, allow_nan=False)
        a.control("pause")
        self.assertFalse(a.snapshot()["redo"]["active"])
        a.control("resume")
        a.control("training", False)
        self.assertFalse(a.snapshot()["redo"]["active"])
        a.control("training", True)
        a.close()
        self.assertEqual(Session("live", self.root).snapshot()["redo"], a.snapshot()["redo"])

    def test_league_only_recycles_the_learner(self):
        self.archive("generation-000010.npz", 5)
        a = self.session(league=True)
        frozen = [row["policy"] for row in a.opponents]
        before = [policy.digest for policy in frozen]
        self.four(a, *(board(i) for i in range(1, 9)))
        self.assertGreater(a.snapshot()["redo"]["total"], 0)
        for policy, digest in zip(frozen, before):
            again = Policy(policy.size, policy.actions, policy.hidden, policy.skip, policy._theta)
            self.assertEqual(again.digest, digest)

    def test_never_without_learning(self):
        a = self.session(selfplay=True)
        self.four(a, *(board(i) for i in range(1, 9)))
        a.close()
        for options in (dict(evaluate=REFERENCE, matches=1), dict(observe=True)):
            with self.subTest(options), mock.patch.object(Brain, "_recycle") as recycle:
                b = self.session(**options)
                self.match(b, 1)
                whole = b.snapshot()
                shown = whole["redo"]
                recycle.assert_not_called()
                if "evaluate" in options:  # this process has no learner at all
                    self.assertEqual([whole[k] for k in ("redo", "learning", "transitions", "updates")], [None] * 4)
                    continue
                self.assertFalse(shown["active"])
                self.assertEqual(shown["total"], a.model.recycling()["total"])  # still the learner's
        with mock.patch.object(Brain, "_recycle") as recycle:
            c = self.session(redo=False, selfplay=True)
            self.four(c, *(board(i) for i in range(1, 9)))
        recycle.assert_not_called()
        self.assertEqual([c.snapshot()["redo"][k] for k in ("enabled", "active", "next")], [False, False, None])
        self.assertGreater(c.model._updates, 0)  # it did train, without recycling

    def test_an_evaluation_suspends_it(self):
        a = self.session()
        self.match(a, 1)
        a.control("evaluate", dict(model=REFERENCE, matches=1, label=""))
        total = a.model.recycling()
        self.assertFalse(a.snapshot()["redo"]["active"])
        self.match(a, 10)
        self.assertEqual(a.model.recycling(), total)

    def test_the_drill_recycles_too(self):
        a = self.session(mode="lab")
        for _ in range(60):
            a.lab()
        self.assertGreater(a.snapshot()["redo"]["checks"], 0)


class CommandLineTests(Base):
    def test_exclusive_options(self):
        for options in (["live", "--league", "--selfplay"], ["live", "--evaluate", "--observe"],
                        ["lab", "--league"], ["live", "--evaluate", "missing.npz"]):
            done = subprocess.run(
                [sys.executable, "-B", main.ROOT / "main.py", *options, "--runs", self.root],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 2, done.stderr)


if __name__ == "__main__":
    unittest.main()
