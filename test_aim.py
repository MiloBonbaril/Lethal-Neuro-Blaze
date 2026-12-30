import math
import struct
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

import arena
from arena import INPUTS, OBS_SIZE, PHASES, Frame, Player, Vertical, decode

AHEAD, CLOSE, ABOVE, GAP, REACH, CLOSING, TARGET, LEVEL = range(154, 162)
DT = 0.05  # one decision


def frame(x=0.5, y=0.3, bx=0.56, by=0.3, right=True, target=0.8, phase=0, hittable=True, active=True,
          speed=10.0, dx=0.0, dy=1.0, **more):
    me = Player(0, x, y, right=right, team=0)
    return Frame(me, (Player(1, target, 0.3, team=1),), bx, by, 0, active, phase, hittable, speed, dx, dy, **more)


class BlockTests(unittest.TestCase):
    def test_eight_inputs_at_the_end(self):
        self.assertEqual((OBS_SIZE, INPUTS[-1]), (162, ("Balle selon le regard", 8)))
        self.assertEqual(sum(size for _, size in INPUTS[:-1]), 154)

    def test_older_inputs_are_those_of_a_frame_without_the_block(self):
        rng = np.random.default_rng(2)
        for _ in range(200):
            f, old = (frame(*rng.uniform(0, 1, 4), bool(rng.integers(2)), rng.uniform(), int(rng.integers(29)))
                      for _ in range(2))
            action, idle = int(rng.integers(20)), tuple(rng.uniform(0, 1, 2))
            full = f.obs(old, action, idle)
            with mock.patch.object(Frame, "aim", lambda *a: []):
                short = f.obs(old, action, idle)
            self.assertEqual(short.shape, (154,))
            np.testing.assert_array_equal(full[:154], short)
            other = replace(f, ratio=1.7, vertical=0.9)
            np.testing.assert_array_equal(other.obs(old, action, idle)[:154], short)

    def test_ahead_and_behind_for_both_facings(self):
        for right, bx, expected in ((True, 0.56, 0.06), (True, 0.44, -0.06), (False, 0.56, -0.06), (False, 0.44, 0.06)):
            obs = frame(bx=bx, right=right, target=0.9).obs(None, None)
            self.assertAlmostEqual(obs[AHEAD], expected, places=6)
            self.assertAlmostEqual(obs[CLOSE], expected * 10, places=6)
            self.assertAlmostEqual(obs[TARGET], 0.4 if right else -0.4, places=6)

    def test_height_distance_and_level(self):
        obs = frame(y=0.3, by=0.45, bx=0.8, ratio=0.5, vertical=0.7).obs(None, None)
        self.assertAlmostEqual(obs[ABOVE], 0.5, places=6)
        self.assertAlmostEqual(obs[GAP], math.hypot(0.3, 0.075), places=6)
        self.assertAlmostEqual(obs[LEVEL], 0.7, places=6)

    def test_reach_box_edges(self):
        for ahead, above, expected in (
                (0.0999, 0, 1), (0.1001, 0, 0), (-0.0299, 0, 1), (-0.0301, 0, 0),
                (0.05, 0.2799, 1), (0.05, 0.2801, 0), (0.05, -0.2799, 1), (0.05, -0.2801, 0)):
            for right in (True, False):
                bx = 0.5 + ahead if right else 0.5 - ahead
                obs = frame(y=0.5, bx=bx, by=0.5 + above, right=right).obs(None, None)
                self.assertEqual(obs[REACH], expected, (ahead, above, right))
        self.assertTrue(arena.reachable(-0.03, 0.28) and arena.reachable(0.10, -0.28))

    def test_nothing_is_in_reach_out_of_play(self):
        self.assertEqual(frame(phase=6, hittable=False).obs(None, None)[REACH], 1)  # frozen is in play
        for dead in (frame(hittable=False), frame(active=False), frame(phase=26)):
            self.assertEqual(dead.obs(None, None)[REACH], 0)

    def test_approach_speed_sign(self):
        old = frame(bx=0.7)
        self.assertGreater(frame(bx=0.65).obs(old, None)[CLOSING], 0)  # the ball comes
        self.assertGreater(frame(x=0.55, bx=0.7).obs(old, None)[CLOSING], 0)  # Ale goes
        self.assertLess(frame(bx=0.75).obs(old, None)[CLOSING], 0)
        self.assertAlmostEqual(frame(bx=0.65).obs(old, None)[CLOSING], 0.5, places=6)
        self.assertEqual(old.obs(None, None)[CLOSING], 0)

    def test_everything_is_finite_and_bounded(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            f, old = (frame(*rng.uniform(-0.19, 1.19, 4), bool(rng.integers(2)), rng.uniform(-0.19, 1.19),
                            int(rng.integers(29)), speed=float(rng.uniform(0, 900)),
                            ratio=float(rng.uniform(0.1, 3)), vertical=float(rng.uniform()))
                      for _ in range(2))
            for obs in (f.obs(old, int(rng.integers(20))), f.obs(None, None),
                        replace(f, bx=50.0, by=-50.0).obs(old, None)):
                self.assertEqual(obs.shape, (OBS_SIZE,))
                self.assertTrue(np.isfinite(obs).all() and (np.abs(obs) <= 1).all())


class RatioTests(unittest.TestCase):
    def test_decode_gives_height_over_width(self):
        def player(index, x):
            return struct.pack("<4B6f", index, 0, index, 1, x, 0.0, 1.0, 4, 0, 0) + struct.pack("<4B4f", *[0] * 8)

        for left, bottom, right, top, expected in ((-8, -2, 8, 4, 0.375), (0, 0, 100, 41, 0.41), (0, 0, 2, 4, 2.0)):
            head = struct.pack("<i4B8f", 1, arena.VERSION, 0, 0, 2, left, bottom, right, top, 0, 0, 0, 1)
            packet = head + struct.pack("<4B4f", 0, 51, 1, 0, 0, 0, 0, 0) + player(0, 0) + player(1, 1)
            self.assertAlmostEqual(decode(packet).ratio, expected)


def started():
    """A tracker past its first frame, which only sets the clock."""
    tracker = Vertical()
    tracker.step(frame(), 60.0)
    return tracker


class VerticalTests(unittest.TestCase):
    def run_for(self, tracker, seconds, dt=DT, **how):
        for _ in range(round(seconds / dt)):
            seen = tracker.step(frame(**how), dt)
        self.assertEqual(seen.vertical, tracker.level)
        return tracker.level

    def full(self):
        tracker = started()
        self.run_for(tracker, 2.5)
        self.assertEqual(tracker.level, 1.0)
        return tracker

    def test_rises_over_two_seconds_of_real_time(self):
        for dt in (0.05, 0.1, 0.5):
            tracker = started()
            self.assertAlmostEqual(self.run_for(tracker, 1.0, dt), 0.5)
            self.assertAlmostEqual(self.run_for(tracker, 1.0, dt), 1.0)

    def test_returns_a_copy_with_its_own_level(self):
        given = frame(vertical=0.9)
        seen = started().step(given, DT)
        self.assertAlmostEqual(seen.vertical, 0.025)
        self.assertEqual((given.vertical, replace(seen, vertical=0.9)), (0.9, given))

    def test_freeze_holds(self):
        tracker = started()
        level = self.run_for(tracker, 1.0)
        for how in (dict(phase=6), dict(phase=6, hittable=False, dx=1.0, dy=0.0), dict(phase=6, speed=0.0)):
            self.assertEqual(self.run_for(tracker, 3.0, **how), level)

    def test_other_flights_fade_in_half_a_second(self):
        for how in (dict(dx=1.0, dy=0.0), dict(dx=-0.3), dict(speed=0.0), dict(phase=1), dict(phase=19)):
            tracker = self.full()
            self.assertAlmostEqual(self.run_for(tracker, 0.25, **how), 0.5, msg=how)
            self.assertAlmostEqual(self.run_for(tracker, 0.25, **how), 0.0, msg=how)
            self.assertEqual(self.run_for(tracker, 1.0, **how), 0.0)

    def test_what_counts_as_vertical(self):
        for how in (dict(dx=0.299), dict(dx=-0.299, dy=-1.0), dict(phase=17)):
            self.assertAlmostEqual(self.run_for(started(), 1.0, **how), 0.5, msg=how)

    def test_zero_when_out_of_play_or_absent(self):
        dead = [dict(active=False), dict(hittable=False), dict(active=False, phase=6),
                *(dict(phase=p) for p in PHASES["absente"])]
        for how in dead:
            seen = self.full().step(frame(**how), DT)
            self.assertEqual(seen.vertical, 0.0, how)

    def test_bad_times_change_nothing(self):
        tracker = started()
        level = self.run_for(tracker, 1.0)
        for dt in (math.nan, math.inf, -math.inf, -1.0, 0.0):
            for how in (dict(), dict(dx=1.0, dy=0.0)):
                self.assertEqual(tracker.step(frame(**how), dt).vertical, level, dt)
        self.assertEqual(tracker.step(frame(), 100.0).vertical, 1.0)

    def test_cut(self):
        tracker = self.full()
        tracker.cut()
        self.assertEqual(tracker.level, 0.0)
        self.assertEqual(tracker.step(frame(), 60.0).vertical, 0.0)  # the silence before is not play
        self.assertAlmostEqual(tracker.step(frame(), DT).vertical, 0.025)


if __name__ == "__main__":
    unittest.main()
