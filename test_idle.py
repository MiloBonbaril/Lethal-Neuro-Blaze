import math
import unittest
from dataclasses import replace

import numpy as np

import arena
from arena import INPUTS, KEYS, OBS_SIZE, PHASES, Frame, Idle, Player

DT = 0.05  # one decision


def frame(x=0.05, bx=0.8, phase=0, hittable=True, active=True, **me):
    return Frame(Player(0, x, me.pop("y", 0.0), **me), (Player(1, 0.8, 0.5),), bx, 0.5, 1, active, phase, hittable)


def play(idle, frames, dt=DT):
    return [idle.step(f, dt) for f in frames]


def camped(seconds=2.0, **how):
    """A counter that has already run for that long."""
    idle = Idle()
    play(idle, [frame(**how)] * (round(seconds / DT) + 1))
    return idle


class MalusTests(unittest.TestCase):
    def test_rates_and_inclusive_thresholds(self):
        idle = Idle()
        costs = play(idle, [frame()] * 101)
        self.assertEqual(costs[0], 0.0)  # the anchor
        self.assertEqual(costs[1:21], [0.0] * 20)  # up to one second included
        self.assertEqual(costs[21:61], [-0.001] * 40)  # up to three seconds included
        self.assertEqual(costs[61:], [-0.002] * 40)
        self.assertAlmostEqual(idle.seconds, 5.0)

    def test_active_tells_a_paid_step(self):
        idle = Idle()
        for _ in range(80):
            self.assertEqual(idle.step(frame(), DT) < 0, idle.active)

    def test_both_corners_and_their_edge(self):
        for x, expected in ((0.0, True), (0.099, True), (0.10, False), (0.5, False), (0.90, False), (0.901, True), (1.0, True)):
            self.assertEqual(camped(x=x, bx=0.5 if x != 0.5 else 0.9).active, expected, x)

    def test_near_ball_is_fair(self):
        self.assertFalse(camped(x=0.0, bx=0.25).active)
        self.assertTrue(camped(x=0.0, bx=0.251).active)
        self.assertTrue(camped(x=1.0, bx=0.7).active)

    def test_time_is_real_and_bad_times_count_nothing(self):
        idle = Idle()
        self.assertEqual(play(idle, [frame()] * 4, 0.5), [0.0, 0.0, 0.0, -0.001])
        for dt in (0.0, -1.0, math.nan, math.inf):
            idle.step(frame(), dt)
        self.assertAlmostEqual(idle.seconds, 1.5)
        idle = Idle()
        self.assertEqual(idle.step(frame(), 10.0), 0.0)  # time before the anchor is unknown
        self.assertEqual(idle.seconds, 0.0)


class DodgeTests(unittest.TestCase):
    def test_jumps_swings_and_wall_do_not_help(self):
        tricks = [
            frame(y=0.3, ground=False), frame(state=1), frame(state=1, y=0.2, ground=False, jumps=1),
            frame(state=2, left_wall=True), frame(right=False, clock=0.4), frame(energy=0.9, full=True),
        ]
        idle = Idle()
        costs = play(idle, tricks * 12)
        self.assertAlmostEqual(idle.seconds, 71 * DT)
        self.assertEqual(sum(c < 0 for c in costs), 51)

    def test_small_wiggles_do_not_help(self):
        idle = Idle()
        play(idle, [frame(x=0.04 + 0.028 * (i % 2)) for i in range(61)])
        self.assertAlmostEqual(idle.seconds, 3.0)
        self.assertTrue(idle.active)


class RestartTests(unittest.TestCase):
    def restarted(self, idle):
        self.assertEqual((idle.seconds, idle.active), (0.0, False))
        costs = play(idle, [frame(x=idle.still[-1][1])] * 21)
        self.assertEqual(costs, [0.0] * 20 + [-0.001])  # a whole second of grace again

    def test_leaving_the_corner(self):
        idle = camped(x=0.09)
        self.assertEqual(idle.step(frame(x=0.105), DT), 0.0)
        self.assertEqual(idle.seconds, 0.0)
        self.assertEqual(play(idle, [frame(x=0.095)] * 21)[-1], -0.001)

    def test_significant_move_inside_the_corner(self):
        idle = camped(x=0.05)
        self.assertEqual(idle.step(frame(x=0.02), DT), 0.0)
        self.restarted(idle)

    def test_drift_is_measured_over_one_second(self):
        for speed, expected in ((0.029, 2.0), (0.031, None)):  # stage widths per second
            idle = Idle()
            play(idle, [frame(x=0.02 + speed * DT * i) for i in range(41)])
            if expected:
                self.assertAlmostEqual(idle.seconds, expected)
            else:
                self.assertLess(idle.seconds, 1.0)

    def test_run_before_the_stop_does_not_delay_the_count(self):
        idle = Idle()
        play(idle, [frame(x=0.5 - 0.05 * i) for i in range(10)])  # stops at 0.05
        self.assertEqual(play(idle, [frame()] * 21), [0.0] * 20 + [-0.001])
        self.assertAlmostEqual(idle.span, 0.0)

    def test_successful_strike(self):
        idle = camped()
        self.assertEqual(idle.step(frame(), DT, hit=True), 0.0)
        self.restarted(idle)
        idle = camped()
        idle.step(frame(bx=0.1), DT, hit=True)  # also while the ball is still close
        self.assertEqual(idle.seconds, 0.0)

    def test_swing_at_nothing_is_no_strike(self):
        before, after = frame(state=1), frame(state=1, clock=0.3)
        self.assertFalse(arena.strike(before, after))
        idle = camped()
        self.assertEqual(idle.step(after, DT, arena.strike(before, after)), -0.001)

    def test_span_outlives_a_restart_but_not_a_cut(self):
        idle = camped(x=0.05)
        idle.step(frame(x=0.09), DT)
        self.assertAlmostEqual(idle.span, 0.04)
        idle.step(frame(x=0.09), DT)
        self.assertAlmostEqual(idle.span, 0.04)
        idle.cut()
        self.assertEqual(idle.span, 0.0)

    def test_cut(self):
        idle = camped()
        idle.cut()
        self.assertEqual((idle.seconds, idle.span, idle.active, idle.inputs), (0.0, 0.0, False, (0.0, 0.0)))
        self.assertEqual(idle.step(frame(), DT), 0.0)
        self.assertEqual(idle.seconds, 0.0)


class HoldTests(unittest.TestCase):
    def test_excused_moments_hold_the_count(self):
        excuses = dict(stun=dict(stun=0.2), charge=dict(charging=True), near=dict(bx=0.2), frozen=dict(phase=6),
                       unserved=dict(hittable=False), inactive=dict(active=False),
                       **{f"pause {p}": dict(pause=p) for p in range(arena.PAUSES)},
                       **{f"phase {p}": dict(phase=p) for p in PHASES["service"] | PHASES["absente"]})
        for name, how in excuses.items():
            with self.subTest(name):
                idle = camped()
                self.assertEqual(play(idle, [frame(**how)] * 40), [0.0] * 40)
                self.assertFalse(idle.active)
                self.assertAlmostEqual(idle.seconds, 2.0)
                self.assertEqual(idle.step(frame(), DT), -0.001)  # goes on where it was
                self.assertAlmostEqual(idle.seconds, 2.05)

    def test_moving_during_an_excuse_still_starts_over(self):
        idle = camped()
        idle.step(frame(x=0.09, stun=0.3), DT)
        self.assertEqual(idle.seconds, 0.0)


class InputTests(unittest.TestCase):
    def test_two_inputs_at_the_end(self):
        self.assertEqual((OBS_SIZE, INPUTS[-2]), (162, ("Inactivité", 2)))
        self.assertEqual(sum(size for _, size in INPUTS[:-2]), 152)
        f = frame()
        plain, known = f.obs(None, 3), f.obs(None, 3, (0.5, 0.25))
        self.assertEqual((plain.shape, plain.dtype), ((162,), np.float32))
        np.testing.assert_array_equal(plain[:152], known[:152])
        np.testing.assert_array_equal(plain[152:154], [0, 0])
        np.testing.assert_array_equal(known[152:154], [0.5, 0.25])
        np.testing.assert_array_equal(plain[154:], known[154:])

    def test_scales_and_limits(self):
        self.assertAlmostEqual(camped(1.5).inputs[0], 0.5)
        self.assertEqual(camped(9).inputs, (1.0, 0.0))
        idle = Idle()
        play(idle, [frame(x=0.40), frame(x=0.45)])
        self.assertAlmostEqual(idle.span, 0.05)
        self.assertAlmostEqual(idle.inputs[1], 0.5)
        idle.step(frame(x=0.9), DT)
        self.assertEqual(idle.inputs[1], 1.0)

    def test_span_covers_the_last_second_only(self):
        idle = Idle()
        play(idle, [frame(x=0.4)] + [frame(x=0.5)] * 20)
        self.assertAlmostEqual(idle.span, 0.1)  # the first place is exactly one second old
        idle.step(frame(x=0.5), DT)
        self.assertEqual(idle.span, 0.0)


class RewardTests(unittest.TestCase):
    def test_reward_itself_ignores_idleness(self):
        parts, _ = arena.reward(frame(), frame())
        self.assertNotIn("inactivite", parts)

    def test_every_key_is_worth_the_same(self):
        self.assertEqual(len(KEYS), 20)  # no action was added
        base = camped()
        for state in range(arena.STATES):
            f = frame()
            idle = camped()
            idle.step(replace(f, me=replace(f.me, state=state)), DT)
            self.assertAlmostEqual(idle.seconds, base.seconds + DT)


if __name__ == "__main__":
    unittest.main()
