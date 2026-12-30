import math
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

import arena
import brain
from arena import PHASES, Frame, Player, Vertical, contact, potential, reward, score, strike

PARTS = {"degats_infliges", "degats_subis", "ko", "mort", "contact", "danger", "potentiel"}
VERTICAL, STRIKES, BUNTS, BRIEF = range(4)  # kinds of the recorded clips
STATE = [min(states) for states in PHASES.values()]  # one BallState per input group


def frame(phase=0, pause=4, owner=0, dx=1.0, dy=0.0, bx=0.5, by=0.5, x=0.2, others=3, **me):
    rivals = tuple(Player(i, 0.8, 0.5) for i in range(1, others + 1))
    return Frame(Player(0, x, 0.1, pause=pause, **me), rivals, bx, by, owner, True, phase, dir_x=dx, dir_y=dy)


FLY, STRUCK = frame(), frame(phase=6, pause=0)


class ContactTests(unittest.TestCase):
    def test_pays_once_when_the_ball_leaves(self):
        steps = [frame(owner=2), STRUCK, STRUCK, FLY, FLY]
        self.assertEqual([contact(a, b) for a, b in zip(steps, steps[1:])], [False, False, True, False])
        self.assertAlmostEqual(sum(reward(a, b)[0]["contact"] for a, b in zip(steps, steps[1:])), 0.15)

    def test_own_ball_again_pays_like_a_taken_one(self):
        for first in (frame(owner=0), frame(owner=1), frame(owner=-1)):
            self.assertFalse(contact(first, STRUCK))  # taking the ball alone is worth nothing
        self.assertTrue(contact(STRUCK, FLY))

    def test_special_counts_and_may_leave_in_a_special_flight(self):
        self.assertTrue(contact(frame(phase=6, pause=1), frame(phase=17)))

    def test_direction_threshold_on_both_sides(self):
        for dx, expected in ((0.0, False), (0.29, False), (0.3, True), (-0.3, True), (-1.0, True)):
            self.assertEqual(contact(STRUCK, frame(dx=dx)), expected, dx)
            self.assertTrue(strike(STRUCK, frame(dx=dx)))  # counted, even when unpaid

    def test_bunt_grab_bounce_and_lost_ball_are_worth_nothing(self):
        for pause in (2, 3, 4):
            self.assertFalse(contact(frame(phase=6, pause=pause), FLY))
        self.assertFalse(contact(STRUCK, frame(owner=1)))
        self.assertFalse(contact(frame(phase=6, pause=0, owner=1), FLY))
        for states in ("service", "tenue", "amortie", "absente"):
            self.assertFalse(contact(STRUCK, frame(phase=min(PHASES[states]))), states)

    def test_freeze_without_exit_is_worth_nothing(self):
        self.assertFalse(contact(STRUCK, frame(phase=6)))  # same place, still held by the hit
        self.assertTrue(contact(STRUCK, frame(phase=6, bx=0.52)))  # already on a wall or a victim

    def test_freeze_between_two_decisions_is_known_by_its_energy(self):
        before = frame(owner=1, energy=0.5)
        self.assertTrue(contact(before, frame(energy=0.75)))
        self.assertTrue(contact(frame(energy=0.5), frame(energy=0.75)))  # her own ball again
        self.assertFalse(strike(before, frame(energy=0.5)))  # known limit: nothing proves it
        self.assertFalse(strike(before, frame(owner=1, energy=0.75)))
        self.assertFalse(strike(before, frame(phase=19, energy=0.75)))
        # The energy comes when the freeze starts, so a freeze that is seen still pays once.
        steps = [before, frame(phase=6, pause=0, energy=0.75), frame(energy=0.75), frame(energy=0.75)]
        self.assertEqual(sum(strike(a, b) for a, b in zip(steps, steps[1:])), 1)


class PotentialTests(unittest.TestCase):
    def test_only_the_horizontal_gap_matters(self):
        self.assertAlmostEqual(potential(frame(x=0.2, bx=0.5)), -0.03)
        self.assertEqual(potential(frame(by=0.0)), potential(frame(by=1.0)))
        self.assertAlmostEqual(potential(frame(x=0.8, bx=0.5)), -0.03)

    def test_bounces_keep_it_and_dead_balls_cancel_it(self):
        self.assertEqual(potential(frame(phase=6)), potential(FLY))
        self.assertEqual(potential(replace(FLY, active=False)), 0.0)
        for phase in PHASES["absente"]:
            self.assertEqual(potential(frame(phase=phase)), 0.0)
        for phase in PHASES["service"]:  # playable() is true for both
            self.assertEqual(potential(replace(frame(phase=phase), hittable=False)), 0.0)
            self.assertEqual(potential(frame(phase=phase)), potential(FLY))
        self.assertEqual(potential(replace(FLY, bx=5.0)), 0.0)
        self.assertEqual(potential(replace(FLY, me=replace(FLY.me, x=9.0))), 0.0)

    def test_formula_and_end_of_life(self):
        near, far = frame(x=0.4), frame(x=0.1)
        parts, result = reward(far, near)
        self.assertIsNone(result)
        self.assertAlmostEqual(parts["potentiel"], 0.99 * -0.01 + 0.04)
        parts, result = reward(far, replace(near, me=replace(near.me, deaths=1)))
        self.assertEqual((result, parts["mort"]), ("loss", -2.0))
        self.assertAlmostEqual(parts["potentiel"], 0.04)

    def test_discounted_sum_only_depends_on_the_ends(self):
        self.assertEqual(arena.GAMMA, brain.GAMMA)
        rng = np.random.default_rng(0)
        steps = [frame(x=x, bx=b) for x, b in rng.uniform(0, 1, (200, 2))]
        total = sum(arena.GAMMA**t * reward(a, b)[0]["potentiel"] for t, (a, b) in enumerate(zip(steps, steps[1:])))
        self.assertAlmostEqual(total, arena.GAMMA**199 * potential(steps[-1]) - potential(steps[0]))


class ApproachTests(unittest.TestCase):
    """The stronger pull of V3.4, only on a ball that has bounced vertically for a while."""

    GRID = [(x, bx) for x in np.linspace(0, 1, 41) for bx in np.linspace(0, 1, 41)]

    def test_never_positive_and_bounded(self):
        lowest = 0.0
        for x, bx in self.GRID:
            for vertical in (0.0, 0.5, 0.75, 1.0):
                value = potential(replace(frame(x=x, bx=bx), vertical=vertical))
                self.assertTrue(-0.2 <= value <= 0.0, (x, bx, vertical, value))
                lowest = min(lowest, value)
        self.assertAlmostEqual(lowest, -0.19)

    def test_v33_potential_unless_vertical_and_beyond_reach(self):
        for x, bx in self.GRID:
            f, old = replace(frame(x=x, bx=bx), vertical=1.0), -0.1 * abs(bx - x)
            for vertical in (0.0, 0.3, 0.5):
                self.assertEqual(potential(replace(f, vertical=vertical)), old)
            self.assertEqual(potential(f, approach=False), old)
            if abs(bx - x) <= arena.REACH_FRONT:
                self.assertEqual(potential(f), old)
            elif abs(bx - x) > arena.REACH_FRONT + 1e-9:
                self.assertLess(potential(f), old)

    def test_formula_grows_with_the_level(self):
        f = frame(x=0.1, bx=0.6)
        for vertical, expected in ((0.5, -0.05), (0.75, -0.07), (1.0, -0.09)):
            self.assertAlmostEqual(potential(replace(f, vertical=vertical)), expected)
        for dead in (replace(f, active=False), replace(f, hittable=False), replace(f, phase=26)):
            self.assertEqual(potential(replace(dead, vertical=1.0)), 0.0)

    def test_reward_option(self):
        a, b = replace(frame(x=0.1, bx=0.6), vertical=1.0), replace(frame(x=0.2, bx=0.6), vertical=1.0)
        self.assertAlmostEqual(reward(a, b)[0]["potentiel"], 0.99 * -0.07 + 0.09)
        self.assertAlmostEqual(reward(a, b, approach=False)[0]["potentiel"], 0.99 * -0.04 + 0.05)

    def test_no_spike_when_a_vertical_ball_freezes(self):
        flying = replace(frame(x=0.05, bx=0.95), vertical=1.0)
        frozen = replace(flying, phase=6)
        for a, b in ((flying, frozen), (frozen, frozen), (frozen, flying)):
            step = reward(a, b)[0]["potentiel"]
            self.assertAlmostEqual(step, (arena.GAMMA - 1) * potential(a))
            self.assertLess(abs(step), 0.002)

    def test_discounted_sum_only_depends_on_the_ends(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            steps = [replace(frame(x=rng.uniform(), bx=rng.uniform(), phase=int(rng.choice([0, 0, 6, 26]))),
                             vertical=float(rng.uniform()), hittable=bool(rng.uniform() < 0.9))
                     for _ in range(120)]
            total = self.discounted(steps)
            self.assertAlmostEqual(total, arena.GAMMA**119 * potential(steps[-1]) - potential(steps[0]))

    def discounted(self, steps):
        return sum(arena.GAMMA**t * reward(a, b)[0]["potentiel"] for t, (a, b) in enumerate(zip(steps, steps[1:])))

    def test_waiting_or_leaving_and_coming_back_gains_nothing_once_discounted(self):
        def at(x):
            return replace(frame(x=x, bx=0.9), vertical=1.0)

        near, far = 0.5, 0.05
        stay = [at(near)] * 41
        away = [at(x) for x in np.concatenate((np.linspace(near, far, 21), np.linspace(far, near, 21)[1:]))]
        self.assertEqual((len(away), away[0], away[-1]), (41, stay[0], stay[-1]))
        self.assertAlmostEqual(self.discounted(away), self.discounted(stay))


class PartsTests(unittest.TestCase):
    def test_parts_are_complete_and_events_match_score(self):
        dead = replace(FLY, me=replace(FLY.me, lives=0))
        killer = replace(FLY, me=replace(FLY.me, kills=1))
        hurt = replace(FLY, me=replace(FLY.me, hp=0.5), others=(replace(FLY.others[0], hp=0.75), *FLY.others[1:]))
        for new, events in ((FLY, 0.0), (dead, -2.0), (killer, 2.0), (hurt, -0.25)):
            parts, result = reward(FLY, new)
            self.assertEqual(set(parts), PARTS)
            self.assertTrue(all(math.isfinite(v) for v in parts.values()))
            self.assertEqual(parts["danger"], 0.0)
            self.assertAlmostEqual(sum(parts.values()) - parts["potentiel"], events)
            total, outcome = score(FLY, new)
            self.assertAlmostEqual(total, events)
            self.assertEqual(outcome, result)

    def test_ball_speed_never_pays(self):
        for old in (FLY, STRUCK):
            self.assertEqual(reward(old, FLY), reward(old, replace(FLY, speed=900.0)))


class RealTests(unittest.TestCase):
    """Decisions recorded in league and self-play, cut into clips of consecutive ones."""

    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).with_name("test_reward.npz"), allow_pickle=False) as data:
            rows, clip, cls.kind = data["rows"].tolist(), data["clip"], data["kind"]
        cls.clips = [[] for _ in cls.kind]
        for where, (x, y, bx, by, own, phase, pause, dx, dy, energy) in zip(clip, rows):
            cls.clips[where].append(Frame(
                Player(0, x, y, pause=int(pause), energy=energy), (Player(1, 0.5, 0.5),), bx, by, 0 if own else 1, True,
                STATE[int(phase)], dir_x=dx, dir_y=dy))

    def paid(self, clip):
        return [(a, b) for a, b in zip(clip, clip[1:]) if contact(a, b)]

    def clips_of(self, kind):
        return [c for c, k in zip(self.clips, self.kind) if k == kind]

    def test_a_minute_of_vertical_bounces_pays_no_strike_and_no_spike(self):
        (clip,) = self.clips_of(VERTICAL)
        self.assertEqual((len(clip), sum(f.phase == 6 for f in clip)), (1168, 85))
        self.assertEqual(self.paid(clip), [])
        self.assertFalse(any(strike(a, b) for a, b in zip(clip, clip[1:])))
        steps = [reward(a, b)[0]["potentiel"] for a, b in zip(clip, clip[1:])]
        self.assertLess(max(map(abs, steps)), 0.004)

    def test_strikes_pay_at_most_once_and_never_straight_up(self):
        clips = self.clips_of(STRIKES)
        paid = [p for clip in clips for p in self.paid(clip)]
        self.assertGreaterEqual(len(paid), 50)
        self.assertGreater(sum(strike(a, b) for clip in clips for a, b in zip(clip, clip[1:])), len(paid))
        self.assertTrue(all(abs(b.dir_x) >= 0.3 and a.me.pause in (0, 1) for a, b in paid))
        self.assertGreaterEqual(sum(clip[0].owner == 0 for clip in clips if self.paid(clip)), 20)

    def test_a_real_strike_without_any_frozen_frame_is_seen(self):
        (clip,) = self.clips_of(BRIEF)
        self.assertTrue(all(f.phase != 6 for f in clip))
        self.assertEqual(len(self.paid(clip)), 1)

    def test_vertical_pull_builds_up_on_real_bounces_without_spike(self):
        (clip,) = self.clips_of(VERTICAL)
        tracker = Vertical()  # the recorded rows carry no speed
        seen = [tracker.step(replace(f, speed=10.0), 0.05) for f in clip]
        self.assertEqual(max(f.vertical for f in seen), 1.0)
        steps = [reward(a, b)[0]["potentiel"] for a, b in zip(seen, seen[1:])]
        held = [s for s, a, b in zip(steps, seen, seen[1:]) if b.vertical >= a.vertical]
        self.assertLess(max(map(abs, held)), 0.01)
        # The clip ends on a bunt: the fade gives the pull back over several steps, 0.018 at most.
        self.assertLess(max(map(abs, steps)), 0.02)

    def test_bunts_never_pay(self):
        clips = self.clips_of(BUNTS)
        self.assertGreater(len(clips), 10)
        for clip in clips:
            self.assertTrue(all(a.me.pause != 2 for a, _ in self.paid(clip)))


if __name__ == "__main__":
    unittest.main()
