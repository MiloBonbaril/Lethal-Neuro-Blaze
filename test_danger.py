import unittest
from dataclasses import replace

import arena
from arena import DANGER, Frame, Player, contact, dangerous, events, reward, score

FROZEN = 6


def pair(rival=(0.8, 0.5), dx=1.0, dy=0.0, bx=0.5, by=0.5, pause=0, phase=0, speed=10.0, ratio=0.41, **other):
    """A strike of Ale: the ball frozen by her swing, then leaving in (dx, dy)."""
    foe = Player(1, *rival, **{"team": 1, **other})
    old = Frame(Player(0, 0.45, 0.5, team=0, pause=pause), (foe,), bx, by, 0, True, FROZEN, ratio=ratio)
    new = replace(old, me=replace(old.me, pause=4), phase=phase, speed=speed, dir_x=dx, dir_y=dy,
                  bx=bx + 0.03 * dx)
    return old, new


def paid(**how):
    return reward(*pair(**how))[0]["danger"]


class PaidTests(unittest.TestCase):
    def test_once_over_a_strike(self):
        old, new = pair()
        later = replace(new, bx=0.6)
        steps = [replace(later, owner=1), old, old, new, later, later]
        got = [reward(a, b)[0]["danger"] for a, b in zip(steps, steps[1:])]
        self.assertEqual(got, [0, 0, DANGER, 0, 0])

    def test_both_sides(self):
        for side, rival in ((1.0, (0.8, 0.5)), (-1.0, (0.2, 0.5))):
            self.assertEqual(paid(rival=rival, dx=side), DANGER)
            self.assertEqual(paid(rival=rival, dx=-side), 0.0)  # behind the ball

    def test_special_and_special_flight(self):
        self.assertEqual(paid(pause=1), DANGER)
        self.assertEqual(paid(phase=17), DANGER)

    def test_below_a_contact(self):
        parts, _ = reward(*pair())
        self.assertTrue(0 < parts["danger"] < parts["contact"])

    def test_whole_freeze_between_two_decisions(self):
        old, new = pair()
        before = replace(old, phase=0, owner=1)
        charged = replace(new, me=replace(new.me, energy=0.25))
        self.assertEqual(reward(before, charged)[0]["danger"], DANGER)
        self.assertEqual(reward(before, new)[0]["danger"], 0.0)

    def test_line_starts_where_the_ball_was_struck(self):
        old, new = pair(rival=(0.6, 0.5))
        self.assertTrue(dangerous(old, replace(new, bx=0.75)))  # new position is already past

    def test_uses_the_ratio(self):
        for ratio, rival, other in ((0.41, (0.4, 0.849), 1.0), (1.0, (0.4, 0.525), 0.41)):
            how = dict(rival=rival, dx=0.8, dy=0.6, bx=0.1, by=0.3)
            self.assertEqual(paid(ratio=ratio, **how), DANGER)
            self.assertEqual(paid(ratio=other, **how), 0.0)

    def test_steep_but_aimed_strike(self):
        rival = (0.55, 0.5 + 0.05 * 0.937 / (0.35 * 0.41))
        self.assertEqual(paid(rival=rival, dx=0.35, dy=0.937), DANGER)


class UnpaidTests(unittest.TestCase):
    def test_bunt_grab_and_bounce(self):
        for pause in (2, 3, 4):
            self.assertEqual(paid(pause=pause), 0.0, pause)

    def test_vertical_strike_even_towards_a_rival(self):
        rival = (0.53, 0.5 + 0.03 * 0.96 / (0.28 * 0.41))
        self.assertEqual(paid(rival=rival, dx=0.28, dy=0.96), 0.0)

    def test_someone_elses_ball(self):
        old, new = pair()
        for a, b in ((old, replace(new, owner=1)), (replace(old, owner=1), new)):
            self.assertEqual(reward(a, b)[0]["danger"], 0.0)

    def test_ball_at_rest_with_a_leftover_direction(self):
        for speed in (0.0, -1.0):
            old, new = pair(speed=speed)
            self.assertTrue(contact(old, new))
            self.assertFalse(dangerous(old, new))
            self.assertEqual(paid(speed=speed), 0.0)

    def test_already_frozen_again(self):
        old, new = pair()
        stuck = replace(new, phase=FROZEN, bx=0.75)
        self.assertTrue(contact(old, stuck))
        self.assertEqual(reward(old, stuck)[0]["danger"], 0.0)

    def test_rival_behind_above_or_below(self):
        for rival in ((0.3, 0.5), (0.8, 0.9), (0.8, 0.14)):
            self.assertEqual(paid(rival=rival), 0.0, rival)

    def test_rival_who_cannot_be_hurt(self):
        for how in (dict(lives=0), dict(hittable=False), dict(team=0), dict(rival=(9.0, 0.5)), dict(active=False)):
            self.assertEqual(paid(**how), 0.0, how)

    def test_one_valid_rival_is_enough(self):
        old, new = pair(team=0)
        both = (old.others[0], Player(2, 0.9, 0.5, team=2))
        self.assertEqual(reward(replace(old, others=both), replace(new, others=both))[0]["danger"], DANGER)

    def test_beyond_the_first_wall(self):
        how = dict(dx=0.8, dy=0.6, bx=0.1, by=0.5)  # reaches the ceiling near x = 0.37
        self.assertEqual(paid(rival=(0.25, 0.775), **how), DANGER)
        self.assertEqual(paid(rival=(0.45, 1.14), **how), 0.0)  # straight on, past the ceiling
        self.assertEqual(paid(rival=(0.646, 0.5), **how), 0.0)  # after the bounce
        self.assertEqual(paid(rival=(1.1, 0.5), bx=0.9), 0.0)  # past the side wall

    def test_option_off(self):
        self.assertEqual(reward(*pair(), danger=False)[0]["danger"], 0.0)

    def test_terminal_steps(self):
        old, new = pair()
        for me in (replace(new.me, deaths=1), replace(new.me, kills=1)):
            parts, result = reward(old, replace(new, me=me))
            self.assertIsNotNone(result)
            self.assertEqual(parts["danger"], 0.0)

    def test_rival_overlapping_the_ball_but_behind_it(self):
        self.assertEqual(paid(rival=(0.47, 0.5), dx=1.0), 0.0)
        self.assertEqual(paid(rival=(0.53, 0.5), dx=1.0), DANGER)

    def test_ball_already_back_from_a_wall(self):
        old, new = pair(rival=(0.3, 0.5), bx=0.95)
        self.assertTrue(contact(old, replace(new, bx=0.9, dir_x=-1.0)))
        self.assertFalse(dangerous(replace(old, bx=0.85), replace(new, bx=0.9, dir_x=-1.0)))


class SeparateTests(unittest.TestCase):
    def test_score_and_events_keep_their_meaning(self):
        old, new = pair()
        parts, _ = events(old, new)
        self.assertNotIn("danger", parts)
        self.assertAlmostEqual(score(old, new)[0], 0.15)
        learned = reward(old, new)[0]
        self.assertAlmostEqual(sum(learned.values()) - learned["potentiel"], 0.15 + arena.DANGER)


if __name__ == "__main__":
    unittest.main()
