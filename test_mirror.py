import unittest
from dataclasses import replace

import numpy as np

import arena
from arena import KEYS, MIRROR_ACTIONS, OBS_SIZE, PHASES, Frame, Player, mirror, reward

NAMES = list(KEYS)
SPECIAL = [107, 116, 134, 136]  # her state, her hit pause, ball held, ball under a special
PLACES = [0, 2, 4]  # x of Ale, of her target and of the ball
ROWS = 3000


def flip_player(p):
    return replace(p, x=1 - p.x, right=not p.right, left_wall=p.right_wall, right_wall=p.left_wall)


def flip(f):
    """The same moment on a stage seen in a looking glass."""
    return replace(f, me=flip_player(f.me), others=tuple(map(flip_player, f.others)), bx=1 - f.bx, dir_x=-f.dir_x)


def flip_action(a):
    return None if a is None else int(MIRROR_ACTIONS[a])


def chance(rng, p=0.5):
    return bool(rng.random() < p)


def random_player(rng, index):
    return Player(
        index, rng.uniform(0.02, 0.98), rng.uniform(0.02, 0.98), rng.random(),
        0 if chance(rng, 0.1) else int(rng.integers(1, 5)), character=int(rng.integers(-1, 12)),
        team=index, cpu=chance(rng), state=int(rng.integers(arena.STATES)), pause=int(rng.integers(5)),
        ground=chance(rng), left_wall=chance(rng), right_wall=chance(rng), right=chance(rng),
        hittable=chance(rng, 0.8), full=chance(rng), charging=chance(rng), jumps=int(rng.integers(3)),
        energy=rng.random(), charge=rng.random(), clock=rng.random(), stun=rng.random() * chance(rng))


def random_frame(rng):
    count = int(rng.integers(1, 4))
    group = list(PHASES.values())[rng.integers(len(PHASES))]
    angle = rng.uniform(0, 2 * np.pi)
    return Frame(
        replace(random_player(rng, 0), lives=int(rng.integers(1, 5))),
        tuple(random_player(rng, i + 1) for i in range(count)),
        rng.uniform(0.02, 0.98), rng.uniform(0.02, 0.98), int(rng.integers(-1, count + 1)), chance(rng, 0.9),
        int(rng.choice(sorted(group))), chance(rng, 0.8), rng.uniform(0, 100), float(np.cos(angle)),
        float(np.sin(angle)), rng.random() * chance(rng), rng.uniform(0.3, 0.6), rng.random())


def nearby(rng, f):
    """The decision before: small moves, so velocities stay inside [-1, 1]."""
    def moved(p):
        return replace(p, x=p.x + rng.uniform(-0.05, 0.05), y=p.y + rng.uniform(-0.05, 0.05))

    return replace(f, me=moved(f.me), others=tuple(map(moved, f.others)),
                   bx=f.bx + rng.uniform(-0.05, 0.05), by=f.by + rng.uniform(-0.05, 0.05))


def samples():
    rng = np.random.default_rng(34)
    for _ in range(ROWS):
        f = random_frame(rng)
        old = nearby(rng, f) if chance(rng) else random_frame(rng)
        action = None if chance(rng, 0.05) else int(rng.integers(len(NAMES)))
        yield f, old, action, tuple(rng.random(2))


class ActionTests(unittest.TestCase):
    def test_involution_exchanging_left_and_right_only(self):
        def swapped(name):
            return name.translate(str.maketrans("←→", "→←")) if "←" in name or "→" in name else \
                {"Gauche": "Droite", "Droite": "Gauche"}.get(name, name)

        self.assertEqual(sorted(MIRROR_ACTIONS), list(range(20)))
        np.testing.assert_array_equal(MIRROR_ACTIONS[MIRROR_ACTIONS], np.arange(20))
        self.assertEqual([NAMES[a] for a in MIRROR_ACTIONS], [swapped(n) for n in NAMES])
        self.assertEqual(sum(a != i for i, a in enumerate(MIRROR_ACTIONS)), 10)


class PhysicalTests(unittest.TestCase):
    """mirror() against the observation of a stage really turned around."""

    @classmethod
    def setUpClass(cls):
        frames = list(samples())
        pairs = [(f.obs(old, a, idle), flip(f).obs(flip(old), flip_action(a), idle))
                 for f, old, a, idle in frames]
        plain, turned = map(np.stack, zip(*pairs))
        valid = mirror(plain)[1]
        cls.special = np.array([f.me.state == 2 or f.me.pause == 1 or f.phase in PHASES["spéciale"] | PHASES["tenue"]
                                for f, *_ in frames])
        cls.valid = valid
        cls.plain, cls.turned = plain[valid], turned[valid]

    def test_batch_matches(self):
        self.assertGreater(len(self.plain), ROWS // 3)
        got, valid = mirror(self.plain)
        self.assertEqual((got.dtype, got.shape, valid.shape), (np.float32, self.plain.shape, (len(self.plain),)))
        self.assertTrue(valid.all())
        wrong = np.flatnonzero(np.abs(got - self.turned).max(axis=0) > 1e-6)
        self.assertEqual(wrong.tolist(), [], "inputs that differ from the turned stage")

    def test_only_specials_are_refused_inside_the_stage(self):
        np.testing.assert_array_equal(self.valid, ~self.special)

    def test_single_vector_matches(self):
        for plain, turned in zip(self.plain[:200], self.turned[:200]):
            got, valid = mirror(plain)
            self.assertEqual((got.shape, valid.shape, bool(valid)), ((OBS_SIZE,), (), True))
            np.testing.assert_allclose(got, turned, rtol=0, atol=1e-6)

    def test_every_input_is_exercised(self):
        """Without this a forgotten sign or swap could hide behind a value that never moves."""
        silent = np.flatnonzero((np.abs(self.plain) < 0.01).all(axis=0))
        self.assertEqual(silent.tolist(), SPECIAL)  # always refused, see above
        # What a turned stage changes, measured on the frames and not read from mirror().
        changed = np.flatnonzero((np.abs(self.turned - self.plain) > 0.01).any(axis=0))
        slots = [39 + 22 * k + j for k in range(3) for j in (1, 3)]
        self.assertEqual(changed.tolist(), sorted([0, 2, 4, 6, 10, 12, 14, 16, *slots, 120, 121, 122, 140, 143, 144]))

    def test_involution(self):
        back, valid = mirror(mirror(self.plain)[0])
        self.assertTrue(valid.all())
        np.testing.assert_allclose(back, self.plain, rtol=0, atol=1e-6)


class RewardMirrorTests(unittest.TestCase):
    def test_every_part_is_the_same(self):
        rng = np.random.default_rng(35)
        seen = set()
        for i in range(ROWS):
            old = random_frame(rng)
            new = nearby(rng, old)
            if i % 2:  # a strike of Ale, so that contact and danger happen
                old = replace(old, phase=6, owner=0, me=replace(old.me, pause=int(rng.integers(2))))
                target = old.others[0]
                dx, dy = (target.x - old.bx) / old.ratio, target.y - old.by
                size = float(np.hypot(dx, dy))
                new = replace(old, phase=0, speed=10.0, dir_x=dx / size, dir_y=dy / size,
                              me=replace(old.me, pause=4))
            if i % 7 == 0:  # someone gets hurt, or dies
                new = replace(new, me=replace(new.me, hp=old.me.hp * rng.random(), deaths=int(chance(rng, 0.2))),
                              others=tuple(replace(p, hp=p.hp * rng.random()) for p in new.others))
            if i % 11 == 0:
                new = replace(new, me=replace(new.me, kills=1))
            parts, result = reward(old, new)
            other, outcome = reward(flip(old), flip(new))
            self.assertEqual((outcome, set(other)), (result, set(parts)))
            for name, value in parts.items():
                self.assertAlmostEqual(other[name], value, msg=(i, name))
                if value:
                    seen.add(name)
        self.assertEqual(seen, set(parts))


class EdgeTests(unittest.TestCase):
    ACCEPTED = [6e-8, 1e-3, 0.5, 0.999999, 1 - 6e-8]
    REFUSED = [0.0, -0.0, 1e-9, 2.9e-8, 1.0, -1e-7, -0.05, -1.0, 1.0000002, 1.05]

    def setUp(self):
        f, old, action, idle = next(samples())
        f = replace(f, me=replace(f.me, x=0.3, state=0, pause=4), phase=0, bx=0.6, others=(replace(f.others[0], x=0.7, lives=1),))
        self.row = f.obs(old, action, idle)
        self.assertTrue(mirror(self.row)[1])

    def rows(self, values):
        out = []
        for place in PLACES:
            for value in values:
                row = self.row.copy()
                row[place] = value
                out.append(row)
        return np.stack(out)

    def test_refused_positions_come_back_unchanged(self):
        rows = self.rows(self.REFUSED)
        got, valid = mirror(rows)
        self.assertEqual(valid.tolist(), [False] * len(rows))
        np.testing.assert_array_equal(got, rows)
        for row in rows:
            one, ok = mirror(row)
            self.assertFalse(ok)
            np.testing.assert_array_equal(one, row)

    def test_accepted_positions_can_be_mirrored_back(self):
        rows = self.rows(self.ACCEPTED)
        got, valid = mirror(rows)
        self.assertEqual(valid.tolist(), [True] * len(rows))
        back, again = mirror(got)
        self.assertEqual(again.tolist(), [True] * len(rows))
        np.testing.assert_allclose(back, rows, rtol=0, atol=1e-6)

    def test_positions_at_and_beyond_the_edges_from_frames(self):
        for x, expected in ((0.0, False), (1.0, False), (1.1, False), (-0.1, False), (0.999999, True), (1e-3, True)):
            for f in (replace(flat(), me=Player(0, x, 0.5)), replace(flat(), bx=x),
                      replace(flat(), others=(Player(1, x, 0.5),))):
                self.assertEqual(bool(mirror(f.obs(None, None))[1]), expected, x)

    def test_mixed_batch_and_input_left_alone(self):
        rows = np.concatenate((self.rows(self.ACCEPTED), self.rows(self.REFUSED)))
        rows = rows[np.random.default_rng(36).permutation(len(rows))]
        kept = rows.copy()
        rows.flags.writeable = False
        got, valid = mirror(rows)
        np.testing.assert_array_equal(rows, kept)
        self.assertEqual(int(valid.sum()), len(PLACES) * len(self.ACCEPTED))
        for row, turned, ok in zip(rows, got, valid):
            alone, single = mirror(row)
            self.assertEqual(bool(single), bool(ok))
            np.testing.assert_array_equal(alone, turned)
        single = self.row.copy()
        mirror(single)
        np.testing.assert_array_equal(single, self.row)

    def test_clipped_velocities(self):
        now = flat()
        for jump in (-0.5, 0.5):
            old = replace(now, bx=now.bx + jump * 0.8, me=replace(now.me, x=now.me.x + jump * 0.5),
                          others=(replace(now.others[0], x=now.others[0].x - jump * 0.5),))
            obs = now.obs(old, 1)
            self.assertEqual([abs(obs[k]) for k in (12, 14, 16, 42)], [1, 1, 1, 1])
            got, valid = mirror(obs)
            self.assertTrue(valid)
            np.testing.assert_allclose(got, flip(now).obs(flip(old), flip_action(1)), rtol=0, atol=1e-6)
            np.testing.assert_array_equal(got[[12, 14, 16, 42]], -obs[[12, 14, 16, 42]])

    def test_wrong_size(self):
        for shape in ((154,), (OBS_SIZE + 1,), (3, 154), (OBS_SIZE, 3)):
            with self.assertRaises(ValueError):
                mirror(np.zeros(shape, np.float32))


def flat():
    return Frame(Player(0, 0.5, 0.5), (Player(1, 0.6, 0.5),), 0.45, 0.5)


if __name__ == "__main__":
    unittest.main()
