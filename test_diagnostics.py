import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brain import Brain
from diagnostics import (PREVIOUS, SAMPLE, SERIES, Activity, Stability, entropy, from_activations,
                         measure)


class Stub:
    hidden = (3, 2)

    def __init__(self):
        self.rng = np.random.default_rng(1)

    def act(self, obs, epsilon):
        self.rng.random()
        return 0, [0.0], np.maximum(np.asarray(obs, float), 0).tolist()


class ActivityTest(unittest.TestCase):
    def test_window_forgets_old_decisions(self):
        a = Activity((2, 1), window=4)
        for _ in range(4):
            a.add([1, 0, 1])
        for _ in range(3):
            a.add([0, 1, 0])
        first, second = a.layers()
        self.assertEqual((a.count, first["size"], second["size"]), (4, 2, 1))
        self.assertEqual((first["activity"], second["activity"]), ([0.25, 0.75], [0.25]))

    def test_dormant_needs_a_thousand_decisions_and_uses_local_indices(self):
        a = Activity((2, 2))
        for _ in range(999):
            a.add([1, 0, 0, 1])
        self.assertEqual([layer["dormant"] for layer in a.layers()], [[], []])
        a.add([1, 0, 0, 1])
        self.assertEqual([layer["dormant"] for layer in a.layers()], [[1], [0]])

    def test_scale_is_a_slowly_decaying_positive_peak(self):
        a = Activity((1, 1))
        self.assertTrue(all(layer["scale"] > 0 for layer in a.layers()))
        a.add([10, 0])
        a.add([1, 0])
        first, second = a.layers()
        self.assertAlmostEqual(first["scale"], 9.99)
        self.assertGreater(second["scale"], 0)
        a.reset()
        self.assertEqual(a.count, 0)
        self.assertLess(a.layers()[0]["scale"], 1e-3)

    def test_rejects_wrong_or_non_finite_input(self):
        for bad in ([1], [float("nan"), 0]):
            with self.assertRaises(ValueError):
                Activity((1, 1)).add(bad)


class MeasureTest(unittest.TestCase):
    def test_silent_quiet_and_rank(self):
        rng = np.random.default_rng(0)
        matrix = np.zeros((2000, 6))
        matrix[:, 0:2] = rng.random((2000, 2))  # two independent directions
        matrix[0, 2] = 1  # fires once, below 0.1 %
        matrix[:, 4] = 3.0  # constant: active, no dimension
        first, second = from_activations(matrix, (4, 2))
        self.assertEqual((first["name"], first["size"], first["silent"], first["below"]), ("Couche 1", 4, 1, 2))
        self.assertAlmostEqual(first["rank"], 2.0, delta=0.05)
        self.assertEqual((second["name"], second["silent"], second["below"], second["rank"]), ("Couche 2", 1, 1, 0.0))

    def test_rank_matches_singular_values_even_when_added_in_parts(self):
        from diagnostics import Stats

        matrix = np.random.default_rng(2).random((300, 8)) * np.arange(1, 9)
        stats = Stats((8,))
        for part in np.array_split(matrix, 7):
            stats.add(part)
        values = np.linalg.svd(matrix - matrix.mean(0), compute_uv=False) ** 2
        share = values / values.sum()
        self.assertAlmostEqual(stats.layers()[0]["rank"], np.exp(-(share * np.log(share)).sum()), places=8)

    def test_empty_constant_and_tiny_inputs_give_no_nan(self):
        for matrix in ([], np.zeros((0, 3)), np.full((50, 3), 0.1), [[1.0, 2.0, 3.0]]):
            rows = from_activations(matrix, (2, 1))
            json.dumps(rows, allow_nan=False)
            self.assertEqual([row["rank"] for row in rows], [0.0, 0.0])

    def test_measure_does_not_consume_the_training_generator(self):
        model = Stub()
        state = model.rng.bit_generator.state
        rows = measure(model, [np.ones(5), -np.ones(5)])
        self.assertEqual([row["silent"] for row in rows], [0, 0])
        self.assertEqual(model.rng.bit_generator.state, state)

    def test_entropy_is_normalised(self):
        self.assertEqual(entropy([]), 0)
        self.assertEqual(entropy([0, 0]), 0)
        self.assertEqual(entropy([5, 0, 0]), 0)
        self.assertAlmostEqual(entropy([3, 3, 3, 3]), 1)
        self.assertAlmostEqual(entropy([1, 1, 0, 0]), 0.5)


def observations(n, size=30, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, (n, size)).astype(np.float32)


class BatchTest(unittest.TestCase):
    def test_one_pass_measures_what_act_computes(self):
        brain = Brain(30, 5, seed=1, capacity=100)
        rows = observations(300)
        for model in (brain, brain.policy()):
            state = model.rng.bit_generator.state
            one_by_one = from_activations([model.act(obs, 0.0)[2] for obs in rows], model.hidden)
            model.rng.bit_generator.state = state
            got = measure(model, rows)
            self.assertEqual(model.rng.bit_generator.state, state)
            for a, b in zip(got, one_by_one):
                self.assertEqual({k: a[k] for k in ("name", "size", "silent", "below")},
                                 {k: b[k] for k in ("name", "size", "silent", "below")})
                self.assertAlmostEqual(a["rank"], b["rank"], places=4)
        longer = np.hstack((rows, np.ones((300, 4), np.float32)))
        self.assertEqual(measure(brain.policy(), list(longer)), measure(brain.policy(), rows))
        self.assertEqual([layer["rank"] for layer in measure(brain, [])], [0.0, 0.0])
        for bad in (rows[:, :29], rows[0], np.full((3, 30), np.nan)):
            with self.assertRaises(ValueError):
                measure(brain, bad)


class StabilityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "live"
        self.brain = Brain(30, 5, seed=1, capacity=100)
        self.reference = self.brain.policy()

    def test_the_sample_is_drawn_once_without_repeats(self):
        rows = observations(2500)
        stability = Stability(self.folder)
        self.assertFalse(stability.ready)
        self.assertIsNone(stability.measure(self.reference, self.reference, 1, 0))
        self.assertFalse(stability.sample(rows[:0], np.random.default_rng(3)))
        self.assertFalse(self.folder.exists())
        self.assertTrue(stability.sample(rows, np.random.default_rng(3)))
        self.assertEqual((stability.ready, stability.report()["samples"]), (True, 2000))
        self.assertEqual(len(np.unique(stability.observations, axis=0)), 2000)
        before = (self.folder / SAMPLE).read_bytes()
        self.assertFalse(stability.sample(observations(10, seed=9), np.random.default_rng(4)))
        again = Stability(self.folder)
        self.assertFalse(again.sample(observations(10, seed=9), np.random.default_rng(4)))
        np.testing.assert_array_equal(again.observations, stability.observations)
        self.assertEqual((self.folder / SAMPLE).read_bytes(), before)

    def test_agreement_with_the_former_generation_and_the_reference(self):
        stability = Stability(self.folder)
        stability.sample(observations(200), np.random.default_rng(0))
        state = self.brain.rng.bit_generator.state
        first = stability.measure(self.brain, self.reference, 10, 250)
        self.assertEqual(self.brain.rng.bit_generator.state, state)
        self.assertEqual((first["episode"], first["updates"], first["agreement"], first["reference"]),
                         (10, 250, None, 1.0))
        q = np.array([self.reference.act(obs)[1] for obs in stability.observations])
        top = np.sort(q, axis=1)
        self.assertAlmostEqual(first["margin"], float(np.median(top[:, -1] - top[:, -2])), places=5)
        other = Brain(30, 5, seed=2, capacity=100).policy()
        choices = np.array([other.act(obs)[0] for obs in stability.observations])
        share = float((choices == q.argmax(axis=1)).mean())
        second = stability.measure(other, self.reference, 20, 500)
        self.assertEqual((second["agreement"], second["reference"]), (share, share))
        self.assertLess(share, 1)

        resumed = Stability(self.folder)  # after a restart
        self.assertEqual(resumed.report(), stability.report())
        third = resumed.measure(other, None, 30, 750)
        self.assertEqual((third["agreement"], third["reference"]), (1.0, None))
        report = resumed.report()
        self.assertEqual((report["ready"], report["samples"], report["last"]), (True, 200, third))
        self.assertEqual([r["episode"] for r in report["history"]], [10, 20, 30])
        json.dumps(report, allow_nan=False)
        report["history"][0]["episode"] = 99
        self.assertEqual(resumed.report()["history"][0]["episode"], 10)
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), sorted((SAMPLE, PREVIOUS, SERIES)))

    def test_damaged_files_are_tolerated(self):
        self.folder.mkdir()
        good = dict(episode=1, updates=2, agreement=None, reference=0.5, margin=0.1, time="t")
        lines = [json.dumps(dict(good, episode=i)) for i in range(60)]
        lines += ["[1]", "{}", json.dumps(good).replace("0.5", "NaN"), "\x00\xff", '{"episode": 3']
        (self.folder / SERIES).write_text("\n".join(lines))  # the last line is cut
        (self.folder / SAMPLE).write_bytes(b"not a file of numpy")
        (self.folder / PREVIOUS).write_bytes(b"")
        stability = Stability(self.folder)
        self.assertEqual((stability.ready, stability.report()["samples"]), (False, 0))
        self.assertEqual([r["episode"] for r in stability.history], list(range(10, 60)))
        self.assertTrue(stability.sample(observations(50), np.random.default_rng(0)))
        self.assertIsNone(stability.measure(self.reference, None, 61, 0)["agreement"])
        report = Stability(self.folder).report()
        self.assertEqual((report["last"]["episode"], len(report["history"])), (61, 50))

    def test_choices_on_another_sample_are_not_compared(self):
        stability = Stability(self.folder)
        stability.sample(observations(50), np.random.default_rng(0))
        stability.measure(self.reference, None, 1, 0)
        (self.folder / SAMPLE).unlink()
        fresh = Stability(self.folder)
        fresh.sample(observations(50, seed=5), np.random.default_rng(0))
        self.assertIsNone(fresh.measure(self.reference, None, 2, 0)["agreement"])

    def test_another_observation_size_is_refused(self):
        stability = Stability(self.folder)
        stability.sample(observations(20, size=31), np.random.default_rng(0))
        with self.assertRaisesRegex(ValueError, "31"):
            stability.measure(self.reference, None, 1, 0)
        with self.assertRaises(ValueError):
            stability.measure(Brain(31, 5, seed=1, capacity=100), self.reference, 1, 0)
        self.assertEqual((stability.history, stability.previous), ([], None))
        self.assertFalse((self.folder / SERIES).exists())

    def test_a_session_that_must_not_write(self):
        stability = Stability(self.folder, write=False)
        self.assertTrue(stability.sample(observations(30), np.random.default_rng(0)))
        stability.measure(self.reference, self.reference, 1, 0)
        row = stability.measure(self.reference, self.reference, 2, 0)
        self.assertEqual((row["agreement"], len(stability.report()["history"])), (1.0, 2))
        self.assertFalse(self.folder.exists())


if __name__ == "__main__":
    unittest.main()
