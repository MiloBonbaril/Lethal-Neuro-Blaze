import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brain import Brain, Incompatible, Policy
from league import choose
from migrate import export


def v2_checkpoint(path, size=105, actions=13, hidden=(128, 64)):
    """A file laid out as the V2 brain wrote it, with a short replay memory."""
    dims = (size, *hidden, actions)
    count = sum(a * b + b for a, b in zip(dims, dims[1:]))
    theta = np.random.default_rng(3).normal(0, 0.1, count).astype(np.float32)
    meta = dict(format="lethal-neuro-blaze-brain", version=1, size=size, actions=actions,
                hidden=list(hidden), capacity=20000, count=2, cursor=2, seen=50, updates=7)
    np.savez(path, meta=np.array(json.dumps(meta)), online=theta, target=theta, adam_m=theta,
             adam_v=theta, obs=np.zeros((2, size), np.float32))
    return theta, dims


def q_values(theta, dims, x):
    """The V2 forward pass, written independently."""
    start = 0
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        x = x @ theta[start:start + a * b].reshape(a, b) + theta[start + a * b:start + a * b + b]
        start += a * b + b
        if i < len(dims) - 2:
            x = np.maximum(x, 0)
    return x


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)
        (self.runs / "live-v2").mkdir()
        self.source = self.runs / "live-v2/auto.npz"
        self.theta, self.dims = v2_checkpoint(self.source)

    def snapshot(self):
        return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (self.runs / "live-v2").iterdir()}

    def test_copy_plays_like_the_source_which_stays_untouched(self):
        before = self.snapshot()
        path = export(self.runs)
        self.assertEqual(path, self.runs / "live-v3.4/references/v2-auto.npz")
        self.assertEqual(self.snapshot(), before)
        source, copy = Policy.load(self.source), Policy.load(path)
        self.assertEqual((copy.digest, copy.seen, copy.updates), (source.digest, 50, 7))
        x = np.random.default_rng(0).random(105).astype(np.float32)
        np.testing.assert_allclose(copy.act(x)[1], q_values(self.theta, self.dims, x), atol=1e-5)
        self.assertEqual(copy.act(x)[1], source.act(x)[1])
        with np.load(path, allow_pickle=False) as data:
            self.assertEqual(sorted(data.files), ["meta", "online"])
        self.assertEqual(os.listdir(path.parent), ["v2-auto.npz"])

    def test_the_copy_cannot_be_trained_nor_join_the_league(self):
        path = export(self.runs)
        with self.assertRaises(Incompatible):
            Brain(105, 13).load(path)
        with self.assertRaisesRegex(ValueError, "Ligue impossible"):
            choose(self.runs / "live-v3.4", [], 0)

    def test_never_overwrites(self):
        path = export(self.runs)
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            export(self.runs)
        self.assertEqual(path.read_bytes(), before)

    def test_refuses_paths_missing_files_and_other_formats(self):
        for name in ("", ".", "..", "../auto.npz", "a/b.npz", str(self.source), "a\\b.npz"):
            with self.assertRaises(ValueError):
                export(self.runs, name)
        with self.assertRaises(FileNotFoundError):
            export(self.runs, "absent.npz")
        Brain(105, 13).save(self.runs / "live-v2/v3.npz")
        with self.assertRaisesRegex(ValueError, "V2"):
            export(self.runs, "v3.npz")
        self.assertFalse((self.runs / "live-v3.4").exists())


if __name__ == "__main__":
    unittest.main()
