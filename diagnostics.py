"""Measured health of the hidden layers and stability of the choices. Pure NumPy, nothing is simulated."""

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from brain import _forward

SAMPLE = "echantillon-stabilite.npz"  # not weights: keep these two out of the checkpoint lists
PREVIOUS = "stabilite-precedente.npz"
SERIES = "stabilite.jsonl"
SAMPLED = 2000        # observations of the fixed sample
KEPT = 50             # rows of the series shown
QUIET = 0.001  # active on less than 0.1 % of the samples
ENOUGH = 1000  # decisions before a neuron may be called dormant


class Activity:
    """Sliding window over which hidden neurons fired, in concatenation order."""

    def __init__(self, hidden, window=2000):
        self.hidden, self.window = tuple(hidden), window
        self.ends = np.cumsum(self.hidden)
        self.ring = np.zeros((window, int(self.ends[-1])), bool)
        self.counts = np.zeros(int(self.ends[-1]), np.int64)
        self.reset()

    def reset(self):
        self.ring[:] = False
        self.counts[:] = 0
        self.peaks = [0.0] * len(self.hidden)
        self.count = self.cursor = 0

    def add(self, values):
        values = np.asarray(values, np.float32)
        if values.shape != self.counts.shape or not np.isfinite(values).all():
            raise ValueError("Activations invalides")
        row = self.ring[self.cursor]
        self.counts -= row
        row[:] = values > 0
        self.counts += row
        self.cursor = (self.cursor + 1) % self.window
        self.count = min(self.count + 1, self.window)
        for i, part in enumerate(np.split(values, self.ends[:-1])):
            self.peaks[i] = max(self.peaks[i] * 0.999, float(part.max()))

    def layers(self):
        activity = self.counts / max(1, self.count)
        return [
            dict(
                size=size,
                scale=max(peak, 1e-6),
                activity=part.tolist(),
                dormant=np.flatnonzero(part < QUIET).tolist() if self.count >= ENOUGH else [],
            )
            for size, peak, part in zip(self.hidden, self.peaks, np.split(activity, self.ends[:-1]))
        ]


class Stats:
    """Running counts and centred scatter of every layer, in constant memory."""

    def __init__(self, hidden):
        self.hidden = tuple(hidden)
        self.ends = np.cumsum(self.hidden)
        self.samples = 0
        self.fired = [np.zeros(n, np.int64) for n in self.hidden]
        self.mean = [np.zeros(n) for n in self.hidden]
        self.scatter = [np.zeros((n, n)) for n in self.hidden]

    def add(self, matrix):
        """One row per sample, the hidden layers concatenated."""
        matrix = np.asarray(matrix, np.float64)
        if not matrix.size:
            return
        matrix = np.atleast_2d(matrix)
        if matrix.shape[1] != self.ends[-1] or not np.isfinite(matrix).all():
            raise ValueError("Activations invalides")
        old, new = self.samples, len(matrix)
        self.samples += new
        for i, part in enumerate(np.split(matrix, self.ends[:-1], axis=1)):
            self.fired[i] += (part > 0).sum(axis=0)
            mean = part.mean(axis=0)
            delta, centred = mean - self.mean[i], part - mean
            self.scatter[i] += centred.T @ centred + np.outer(delta, delta) * (old * new / self.samples)
            self.mean[i] += delta * (new / self.samples)

    def layers(self):
        rows = []
        for i, size in enumerate(self.hidden):
            share = self.fired[i] / max(1, self.samples)
            rows.append(
                dict(
                    name=f"Couche {i + 1}",
                    size=size,
                    silent=int((self.fired[i] == 0).sum()),
                    below=int((share < QUIET).sum()),
                    rank=effective_rank(self.scatter[i], self.mean[i], self.samples),
                )
            )
        return rows


def effective_rank(scatter, mean, samples):
    """exp(entropy) of the normalised squared singular values of centred activations."""
    # Rounding noise of a constant layer is not a dimension.
    if samples < 2 or np.trace(scatter) / samples <= 1e-12 * max(1.0, float(mean @ mean)):
        return 0.0
    values = np.linalg.eigvalsh(scatter)
    values = values[values > values[-1] * 1e-12]
    share = values / values.sum()
    return float(np.exp(-(share * np.log(share)).sum()))


def from_activations(matrix, hidden):
    stats = Stats(hidden)
    stats.add(matrix)
    return stats.layers()


def batch(size, observations):
    """(n, size) float32 from vectors of one length; longer ones are cut to `size`."""
    if not len(observations):
        return np.zeros((0, size), np.float32)
    rows = np.asarray(observations, np.float32)
    if rows.ndim != 2 or rows.shape[1] < size or not np.isfinite(rows[:, :size]).all():
        raise ValueError(f"Observations invalides, {size} valeurs finies attendues")
    return rows[:, :size]


def measure(policy_or_brain, observations):
    """Silent and quiet neurons and effective rank over these observations, in one forward pass."""
    model = policy_or_brain
    if hasattr(model, "_online"):  # reading the weights draws nothing
        layers = _forward(model._online, batch(model.size, observations))[1][1:]
        return from_activations(np.concatenate(layers, axis=1), model.hidden)
    rng = getattr(model, "rng", None)
    state = rng.bit_generator.state if rng else None
    try:
        rows = [model.act(obs, 0.0)[2] for obs in observations]
    finally:
        if rng:
            rng.bit_generator.state = state  # measuring never changes what training draws
    return from_activations(rows, model.hidden)


def entropy(counts):
    """Entropy of a histogram, 0 (one choice only) to 1 (uniform)."""
    counts = np.asarray(counts, np.float64)
    if counts.size < 2 or counts.sum() <= 0:
        return 0.0
    share = counts[counts > 0] / counts.sum()
    return float(min(1.0, max(0.0, -(share * np.log(share)).sum() / np.log(counts.size))))


def append(path, row):
    """Add one JSON line. A line cut by an earlier crash never swallows the new one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, allow_nan=False) + "\n"
    with path.open("ab+") as out:
        if out.seek(0, os.SEEK_END):
            out.seek(-1, os.SEEK_END)
            if out.read(1) != b"\n":
                line = "\n" + line
        out.write(line.encode())
        out.flush()


def _store(path, **arrays):
    """Atomically write an npz file (no pickle)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".stabilite-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as out:
            np.savez(out, **arrays)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _finite(text):
    raise ValueError(f"non-finite number {text}")


class Stability:
    """Do the greedy choices hold from one generation to the next? Always on the same observations.

    Nothing here learns or draws from a model. With write=False everything stays in memory.
    Writing may raise OSError, what was measured is then kept in memory only.
    """

    def __init__(self, folder, write=True):
        self.folder, self.write = Path(folder), write
        self.observations = self._load_sample()
        self.previous = self._load_previous()  # (sample key, choices) of the former generation
        self.history = self._load_series()
        self.frozen = None  # (digest, choices) of the reference, computed once

    @property
    def ready(self):
        return self.observations is not None

    def sample(self, observations, rng):
        """Draw the fixed sample, once: True if drawn now. `rng` must not be the learner's."""
        if not self.ready:
            self.observations = self._load_sample()  # never over a readable one
        if self.ready or not len(observations):
            return False
        rows = np.asarray(observations, np.float32)
        rows = rows[rng.choice(len(rows), min(SAMPLED, len(rows)), replace=False)]
        if rows.ndim != 2 or not np.isfinite(rows).all():
            raise ValueError("Observations invalides")
        self.observations, self.frozen = rows, None
        if self.write:
            _store(self.folder / SAMPLE, obs=rows)
        return True

    def measure(self, policy, reference, episode, updates):
        """One row of the series, or None without a sample. `reference` may be None.

        agreement is the share of the choices of the former generation kept by this one,
        reference the share of those of the initial model, margin the median gap between
        the two best Q values.
        """
        if not self.ready:
            return None
        choices, q = self._choose(policy)
        frozen = None
        if reference is not None:
            digest = getattr(reference, "digest", None)
            if digest and self.frozen and self.frozen[0] == digest:
                frozen = self.frozen[1]
            else:
                frozen = self._choose(reference)[0]
                self.frozen = digest, frozen
        key = hashlib.sha256(self.observations.tobytes()).hexdigest()[:16]
        former = self.previous[1] if self.previous and self.previous[0] == key else None
        margin = None
        if q.shape[1] > 1:
            top = np.partition(q, -2, axis=1)[:, -2:]
            margin = float(np.median(top[:, 1] - top[:, 0]))
            margin = margin if math.isfinite(margin) else None
        row = dict(
            episode=int(episode),
            updates=int(updates),
            agreement=None if former is None else float((choices == former).mean()),
            reference=None if frozen is None else float((choices == frozen).mean()),
            margin=margin,
            time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        self.previous = key, choices
        self.history = [*self.history, row][-KEPT:]
        if self.write:
            _store(self.folder / PREVIOUS, choices=choices, sample=np.array(key))
            append(self.folder / SERIES, row)
        return dict(row)

    def report(self):
        """state.stability, copies only."""
        history = [dict(row) for row in self.history]
        return dict(ready=self.ready, samples=len(self.observations) if self.ready else 0,
                    last=dict(history[-1]) if history else None, history=history)

    def _choose(self, model):
        width = self.observations.shape[1]
        if model.size != width:
            raise ValueError(f"Échantillon de {width} valeurs, le modèle en lit {model.size}")
        q = _forward(model._online, self.observations)[0]
        return q.argmax(axis=1), q

    def _load_sample(self):
        try:
            with np.load(self.folder / SAMPLE, allow_pickle=False) as data:
                rows = data["obs"]
            if rows.ndim == 2 and len(rows) and rows.dtype == np.float32 and np.isfinite(rows).all():
                return rows
        except Exception:  # absent or damaged: there is no sample
            pass
        return None

    def _load_previous(self):
        try:
            with np.load(self.folder / PREVIOUS, allow_pickle=False) as data:
                return str(data["sample"]), data["choices"]
        except Exception:
            return None

    def _load_series(self):
        try:
            lines = (self.folder / SERIES).read_bytes().splitlines()
        except OSError:
            return []
        rows = []
        for line in lines:
            try:
                row = json.loads(line, parse_constant=_finite)
            except ValueError:
                continue
            if isinstance(row, dict) and {"episode", "updates", "agreement", "reference", "margin"} <= row.keys():
                rows.append(row)
        return rows[-KEPT:]
