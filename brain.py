"""Double DQN in pure NumPy, small enough to learn on the CPU while the game runs.

Network: size -> 128 -> 64 -> actions, ReLU. The second layer also reads the
first `skip` observation values again: its input is concat(hidden 1, x[:skip]).
The `activations` returned by act() are both hidden layers concatenated, 192
values with the default `hidden`: indices 0..127 are the first layer, 128..191
the second.

Brain learns: n-step transitions (see NStep) in a prioritised replay memory.
Policy is a frozen copy of the weights, for opponents and evaluation.

While it learns, Brain recycles its dormant neurons (ReDo, Sokar et al., ICML 2023):
units that hardly ever fire get fresh incoming weights and silent outgoing ones.

Saving a large memory takes a while, so it can happen beside the learning:
Brain.snapshot() is quick, and its write() may run in another thread.

Observations are used as given, so scale them to roughly [-1, 1] beforehand.
With size=200 the default replay memory holds 20 000 transitions in about 33 MB.
If BLAS threads disturb the game, set OPENBLAS_NUM_THREADS=1 before NumPy is
first imported.
"""

import hashlib
import json
import math
import os
import tempfile
import zipfile

import numpy as np

HIDDEN = (128, 64)
SKIP = 24          # leading observation values fed again to the last hidden layer
CAPACITY = 20_000
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
GAMMA = 0.99
N_STEP = 3
TRAIN_EVERY = 4    # transitions between gradient steps
WARMUP = 500       # transitions stored before the first gradient step
SYNC_EVERY = 500   # gradient steps between copies into the target network
GRAD_CLIP = 10.0   # maximum global L2 norm
HUBER_DELTA = 1.0
ADAM_BETA1, ADAM_BETA2, ADAM_EPS = 0.9, 0.999, 1e-8
ALPHA = 0.6        # how strongly the TD error steers replay sampling; 0 is uniform
BETA = 0.4         # initial importance-sampling correction, annealed to 1
BETA_UPDATES = 50_000
PRIORITY_EPS = 1e-3
TD_CAP = 10.0      # largest |TD error| that still raises a priority
REDO_EVERY = 1000  # gradient steps between two searches for dormant neurons
REDO_SAMPLE = 1024  # observations they are judged on; the paper takes 64, this errs less
REDO_TAU = 0.025   # dormant at or below this share of the mean activation of the layer
SNAPSHOT_MARGIN = 5000  # transitions learn() may store while a snapshot is being written
CHUNK = 1 << 20    # bytes of observations copied and compressed at a time

FORMAT = "lethal-neuro-blaze-brain"
VERSION = 2        # file format of this module; version 1 is the previous, plain net
FLOAT32_MAX = float(np.finfo(np.float32).max)
# Some system NumPy builds use the unoptimised netlib BLAS. Decided by name, not by
# timing, so that one installation always computes the same bits.
REFERENCE_BLAS = np.show_config(mode="dicts")["Build Dependencies"]["blas"].get("name") in (
    "blas", "cblas")


class Incompatible(ValueError):
    """A readable brain file that this instance cannot use: other version or shape."""


class SnapshotExpired(OSError):
    """The memory has moved on from what a snapshot kept; nothing was written."""


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _reward(value):
    value = float(value)
    if not abs(value) <= FLOAT32_MAX:  # also rejects NaN
        raise ValueError(f"reward must be a finite float32, got {value!r}")
    return value


def _fraction(name, value):
    value = float(value)
    if not 0 <= value <= 1:  # also rejects NaN
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return value


def _hyperparameters(capacity, batch_size, train_every, warmup, sync_every, lr, gamma,
                     alpha, beta):
    values = {
        "batch_size": _integer("batch_size", batch_size, 1),
        "train_every": _integer("train_every", train_every, 1),
        "warmup": _integer("warmup", warmup, 0),
        "sync_every": _integer("sync_every", sync_every, 1),
        "lr": float(lr),
        "gamma": _fraction("gamma", gamma),
        "alpha": float(alpha),
        "beta": _fraction("beta", beta),
    }
    if values["warmup"] > capacity:
        raise ValueError(f"warmup ({warmup}) cannot exceed capacity ({capacity})")
    if not (math.isfinite(values["lr"]) and values["lr"] > 0):
        raise ValueError(f"lr must be a positive number, got {lr!r}")
    if not (math.isfinite(values["alpha"]) and values["alpha"] >= 0):
        raise ValueError(f"alpha must be a non-negative number, got {alpha!r}")
    return values


def _shapes(dims, skip=0):
    """(inputs, outputs) of every weight matrix; `skip` widens the last hidden layer."""
    shapes = list(zip(dims, dims[1:]))
    if skip:
        n_in, n_out = shapes[-2]
        shapes[-2] = (n_in + skip, n_out)
    return shapes


def _size_of(dims, skip=0):
    return sum(n_in * n_out + n_out for n_in, n_out in _shapes(dims, skip))


def _layers(theta, dims, skip=0):
    """Views of a flat parameter vector as [(weights, bias), ...]."""
    layers, start = [], 0
    for n_in, n_out in _shapes(dims, skip):
        end = start + n_in * n_out
        layers.append((theta[start:end].reshape(n_in, n_out), theta[end:end + n_out]))
        start = end + n_out
    return layers


def _he(rng, n_in, n_out):
    noise = rng.standard_normal((n_in, n_out), dtype=np.float32)
    return noise * np.float32(math.sqrt(2 / n_in))


def _dormant(layers, obs):
    """One mask per hidden layer: the units whose normalised mean activation is <= REDO_TAU."""
    masks = []
    for act in _forward(layers, obs)[1][1:]:
        score = np.abs(act).mean(axis=0, dtype=np.float64)
        mean = score.mean()
        masks.append((score / mean if mean > 0 else score) <= REDO_TAU)
    return masks


def _dot(a, b):
    """a @ b; for batches on the reference BLAS, NumPy's own loops are about 3x faster."""
    if REFERENCE_BLAS and a.ndim == 2:
        return np.einsum("ij,jk->ik", a, np.ascontiguousarray(b))
    return a @ b


def _join(weights, hidden, x):
    """Input of a layer: the previous one, plus the observation values it recalls."""
    extra = weights.shape[0] - hidden.shape[-1]
    return np.concatenate((hidden, x[..., :extra]), axis=-1) if extra else hidden


def _forward(layers, x):
    """Return (Q values, [input, hidden 1, hidden 2, ...])."""
    acts = [x]
    for weights, bias in layers[:-1]:
        acts.append(np.maximum(_dot(_join(weights, acts[-1], x), weights) + bias, 0))
    weights, bias = layers[-1]
    return _dot(acts[-1], weights) + bias, acts


def _loss_and_grad(layers, grads, obs, actions, targets, weights=None, errors=None):
    """Mean weighted Huber loss of Q(obs, actions) against targets; writes into `grads`.

    `errors`, if given, receives the TD errors Q - target.
    """
    q, acts = _forward(layers, obs)
    rows = np.arange(len(actions))
    error = q[rows, actions] - targets
    if errors is not None:
        errors[:] = error
    scale = 1 if weights is None else weights
    magnitude = np.abs(error)
    loss = (scale * np.where(magnitude <= HUBER_DELTA, 0.5 * error * error,
                             HUBER_DELTA * (magnitude - 0.5 * HUBER_DELTA))).mean()

    delta = np.zeros_like(q)
    delta[rows, actions] = scale * np.clip(error, -HUBER_DELTA, HUBER_DELTA) / len(actions)
    for i in reversed(range(len(layers))):
        grad_weights, grad_bias = grads[i]
        grad_weights[...] = _dot(_join(layers[i][0], acts[i], obs).T, delta)
        grad_bias[...] = delta.sum(axis=0)
        if i:  # the recalled observation values have nothing to train below them
            delta = _dot(delta, layers[i][0][:acts[i].shape[-1]].T) * (acts[i] > 0)
    return float(loss)


def _write(path, fill):
    """Atomically replace exactly `path` with what fill(file) writes; on error nothing changes."""
    path = os.fspath(path)
    handle, temporary = tempfile.mkstemp(
        prefix=".brain-", suffix=".tmp", dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(handle, "wb") as file:
            fill(file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _json(meta):
    return np.array(json.dumps(meta, allow_nan=False))


def _stream(member, live, kept):
    """Write `live` as an .npy, chunk by chunk, the `kept` (first row, rows) taking precedence."""
    np.lib.format.write_array_header_1_0(member, np.lib.format.header_data_from_array_1_0(live))
    step = max(1, CHUNK // (live.shape[1] * live.itemsize))
    for start in range(0, len(live), step):
        chunk = live[start:start + step].copy()
        for first, rows in kept:
            low, high = max(first, start), min(first + len(rows), start + len(chunk))
            if low < high:
                chunk[low - start:high - start] = rows[low - first:high - first]
        member.write(chunk.data.cast("B"))


class Snapshot:
    """The learning state of a Brain at one instant, writable while it goes on learning.

    Everything small is copied at once. Of the observations, only the rows that the
    next `margin` calls of learn() overwrite are copied: write() reads the others
    from the live memory, and fails if learn() has gone further than that.
    """

    def __init__(self, brain, meta, margin):
        capacity, count, cursor = brain.capacity, brain._count, brain._cursor
        span = min(margin, capacity)
        overwritten = [(low, min(high, count)) for low, high in (
            (0, cursor + span - capacity), (cursor, min(cursor + span, capacity)))]
        self._meta, self._arrays, self._kept = _json(meta), {}, {}
        for name, array in brain._arrays(count).items():
            if name in ("obs", "next_obs"):
                self._arrays[name] = array  # a view of the live memory
                self._kept[name] = [(low, array[low:high].copy())
                                    for low, high in overwritten if low < high]
            else:
                self._arrays[name] = array.copy()
        self._brain, self._epoch, self._writes = brain, brain._epoch, brain._writes
        # Rows beyond `count` are no part of this state: filling them is always harmless.
        self._limit = math.inf if margin >= capacity else max(margin, capacity - count)

    def write(self, path):
        """Atomically write that instant to exactly `path`, or raise SnapshotExpired."""
        _write(path, self._fill)

    def _fill(self, file):
        self._check()
        with zipfile.ZipFile(file, "w", compresslevel=1) as archive:
            for name, array in (("meta", self._meta), *self._arrays.items()):
                kept = self._kept.get(name)
                archive.compression = zipfile.ZIP_STORED if kept is None else zipfile.ZIP_DEFLATED
                with archive.open(name + ".npy", "w", force_zip64=True) as member:
                    if kept is None:
                        np.lib.format.write_array(member, array, allow_pickle=False)
                    else:
                        _stream(member, array, kept)
        self._check()  # after the last read of the live memory

    def _check(self):
        if self._brain._epoch != self._epoch:
            raise SnapshotExpired("load() or adopt() replaced the memory since the snapshot")
        stored = self._brain._writes - self._writes
        if stored > self._limit:
            raise SnapshotExpired(f"learn() stored {stored} transitions since the snapshot, "
                                  f"which only allows {self._limit}: take a larger margin")


def _parse(path, parser):
    """Run `parser` on the opened archive; a missing file stays FileNotFoundError."""
    with open(path, "rb") as file:
        try:
            with np.load(file, allow_pickle=False) as data:
                return parser(data)
        except Exception as error:
            kind = Incompatible if isinstance(error, Incompatible) else ValueError
            raise kind(f"cannot load checkpoint {os.fspath(path)!r}: {error}") from error


def _meta(data, versions):
    """The header of an archive, with format, version and kind checked."""
    meta = json.loads(str(data["meta"]))
    if meta.get("format") != FORMAT:
        raise ValueError(f"unsupported format {meta.get('format')!r}")
    version = _integer("version", meta.get("version"), 0)
    if version not in versions:
        raise Incompatible(f"unsupported version {version}")
    if version == VERSION and meta.get("kind") not in ("brain", "policy"):
        raise ValueError(f"unknown kind {meta.get('kind')!r}")
    return meta


def _array(data, name, shape, dtype):
    array = data[name]
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f"{name} is {array.dtype}{array.shape}, "
                         f"expected {np.dtype(dtype)}{shape}")
    if array.dtype == np.float32 and not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


class NStep:
    """Turns single steps into n-step transitions, one independent window per key.

    push() and cut() return (obs, action, reward, next_obs, done, discount)
    tuples, ready for Brain.learn: every step comes out exactly once, in order.
    Call cut() whenever a trajectory stops without a terminal state.
    """

    def __init__(self, n=N_STEP, gamma=GAMMA):
        self.n = _integer("n", n, 1)
        self.gamma = _fraction("gamma", gamma)
        self._windows = {}  # key -> [[obs, action, reward sum, steps], ...]
        self._last = {}     # key -> next_obs of the newest step

    def push(self, key, obs, action, reward, next_obs, done):
        obs, next_obs = (np.array(value, dtype=np.float32) for value in (obs, next_obs))
        if obs.ndim != 1 or obs.shape != next_obs.shape:
            raise ValueError(f"obs and next_obs must be vectors of one length, "
                             f"got {obs.shape} and {next_obs.shape}")
        if not (np.isfinite(obs).all() and np.isfinite(next_obs).all()):
            raise ValueError("obs and next_obs must be finite")
        action = _integer("action", action, 0)
        reward = _reward(reward)

        window = self._windows.setdefault(key, [])
        for entry in window:
            entry[2] += self.gamma ** entry[3] * reward
            entry[3] += 1
        window.append([obs, action, reward, 1])
        self._last[key] = next_obs
        if done:
            return self._flush(key, True)
        if len(window) < self.n:
            return []
        return [self._output(window.pop(0), next_obs, False)]

    def cut(self, key=None):
        """Flush the partial windows of `key` (None: of all keys) as non-terminal."""
        keys = list(self._windows) if key is None else [key]
        return [item for each in keys for item in self._flush(each, False)]

    def _flush(self, key, done):
        window = self._windows.pop(key, [])
        next_obs = self._last.pop(key, None)
        return [self._output(entry, next_obs, done) for entry in window]

    def _output(self, entry, next_obs, done):
        obs, action, reward, steps = entry
        return obs, action, reward, next_obs, done, self.gamma ** steps


class _Network:
    """What Brain and Policy share: reading the online weights."""

    def act(self, obs, epsilon):
        """Epsilon-greedy choice: (action, Q values, hidden activations)."""
        x = self._input(obs)
        if not 0 <= epsilon <= 1:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon!r}")
        q, acts = _forward(self._online, x)
        self.explored = bool(self.rng.random() < epsilon)
        if self.explored:
            action = int(self.rng.integers(self.actions))
        else:
            action = int(q.argmax())
        return action, q.tolist(), np.concatenate(acts[1:]).tolist()

    def values(self, batch):
        """Q values of a batch of observations, (n, actions): one forward, no random draw."""
        return _forward(self._online, self._batch(batch))[0]

    def explain(self, obs, action):
        """Split the advantage Q[action] - mean(Q) into exact contributions.

        With the ReLU units on or off as they are for `obs`, the net is linear:
            advantage == biases[-2] + sum(layers[-1])
            advantage == biases[i] + sum(layers[i]) + sum(recall)   (i below the last)
            advantage == biases[-1] + sum(inputs)
        `inputs` counts both ways in: through layer 1 and through the recall.
        """
        x = self._input(obs).astype(np.float64)
        action = self._action(action)
        q, acts = _forward(self._online, x)
        weights, bias = self._online[-1]
        gradient = weights[:, action] - weights.mean(axis=1, dtype=np.float64)
        residual = float(bias[action] - bias.mean(dtype=np.float64))
        layers, biases, recall = [], [], np.zeros(0)
        for i in reversed(range(1, len(self._online))):
            layers.append((acts[i] * gradient).tolist())
            biases.append(residual)
            weights, bias = self._online[i - 1]
            gated = gradient * (acts[i] > 0)
            residual += float(gated @ bias)
            pushed = weights @ gated
            width = acts[i - 1].size
            gradient = pushed[:width]
            if pushed.size > width:
                recall = x[:pushed.size - width] * pushed[width:]
        inputs = x * gradient
        inputs[:recall.size] += recall
        return {"advantage": float(q[action] - q.mean()), "layers": layers[::-1],
                "recall": recall.tolist(), "inputs": inputs.tolist(),
                "biases": [*biases[::-1], residual]}

    def _action(self, value):
        action = _integer("action", value, 0)
        if action >= self.actions:
            raise ValueError(f"action must be below {self.actions}, got {action}")
        return action

    def _batch(self, value):
        batch = np.asarray(value, dtype=np.float32)
        if batch.ndim != 2 or batch.shape[1] != self.size:
            raise ValueError(f"observations must have shape (n, {self.size}), got {batch.shape}")
        if not np.isfinite(batch).all():
            raise ValueError("observations contain non-finite values")
        return batch

    def _header(self, kind):
        return {"format": FORMAT, "version": VERSION, "kind": kind, "size": self.size,
                "actions": self.actions, "hidden": list(self.hidden), "skip": self.skip}

    def _save_light(self, path, seen, updates, info):
        info = {} if info is None else info
        if not isinstance(info, dict):
            raise ValueError(f"info must be a dict, got {type(info).__name__}")
        try:
            json.dumps(info, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"info is not JSON serialisable: {error}") from error
        header = _json({**self._header("policy"), "seen": seen, "updates": updates, "info": info})
        _write(path, lambda file: np.savez(file, meta=header, online=self._theta))

    def _vector(self, name, value):
        vector = np.asarray(value, dtype=np.float32)
        if vector.shape != (self.size,):
            raise ValueError(f"{name} must have shape ({self.size},), got {vector.shape}")
        if not np.isfinite(vector).all():
            raise ValueError(f"{name} contains non-finite values")
        return vector


class Policy(_Network):
    """Frozen weights: acts and explains, never learns.

    A longer observation is accepted and cut to `size`, so that a policy trained
    on a prefix of today's observation still plays.
    """

    def __init__(self, size, actions, hidden, skip, theta, *, seen=0, updates=0, info=None,
                 version=VERSION, seed=42):
        self.size, self.actions, self.hidden, self.skip = size, actions, tuple(hidden), skip
        self.seen, self.updates, self.version = seen, updates, version
        self.info = dict(info or {})
        self.rng = np.random.default_rng(seed)
        self.explored = False
        dims = (size, *self.hidden, actions)
        self._theta = np.array(theta, dtype=np.float32)
        self._theta.setflags(write=False)
        self._online = _layers(self._theta, dims, skip)
        digest = hashlib.sha256(np.array([*dims, skip], "<i8").tobytes())
        digest.update(self._theta.astype("<f4").tobytes())
        self.digest = digest.hexdigest()[:16]

    @classmethod
    def load(cls, path, seed=42):
        """Read the weights of a full or light file, or of a version 1 checkpoint."""
        def parse(data):
            meta = _meta(data, (1, VERSION))
            size = _integer("size", meta["size"], 1)
            actions = _integer("actions", meta["actions"], 1)
            hidden = tuple(_integer("hidden layer width", width, 1) for width in meta["hidden"])
            if not hidden:
                raise ValueError("at least one hidden layer is required")
            skip = 0 if meta["version"] == 1 else _integer("skip", meta["skip"], 0)
            if skip > size or (skip and len(hidden) < 2):
                raise ValueError(f"impossible skip {skip}")
            info = meta.get("info", {})
            if not isinstance(info, dict):
                raise ValueError("info must be a dict")
            count = _size_of((size, *hidden, actions), skip)
            return cls(size, actions, hidden, skip,
                       _array(data, "online", (count,), np.float32),
                       seen=_integer("seen", meta["seen"], 0),
                       updates=_integer("updates", meta["updates"], 0),
                       info=info, version=meta["version"], seed=seed)

        return _parse(path, parse)

    def act(self, obs, epsilon=0.0):
        return super().act(obs, epsilon)

    def save(self, path, info=None):
        """Atomically write a light archive, as Brain.save_policy does."""
        if self.version != VERSION:  # old weights must not come back under the new version
            raise Incompatible(f"version {self.version} weights cannot be saved again")
        self._save_light(path, self.seen, self.updates, info)

    def _batch(self, value):
        batch = np.asarray(value, dtype=np.float32)
        return super()._batch(batch[:, :self.size] if batch.ndim == 2 else batch)

    def _input(self, obs):
        vector = np.asarray(obs, dtype=np.float32)
        if vector.ndim != 1 or vector.size < self.size:
            raise ValueError(f"obs must be a vector of at least {self.size} values, "
                             f"got shape {vector.shape}")
        return self._vector("obs", vector[:self.size])


class Brain(_Network):
    def __init__(self, size, actions, seed=42, *, hidden=HIDDEN, skip=SKIP, capacity=CAPACITY,
                 batch_size=BATCH_SIZE, lr=LEARNING_RATE, gamma=GAMMA,
                 train_every=TRAIN_EVERY, warmup=WARMUP, sync_every=SYNC_EVERY,
                 alpha=ALPHA, beta=BETA, redo=True, mirror=None):
        """`mirror`, if given, is (function, actions): function(observation batch) returns
        (mirrored copy, bool mask of the rows where it is exact), and actions[a] is the
        mirror image of action a. Gradient steps then learn from mirrored rows too.
        """
        self.size = _integer("size", size, 1)
        self.actions = _integer("actions", actions, 1)
        self.hidden = tuple(_integer("hidden layer width", width, 1) for width in hidden)
        if not self.hidden:
            raise ValueError("at least one hidden layer is required")
        skip = min(_integer("skip", skip, 0), self.size)
        self.skip = skip if len(self.hidden) > 1 else 0  # one layer already sees everything
        self.capacity = _integer("capacity", capacity, 1)
        # A warmup longer than a deliberately tiny buffer would mean never training.
        self.__dict__.update(_hyperparameters(
            self.capacity, batch_size, train_every, min(warmup, self.capacity),
            sync_every, lr, gamma, alpha, beta))
        self.rng = np.random.default_rng(seed)
        self.explored = False
        self.redo = bool(redo)  # chosen by the process, never by a file
        if mirror is not None:  # likewise
            function, permutation = mirror
            permutation = np.array(permutation)
            if not (callable(function) and permutation.dtype.kind in "iu"
                    and permutation.shape == (self.actions,)
                    and (np.sort(permutation) == np.arange(self.actions)).all()):
                raise ValueError("mirror must be (function, a permutation of the actions)")
            mirror = function, permutation.astype(np.int64)
        self.mirror = mirror

        dims = (self.size, *self.hidden, self.actions)
        count = _size_of(dims, self.skip)
        self._theta, self._target_theta, self._grad, self._m, self._v = (
            np.zeros(count, np.float32) for _ in range(5))
        self._online = _layers(self._theta, dims, self.skip)
        self._target = _layers(self._target_theta, dims, self.skip)
        self._grads = _layers(self._grad, dims, self.skip)
        self._moments = [_layers(array, dims, self.skip) for array in (self._m, self._v)]
        for weights, _ in self._online:  # He initialisation, biases stay at zero
            weights[...] = _he(self.rng, *weights.shape)
        self._target_theta[:] = self._theta

        self._obs = np.zeros((self.capacity, self.size), np.float32)
        self._next_obs = np.zeros((self.capacity, self.size), np.float32)
        self._actions = np.zeros(self.capacity, np.int64)
        self._rewards = np.zeros(self.capacity, np.float32)
        self._dones = np.zeros(self.capacity, np.bool_)
        self._discounts = np.zeros(self.capacity, np.float32)
        self._priorities = np.zeros(self.capacity, np.float32)  # already raised to alpha
        self._count = self._cursor = self._seen = self._updates = 0
        self._adam_t = 0   # restarts with the Adam moments, unlike _updates
        self._nonzero = 0  # transitions in memory with a reward
        self._writes = 0   # rows ever stored, and
        self._epoch = 0    # times the whole memory was replaced: what a Snapshot watches
        self._reset_redo()
        self._reset_stats()

    def learn(self, obs, action, reward, next_obs, done, discount=None):
        """Store a transition; return the loss if a gradient step ran, else None.

        `discount` is the bootstrap factor, gamma**k for a k-step transition.
        """
        obs = self._vector("obs", obs)
        next_obs = self._vector("next_obs", next_obs)
        action = self._action(action)
        reward = _reward(reward)
        discount = self.gamma if discount is None else _fraction("discount", discount)

        i = self._cursor
        newest = self._priorities[:self._count].max() if self._count else 1.0
        if self._count == self.capacity:
            self._nonzero -= int(self._rewards[i] != 0)
        self._writes += 1  # before the row changes, so that a snapshot being written notices
        self._obs[i] = obs
        self._next_obs[i] = next_obs
        self._actions[i] = action
        self._rewards[i] = reward
        self._dones[i] = bool(done)
        self._discounts[i] = discount
        self._priorities[i] = newest
        self._nonzero += int(self._rewards[i] != 0)
        self._cursor = (i + 1) % self.capacity
        self._count = min(self._count + 1, self.capacity)
        self._seen += 1

        if self._count < self.warmup or self._seen % self.train_every:
            return None
        return self._train()

    def events(self):
        """Share of the transitions in memory that carry a reward."""
        return self._nonzero / self._count if self._count else 0.0

    def recycling(self):
        """What the search for dormant neurons did so far, and when it runs next."""
        return {"enabled": self.redo, "threshold": REDO_TAU, "period": REDO_EVERY,
                "sample": REDO_SAMPLE, "updates": self._updates,
                "next": (self._updates // REDO_EVERY + 1) * REDO_EVERY if self.redo else None,
                "checks": self._redo_checks, "total": self._redo_total, "last": self._redo_last}

    def policy(self, seed=42):
        """A frozen copy of the current online weights."""
        return Policy(self.size, self.actions, self.hidden, self.skip, self._theta,
                      seen=self._seen, updates=self._updates, seed=seed)

    def save(self, path):
        """Atomically write the full learning state to exactly `path` (npz, no pickle)."""
        self.snapshot(margin=0).write(path)

    def snapshot(self, margin=SNAPSHOT_MARGIN):
        """The full state right now, for write(path) later, from any thread.

        Call it from the thread that learns. learn() may then store `margin`
        transitions before write() has finished; load() and adopt() void it.
        """
        margin = _integer("margin", margin, 0)
        meta = {
            **self._header("brain"), "capacity": self.capacity, "count": self._count,
            "cursor": self._cursor, "seen": self._seen, "updates": self._updates,
            "adam_t": self._adam_t,
            "batch_size": self.batch_size, "train_every": self.train_every,
            "warmup": self.warmup, "sync_every": self.sync_every,
            "lr": self.lr, "gamma": self.gamma, "alpha": self.alpha, "beta": self.beta,
            "rng": self.rng.bit_generator.state,
            "redo": {"rng": self._redo_rng.bit_generator.state, "checks": self._redo_checks,
                     "total": self._redo_total, "last": self._redo_last},
        }
        if self.mirror is not None:
            meta["mirror"] = {"rng": self._mirror_rng.bit_generator.state}
        return Snapshot(self, meta, margin)

    def save_policy(self, path, info=None):
        """Atomically write a light archive: the online weights and `info`."""
        self._save_light(path, self._seen, self._updates, info)

    def load(self, path):
        """Restore a saved state into this instance, or raise and leave it untouched.

        size, actions, hidden, skip (and capacity for a full file) must match;
        the other hyperparameters of a full file replace those of the instance,
        so that training resumes exactly. A light archive sets the weights and
        the counters, and starts over with an empty memory.
        """
        meta, hyper, arrays = _parse(path, self._read)
        self._epoch += 1  # before the memory changes
        if meta["kind"] == "policy":
            self._theta[:] = arrays["online"]
            self._target_theta[:] = arrays["online"]
            for array in (self._m, self._v, self._priorities):
                array[:] = 0
            self._count = self._cursor = self._adam_t = self._nonzero = 0
            self._reset_redo()
        else:
            for name, target in self._arrays(meta["count"]).items():
                target[...] = arrays[name]
            self.__dict__.update(hyper)
            self._count, self._cursor = meta["count"], meta["cursor"]
            self._adam_t = meta["adam_t"]
            self._nonzero = int(np.count_nonzero(self._rewards[:self._count]))
            self.rng.bit_generator.state = meta["rng"]
            self._reset_redo()
            if "redo" in meta:  # absent before V3.3
                redo = meta["redo"]
                self._redo_rng.bit_generator.state = redo["rng"]
                self._redo_checks, self._redo_total = redo["checks"], redo["total"]
                self._redo_last = redo["last"]
            if "mirror" in meta:  # only in files of a mirroring brain
                self._mirror_rng.bit_generator.state = meta["mirror"]["rng"]
        self._seen, self._updates = meta["seen"], meta["updates"]
        self._reset_stats()

    def adopt(self, policy):
        """Start a new life from the weights of `policy`: no memory, optimiser or counters.

        A policy with fewer inputs fits too: an observation only grows at its end,
        and the weights of the new inputs start at exactly zero.
        """
        shape = policy.size, policy.actions, policy.hidden, policy.skip
        if (policy.version != VERSION or policy.size > self.size
                or shape[1:] != (self.actions, self.hidden, self.skip)):
            raise Incompatible(f"these weights do not fit this network: {shape}")
        self._epoch += 1
        for (weights, bias), (old_weights, old_bias) in zip(self._online, policy._online):
            rows = len(old_weights)  # only the first layer can have more
            weights[:rows], weights[rows:], bias[:] = old_weights, 0, old_bias
        self._target_theta[:] = self._theta
        for array in (self._m, self._v, self._priorities):
            array[:] = 0
        self._count = self._cursor = self._adam_t = self._nonzero = 0
        self._seen = self._updates = 0
        self._reset_redo()
        self._reset_stats()

    def _read(self, data):
        """Parse and fully validate a checkpoint without modifying anything."""
        meta = _meta(data, (VERSION,))
        light = meta["kind"] == "policy"
        expected = [("size", self.size), ("actions", self.actions),
                    ("hidden", list(self.hidden)), ("skip", self.skip)]
        if not light:
            expected.append(("capacity", self.capacity))
        for name, value in expected:
            if meta[name] != value:
                raise Incompatible(f"{name} mismatch: file has {meta[name]}, "
                                   f"this instance has {value}")
        _integer("updates", meta["updates"], 0)
        if light:
            _integer("seen", meta["seen"], 0)
            online = _array(data, "online", self._theta.shape, np.float32)
            return meta, None, {"online": online}

        count = _integer("count", meta["count"], 0)
        cursor = _integer("cursor", meta["cursor"], 0)
        _integer("seen", meta["seen"], count)
        _integer("adam_t", meta["adam_t"], 0)
        if count > self.capacity or cursor >= self.capacity or (
                count < self.capacity and cursor != count):
            raise ValueError(f"inconsistent replay: count {count}, cursor {cursor}")
        hyper = _hyperparameters(self.capacity, *(meta[name] for name in (
            "batch_size", "train_every", "warmup", "sync_every", "lr", "gamma",
            "alpha", "beta")))
        np.random.PCG64(0).state = meta["rng"]  # raises if the state is malformed
        if "redo" in meta:
            redo = meta["redo"]
            np.random.PCG64(0).state = redo["rng"]
            _integer("redo checks", redo["checks"], 0)
            _integer("redo total", redo["total"], 0)
            if not isinstance(redo["last"], (dict, type(None))):
                raise ValueError("the last redo check must be a dict or null")
        if "mirror" in meta:
            np.random.PCG64(0).state = meta["mirror"]["rng"]

        arrays = {name: _array(data, name, target.shape, target.dtype)
                  for name, target in self._arrays(count).items()}
        if ((arrays["actions"] < 0) | (arrays["actions"] >= self.actions)).any():
            raise ValueError("replay contains an out-of-range action")
        if ((arrays["discounts"] < 0) | (arrays["discounts"] > 1)).any():
            raise ValueError("replay contains a discount outside [0, 1]")
        if (arrays["priorities"] <= 0).any():
            raise ValueError("replay contains a non-positive priority")
        return meta, hyper, arrays

    def _arrays(self, count):
        """Every array that makes up the state, as writable views."""
        return {
            "online": self._theta, "target": self._target_theta,
            "adam_m": self._m, "adam_v": self._v,
            "obs": self._obs[:count], "next_obs": self._next_obs[:count],
            "actions": self._actions[:count], "rewards": self._rewards[:count],
            "dones": self._dones[:count], "discounts": self._discounts[:count],
            "priorities": self._priorities[:count],
        }

    def _input(self, obs):
        return self._vector("obs", obs)

    def _reset_stats(self):
        self.stats = dict.fromkeys(("loss", "td_error", "grad_norm", "q_mean", "beta"))

    def _reset_redo(self):
        # A generator of its own: exploration and replay draws are the same with or without
        # ReDo. It comes from the main one, never from the seed of the process, so that a
        # file without it always goes on in the same way.
        state = self.rng.bit_generator.state["state"]
        self._redo_rng = np.random.default_rng([state["state"], state["inc"]])
        # The mirror draws have their own too, derived the same way.
        self._mirror_rng = np.random.default_rng([state["state"], state["inc"], 1])
        self._redo_checks = self._redo_total = 0
        self._redo_last = None

    def _recycle(self):
        """Give a new start to the dormant neurons of every hidden layer."""
        size = min(REDO_SAMPLE, self._count)
        if not size:
            return  # an empty memory says nothing about the neurons
        obs = self._obs[self._redo_rng.choice(self._count, size, replace=False)]
        masks = _dormant(self._online, obs)  # all of them before any weight changes
        for i, mask in enumerate(masks):
            weights, bias = self._online[i]
            weights[:, mask] = _he(self._redo_rng, len(weights), int(mask.sum()))
            bias[mask] = 0
            for moments in self._moments:
                moments[i][0][:, mask] = 0
                moments[i][1][mask] = 0
        # Outgoing weights last: between two recycled neurons, zero wins. The recalled
        # observation values below them are not neurons and keep their weights.
        for i, mask in enumerate(masks):
            for layers in (self._online, *self._moments):
                layers[i + 1][0][:mask.size][mask] = 0
        recycled = [int(mask.sum()) for mask in masks]
        after = _dormant(self._online, obs) if any(recycled) else masks
        self._redo_checks += 1
        self._redo_total += sum(recycled)
        self._redo_last = {
            "update": self._updates, "sample": size, "recycled": sum(recycled),
            "layers": [{"size": mask.size, "before": n, "recycled": n, "after": int(left.sum())}
                       for mask, n, left in zip(masks, recycled, after)]}

    def _targets(self, rewards, next_obs, dones, discounts=None):
        """Double DQN: the online net picks the next action, the target net values it."""
        best = _forward(self._online, next_obs)[0].argmax(axis=1)
        value = _forward(self._target, next_obs)[0][np.arange(len(best)), best]
        discounts = np.float32(self.gamma) if discounts is None else discounts
        return rewards + discounts * value * ~dones

    def _sample(self, beta):
        """Stratified draw proportional to priority: (indices, weights (N * P) ** -beta)."""
        priorities = self._priorities[:self._count]
        cumulative = np.cumsum(priorities, dtype=np.float64)
        total = cumulative[-1]
        points = np.arange(self.batch_size) + self.rng.random(self.batch_size)
        batch = np.searchsorted(cumulative, points * (total / self.batch_size), side="right")
        batch = np.minimum(batch, self._count - 1)  # rounding at the very top
        weights = (self._count * priorities[batch].astype(np.float64) / total) ** -beta
        return batch, weights

    def _flip(self, obs, next_obs, actions, dones):
        """Mirror half of the rows of a batch, in place, where the mirror image is exact."""
        function, permutation = self.mirror
        chosen = self._mirror_rng.random(len(actions)) < 0.5
        mirrored, valid = function(obs)
        next_mirrored, next_valid = function(next_obs)
        chosen &= valid & (next_valid | dones)  # a terminal row never reads next_obs
        obs[chosen] = mirrored[chosen]
        actions[chosen] = permutation[actions[chosen]]
        chosen &= ~dones
        next_obs[chosen] = next_mirrored[chosen]

    def _train(self):
        beta = self.beta + (1 - self.beta) * min(1.0, self._updates / BETA_UPDATES)
        batch, weights = self._sample(beta)
        weights = (weights / weights.max()).astype(np.float32)
        obs, next_obs = self._obs[batch], self._next_obs[batch]  # copies, all four
        actions, dones = self._actions[batch], self._dones[batch]
        if self.mirror is not None:
            self._flip(obs, next_obs, actions, dones)
        targets = self._targets(self._rewards[batch], next_obs, dones, self._discounts[batch])
        errors = np.zeros(len(batch), np.float32)
        loss = _loss_and_grad(self._online, self._grads, obs, actions, targets, weights, errors)
        norm = float(np.linalg.norm(self._grad))
        if not math.isfinite(norm):  # overflow: skip rather than poison the weights
            return None
        if norm > GRAD_CLIP:
            self._grad *= np.float32(GRAD_CLIP / norm)

        magnitude = np.abs(errors)
        self._priorities[batch] = (np.minimum(magnitude, TD_CAP) + PRIORITY_EPS) ** self.alpha
        self.stats = {"loss": loss, "td_error": float(magnitude.mean()), "grad_norm": norm,
                      "q_mean": float((errors + targets).mean()), "beta": beta}

        self._updates += 1
        self._adam_t += 1
        t = self._adam_t
        self._m *= ADAM_BETA1
        self._m += (1 - ADAM_BETA1) * self._grad
        self._v *= ADAM_BETA2
        self._v += (1 - ADAM_BETA2) * np.square(self._grad)
        rate = self.lr * math.sqrt(1 - ADAM_BETA2 ** t) / (1 - ADAM_BETA1 ** t)
        self._theta -= np.float32(rate) * self._m / (np.sqrt(self._v) + np.float32(ADAM_EPS))

        if t % 100 == 0:
            # Moments of silent inputs decay into subnormals, which are very slow on CPUs.
            self._m[np.abs(self._m) < 1e-20] = 0
            self._v[self._v < 1e-30] = 0
        if self.redo and self._updates % REDO_EVERY == 0:
            self._recycle()
        if self._updates % self.sync_every == 0:
            self._target_theta[:] = self._theta
        return loss
