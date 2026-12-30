import json
import math
import os
import struct
import tempfile
import threading
import time
import unittest
import warnings
import zipfile
from unittest import mock

import numpy as np

import brain
from brain import Brain, Incompatible, NStep, Policy

SMALL = dict(hidden=(16, 8), capacity=50, batch_size=8, warmup=20, train_every=2, sync_every=5)


def transitions(seed, size, actions, count):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield (rng.random(size, dtype=np.float32), int(rng.integers(actions)),
               float(rng.normal()), rng.random(size, dtype=np.float32), bool(rng.random() < 0.1))


def drive(agent, seed, count):
    """Act and learn over a fixed stream; return everything the agent produced."""
    out = []
    for obs, action, reward, next_obs, done in transitions(seed, agent.size, agent.actions, count):
        out.append((agent.act(obs, 0.3), agent.learn(obs, action, reward, next_obs, done)))
    return out


def snapshot(agent):
    arrays = {name: array.copy() for name, array in agent._arrays(agent.capacity).items()}
    rest = (agent._count, agent._cursor, agent._seen, agent._updates, agent.lr, agent.gamma,
            agent.batch_size, agent.train_every, agent.warmup, agent.sync_every,
            agent.alpha, agent.beta, agent._adam_t, agent._nonzero,
            json.dumps(agent._redo_rng.bit_generator.state),
            agent.recycling(), json.dumps(agent.rng.bit_generator.state))
    return arrays, rest


class StateAssertions(unittest.TestCase):
    def assertSameState(self, first, second):
        self.assertEqual(first[1], second[1])
        for name, array in first[0].items():
            np.testing.assert_array_equal(array, second[0][name], err_msg=name)


class ApiTests(StateAssertions):
    def test_act_returns_plain_json_types(self):
        agent = Brain(24, 13)
        action, q, activations = agent.act(np.linspace(-1, 1, 24, dtype=np.float32), 0.0)
        self.assertIs(type(action), int)
        self.assertEqual((len(q), len(activations)), (13, 192))
        self.assertTrue(all(type(value) is float for value in q + activations))
        json.dumps([action, q, activations], allow_nan=False)

    def test_greedy_is_argmax(self):
        agent = Brain(10, 5)
        rng = np.random.default_rng(1)
        for _ in range(50):
            action, q, _ = agent.act(rng.random(10), 0.0)
            self.assertEqual(action, int(np.argmax(q)))

    def test_full_epsilon_explores_every_action_and_still_reports_q(self):
        agent = Brain(10, 6)
        obs = np.ones(10, np.float32)
        results = [agent.act(obs, 1.0) for _ in range(600)]
        counts = np.bincount([action for action, _, _ in results], minlength=6)
        self.assertEqual(len(counts), 6)
        self.assertGreater(counts.min(), 50)
        self.assertEqual(results[0][1], agent.act(obs, 0.0)[1])

    def test_learn_returns_none_until_a_step_is_due(self):
        agent = Brain(4, 2, **SMALL)
        losses = [agent.learn(*t) for t in transitions(0, 4, 2, 30)]
        due = [i for i, loss in enumerate(losses, 1) if loss is not None]
        self.assertEqual(due, [20, 22, 24, 26, 28, 30])
        self.assertTrue(all(type(losses[i - 1]) is float for i in due))

    def test_observations_are_copied(self):
        agent = Brain(4, 2, **SMALL)
        obs, next_obs = np.full(4, 1.0, np.float32), np.full(4, 2.0, np.float32)
        agent.learn(obs, 1, 0.5, next_obs, False)
        obs[:] = next_obs[:] = -9
        np.testing.assert_array_equal(agent._obs[0], np.full(4, 1.0))
        np.testing.assert_array_equal(agent._next_obs[0], np.full(4, 2.0))

    def test_invalid_input_is_rejected_without_side_effects(self):
        agent = Brain(4, 3, **SMALL)
        good = np.zeros(4, np.float32)
        nan, inf = good.copy(), good.copy()
        nan[1], inf[2] = np.nan, np.inf
        before = snapshot(agent)
        for bad in (np.zeros(5), np.zeros((1, 4)), nan, inf):
            with self.assertRaisesRegex(ValueError, "obs"):
                agent.act(bad, 0.0)
            with self.assertRaisesRegex(ValueError, "obs"):
                agent.learn(bad, 0, 0.0, good, False)
            with self.assertRaisesRegex(ValueError, "next_obs"):
                agent.learn(good, 0, 0.0, bad, False)
        for action in (-1, 3, 1.5, True):
            with self.assertRaisesRegex(ValueError, "action"):
                agent.learn(good, action, 0.0, good, False)
        for reward in (float("nan"), float("inf"), 1e300):
            with self.assertRaisesRegex(ValueError, "reward"):
                agent.learn(good, 0, reward, good, False)
        for epsilon in (-0.1, 1.1, float("nan")):
            with self.assertRaisesRegex(ValueError, "epsilon"):
                agent.act(good, epsilon)
        self.assertSameState(before, snapshot(agent))
        agent.learn(good, np.int64(2), np.float32(1), good, np.bool_(True))


class MathTests(unittest.TestCase):
    def test_double_dqn_target_and_terminal_mask(self):
        agent = Brain(2, 2, hidden=(2,), gamma=0.5)
        for theta, output in ((agent._theta, [[2.0, 1.0], [2.0, 1.0]]),
                              (agent._target_theta, [[5.0, 10.0], [5.0, 10.0]])):
            (w_hidden, b_hidden), (w_out, b_out) = brain._layers(theta, (2, 2, 2))
            w_hidden[...], w_out[...] = np.eye(2), output
            b_hidden[...] = b_out[...] = 0
        # s' = (0.5, 0.5): online Q = (2, 1) picks action 0, target Q = (5, 10).
        next_obs = np.full((2, 2), 0.5, np.float32)
        targets = agent._targets(np.array([1.0, 1.0], np.float32), next_obs,
                                 np.array([False, True]))
        # Double DQN: 1 + 0.5 * 5. Plain DQN would give 1 + 0.5 * 10 = 6.
        np.testing.assert_allclose(targets, [3.5, 1.0])

    def test_gradient_matches_finite_differences(self):
        for skip, weighted in ((0, False), (3, False), (3, True), (5, True)):
            with self.subTest(skip=skip, weighted=weighted):
                self.check_gradient(skip, weighted)

    def check_gradient(self, skip, weighted):
        rng = np.random.default_rng(3)
        dims = (5, 7, 6, 3)
        count = sum(i * o + o for i, o in zip(dims, dims[1:])) + skip * dims[2]
        theta, grad, scratch = rng.normal(0, 0.6, count), np.zeros(count), np.zeros(count)
        layers = brain._layers(theta, dims, skip)
        self.assertEqual(layers[1][0].shape, (7 + skip, 6))
        obs, actions = rng.normal(size=(16, 5)), rng.integers(3, size=16)
        targets = rng.normal(0, 3, 16)  # spreads errors over both Huber regimes
        weights = rng.uniform(0.1, 1, 16) if weighted else None
        errors = np.zeros(16)
        error = brain._forward(layers, obs)[0][np.arange(16), actions] - targets
        self.assertTrue((np.abs(error) < 1).any() and (np.abs(error) > 1).any())

        def loss():
            return brain._loss_and_grad(layers, brain._layers(scratch, dims, skip), obs,
                                        actions, targets, weights)

        brain._loss_and_grad(layers, brain._layers(grad, dims, skip), obs, actions, targets,
                             weights, errors)
        np.testing.assert_array_equal(errors, error)
        numeric = np.zeros(count)
        for i in range(count):
            original = theta[i]
            theta[i] = original + 1e-6
            high = loss()
            theta[i] = original - 1e-6
            numeric[i] = (high - loss()) / 2e-6
            theta[i] = original
        relative = np.linalg.norm(grad - numeric) / np.linalg.norm(grad + numeric)
        print(f"\ngradient check, skip {skip}, weighted {weighted}: relative error "
              f"{relative:.2e} over {count} parameters")
        self.assertLess(relative, 1e-6)

    def test_second_layer_reads_the_leading_observation_values(self):
        agent = Brain(200, 20)
        self.assertEqual([w.shape for w, _ in agent._online], [(200, 128), (152, 64), (64, 20)])
        self.assertEqual(Brain(10, 3).skip, 10)
        self.assertEqual(Brain(30, 3, hidden=(8,)).skip, 0)
        plain = Brain(30, 3, skip=0)
        self.assertEqual([w.shape for w, _ in plain._online], [(30, 128), (128, 64), (64, 3)])
        for weights, bias in agent._online:  # He initialisation from the real fan-in
            self.assertAlmostEqual(weights.std() * math.sqrt(weights.shape[0] / 2), 1, delta=0.1)
            self.assertFalse(bias.any())
        obs = np.random.default_rng(0).random(200, np.float32)
        (w1, b1), (w2, b2), (w3, b3) = agent._online
        h1 = np.maximum(obs @ w1 + b1, 0)
        h2 = np.maximum(np.concatenate((h1, obs[:24])) @ w2 + b2, 0)
        _, q, activations = agent.act(obs, 0.0)
        np.testing.assert_allclose(q, h2 @ w3 + b3, rtol=1e-6)
        np.testing.assert_allclose(activations, np.concatenate((h1, h2)), rtol=1e-6)
        for bad in (-1, 1.5):
            with self.assertRaisesRegex(ValueError, "skip"):
                Brain(30, 3, skip=bad)

    def test_adam_moments_hold_no_subnormals(self):
        agent = Brain(20, 2, hidden=(8,), capacity=64, batch_size=8, warmup=8, train_every=1)
        obs = np.ones(20, np.float32)
        for _ in range(100):
            agent.learn(obs, 0, 1.0, obs, True)
        agent._obs[:, 10:] = 0  # these inputs go silent, their moments start decaying
        for _ in range(1200):
            agent._train()
        magnitude = np.abs(agent._m)
        self.assertFalse(((magnitude > 0) & (magnitude < np.finfo(np.float32).tiny)).any())


class ReproducibilityTests(StateAssertions):
    def test_same_seed_same_results_and_global_rng_untouched(self):
        np.random.seed(123)
        global_state = np.random.get_state()[1].copy()
        first, second = Brain(12, 4, seed=7, **SMALL), Brain(12, 4, seed=7, **SMALL)
        self.assertEqual(drive(first, 1, 150), drive(second, 1, 150))
        self.assertSameState(snapshot(first), snapshot(second))
        other = Brain(12, 4, seed=8, **SMALL)
        self.assertNotEqual(first.act(np.ones(12), 0)[1], other.act(np.ones(12), 0)[1])
        np.testing.assert_array_equal(global_state, np.random.get_state()[1])


class WideningTests(StateAssertions):
    """adopt() of a policy trained on a shorter observation: 152 values, now 154."""

    def setUp(self):
        source = Brain(152, 13, seed=1, capacity=200, batch_size=8, warmup=20, train_every=1)
        drive(source, 2, 150)  # trained, so that no bias is left at zero
        self.policy = source.policy()
        self.agent = Brain(154, 13, seed=5, capacity=200, batch_size=8, warmup=20, train_every=1)
        drive(self.agent, 6, 40)  # a dirty life that adopt() must end

    def test_decisions_and_q_are_kept_whatever_the_new_values(self):
        self.agent.adopt(self.policy)
        rng = np.random.default_rng(0)
        clear = 0
        for i in range(2000):
            obs = rng.uniform(-1, 1, 154).astype(np.float32)
            obs[152:] *= (0, 1, 100)[i % 3]
            action, q, activations = self.agent.act(obs, 0.0)
            old_action, old_q, old_activations = self.policy.act(obs[:152])
            np.testing.assert_allclose(q, old_q, rtol=0, atol=1e-5)
            np.testing.assert_allclose(activations, old_activations, rtol=0, atol=1e-5)
            second, first = np.sort(old_q)[-2:]
            if first - second > 1e-4:
                clear += 1
                self.assertEqual(action, old_action)
        self.assertGreater(clear, 1900)

    def test_old_weights_are_copied_new_rows_are_zero_and_the_life_is_new(self):
        theta, digest = self.policy._theta.copy(), self.policy.digest
        self.agent.adopt(self.policy)
        (first, bias), *rest = self.agent._online
        (old_first, old_bias), *old_rest = self.policy._online
        self.assertTrue(old_bias.any())
        np.testing.assert_array_equal(first[:152], old_first)
        np.testing.assert_array_equal(first[152:], np.zeros((2, 128)))
        np.testing.assert_array_equal(bias, old_bias)
        for (weights, bias), (old_weights, old_bias) in zip(rest, old_rest, strict=True):
            np.testing.assert_array_equal(weights, old_weights)
            np.testing.assert_array_equal(bias, old_bias)
        agent = self.agent
        np.testing.assert_array_equal(agent._target_theta, agent._theta)
        for array in (agent._m, agent._v, agent._priorities):
            self.assertFalse(array.any())
        self.assertEqual((agent._count, agent._cursor, agent._seen, agent._updates,
                          agent._adam_t, agent.events()), (0, 0, 0, 0, 0, 0.0))
        self.assertEqual(set(agent.stats.values()), {None})
        np.testing.assert_array_equal(self.policy._theta, theta)
        self.assertEqual((self.policy.size, self.policy.digest), (152, digest))

    def test_the_new_inputs_are_learnt(self):
        self.agent.adopt(self.policy)
        for transition in transitions(3, 154, 13, 20):
            self.agent.learn(*transition)
        self.assertEqual(self.agent._updates, 1)
        for row in (152, 153):
            self.assertTrue(self.agent._grads[0][0][row].any())
            self.assertTrue(self.agent._online[0][0][row].any())

    def test_the_widened_policy_is_saved_and_loaded_while_load_stays_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            narrow, wide = os.path.join(tmp, "narrow.npz"), os.path.join(tmp, "wide.npz")
            self.policy_brain().save_policy(narrow)
            before = snapshot(self.agent)
            with self.assertRaisesRegex(Incompatible, "size mismatch"):
                self.agent.load(narrow)
            self.assertSameState(before, snapshot(self.agent))

            self.agent.adopt(Policy.load(narrow))
            self.agent.save_policy(wide)
            loaded = Policy.load(wide)
            other = Brain(154, 13, seed=9, capacity=200)
            other.load(wide)
        obs = np.random.default_rng(4).random(154, np.float32)
        self.assertEqual((loaded.size, loaded.digest), (154, self.agent.policy().digest))
        self.assertEqual(loaded.act(obs)[1], self.agent.act(obs, 0.0)[1])
        np.testing.assert_array_equal(other._theta, self.agent._theta)

    def policy_brain(self):
        """A 152 input brain carrying the weights of the trained policy."""
        brain_152 = Brain(152, 13, capacity=200)
        brain_152.adopt(self.policy)
        return brain_152

    def test_a_wider_or_otherwise_different_policy_is_refused(self):
        old = Brain(154, 13, capacity=200).policy()
        old.version = 1
        others = {
            "wider": Brain(156, 13, capacity=200).policy(),
            "actions": Brain(152, 12, capacity=200).policy(),
            "hidden": Brain(152, 13, hidden=(128, 32), capacity=200).policy(),
            "skip": Brain(152, 13, skip=12, capacity=200).policy(),
            "version": old,
        }
        before = snapshot(self.agent)
        for label, policy in others.items():
            with self.subTest(label), self.assertRaises(Incompatible):
                self.agent.adopt(policy)
            self.assertSameState(before, snapshot(self.agent))


class PersistenceTests(StateAssertions):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.path = os.path.join(self.directory, "brain.ckpt")

    def test_resume_is_bit_for_bit(self):
        # empty, partial, exactly full, wrapped; with and without a partial skip
        for steps, skip in ((0, 24), (33, 24), (50, 5), (137, 5), (137, 0)):
            with self.subTest(steps=steps, skip=skip):
                options = {**SMALL, "skip": skip}
                original = Brain(12, 4, seed=1, **options)
                drive(original, 2, steps)
                original.save(self.path)
                restored = Brain(12, 4, seed=999, **{**options, "lr": 0.1, "gamma": 0.2,
                                                     "alpha": 0.0, "beta": 1.0})
                drive(restored, 5, 70)  # dirty state that load must overwrite
                restored.load(self.path)
                expected, actual = drive(original, 3, 200), drive(restored, 3, 200)
                self.assertEqual(expected, actual)
                self.assertGreater(sum(loss is not None for _, loss in expected), 50)
                self.assertSameState(snapshot(original), snapshot(restored))

    def test_version_1_file_loads_as_policy_and_is_refused_by_brain(self):
        """The previous format, written from literals: read-only, never trainable."""
        meta, arrays = version_1_file(self.path)
        with open(self.path, "rb") as file:
            original = file.read()
        policy = Policy.load(self.path)
        self.assertEqual((policy.size, policy.actions, policy.hidden, policy.skip),
                         (105, 13, (128, 64), 0))
        self.assertEqual((policy.version, policy.seen, policy.updates, policy.info), (1, 3, 0, {}))
        obs = np.zeros(200, np.float32)  # a longer observation: the first 105 values count
        obs[3], obs[150] = 0.5, 99
        action, q, activations = policy.act(obs)
        self.assertEqual((action, q), (2, [0.0, 0.0, 0.5] + [0.0] * 10))
        self.assertEqual([i for i, value in enumerate(activations) if value], [0, 128 + 5])
        with open(self.path, "rb") as file:
            self.assertEqual(file.read(), original)

        for agent in (Brain(105, 13), Brain(105, 13, skip=0), Brain(24, 13)):
            before = snapshot(agent)
            with self.assertRaisesRegex(Incompatible, "unsupported version 1"):
                agent.load(self.path)
            self.assertSameState(before, snapshot(agent))

    def test_checkpoint_written_from_literals_loads(self):
        """Pins the on-disk format: files already trained must keep loading."""
        second = 24 * 128 + 128                # start of the second layer's weights
        output = second + 152 * 64 + 64        # start of the output layer's weights
        count = output + 64 * 13 + 13
        online = np.zeros(count, np.float32)
        online[3 * 128 + 0] = 1                # input 3 -> first layer unit 0
        online[second + 0 * 64 + 5] = 1        # unit 0 -> second layer unit 5
        online[second + (128 + 3) * 64 + 7] = 1  # input 3, recalled -> second layer unit 7
        online[output + 5 * 13 + 2] = 1        # unit 5 -> action 2
        online[output + 7 * 13 + 4] = 1        # unit 7 -> action 4
        meta = {
            "format": "lethal-neuro-blaze-brain", "version": 2, "kind": "brain", "size": 24,
            "actions": 13, "hidden": [128, 64], "skip": 24, "capacity": 20000, "count": 3,
            "cursor": 3, "seen": 3, "updates": 0, "adam_t": 0, "batch_size": 64,
            "train_every": 4, "warmup": 500, "sync_every": 500, "lr": 0.0005, "gamma": 0.99,
            "alpha": 0.6, "beta": 0.4,
            "rng": {"bit_generator": "PCG64",
                    "state": {"state": 35399562948360463058890781895381311971,
                              "inc": 87136372517582989555478159403783844777},
                    "has_uint32": 0, "uinteger": 0},
        }
        arrays = {
            "online": online,
            "target": online.copy(),
            "adam_m": np.zeros(count, np.float32),
            "adam_v": np.zeros(count, np.float32),
            "obs": np.full((3, 24), 0.25, np.float32),
            "next_obs": np.full((3, 24), 0.75, np.float32),
            "actions": np.array([0, 7, 12], np.int64),
            "rewards": np.array([1, 0, -1], np.float32),
            "dones": np.array([False, False, True], np.bool_),
            "discounts": np.array([0.970299, 0.99, 0.5], np.float32),
            "priorities": np.array([1, 0.5, 2], np.float32),
        }
        write_npz(self.path, meta, arrays)

        agent = Brain(24, 13)
        agent.load(self.path)
        self.assertEqual(agent.events(), 2 / 3)
        obs = np.zeros(24, np.float32)
        obs[3] = 0.5
        action, q, activations = agent.act(obs, 0.0)
        self.assertEqual((action, q), (2, [0.0, 0.0, 0.5, 0.0, 0.5] + [0.0] * 8))
        self.assertEqual([i for i, value in enumerate(activations) if value],
                         [0, 128 + 5, 128 + 7])

        again = os.path.join(self.directory, "again.ckpt")
        agent.save(again)
        with np.load(again, allow_pickle=False) as data:
            self.assertEqual(data.files, ["meta", *arrays])
            saved = json.loads(str(data["meta"]))
            self.assertEqual(list(saved), [*meta, "redo"])  # added by V3.3, optional
            self.assertEqual(list(saved["redo"]), ["rng", "checks", "total", "last"])
            self.assertEqual({**saved, "rng": None}, {**meta, "rng": None, "redo": saved["redo"]})
            for name, array in arrays.items():
                self.assertEqual(data[name].dtype, array.dtype, name)
                np.testing.assert_array_equal(data[name], array, err_msg=name)

    def test_exact_path_and_no_pickle(self):
        agent = Brain(12, 4, **SMALL)
        drive(agent, 2, 40)
        agent.save(self.path)
        self.assertEqual(os.listdir(self.directory), ["brain.ckpt"])
        with np.load(self.path, allow_pickle=False) as data:
            for name in data.files:
                self.assertFalse(data[name].dtype.hasobject, name)
        with zipfile.ZipFile(self.path) as archive:
            self.assertTrue(all(name.endswith(".npy") for name in archive.namelist()))

    def test_failed_save_keeps_previous_file_and_leaves_no_temporary(self):
        agent = Brain(12, 4, **SMALL)
        drive(agent, 2, 40)
        agent.save(self.path)
        with open(self.path, "rb") as file:
            previous = file.read()
        drive(agent, 3, 10)

        def partial_write(member, *args):
            member.write(b"half a checkpoint")
            raise OSError("disk full")

        for target, failure in (("brain._stream", partial_write),
                                ("brain.os.fsync", OSError("fsync failed")),
                                ("brain.os.replace", OSError("replace failed"))):
            with self.subTest(target=target), mock.patch(target, side_effect=failure):
                with self.assertRaises(OSError):
                    agent.save(self.path)
                self.assertEqual(os.listdir(self.directory), ["brain.ckpt"])
                with open(self.path, "rb") as file:
                    self.assertEqual(file.read(), previous)

    def test_bad_files_raise_and_leave_instance_untouched(self):
        source = Brain(12, 4, **SMALL)
        drive(source, 2, 40)
        source.save(self.path)
        with open(self.path, "rb") as file:
            raw = file.read()
        with np.load(self.path) as data:
            good = {name: data[name] for name in data.files}
        meta = json.loads(str(good["meta"]))

        def rewrite(**changes):
            path = os.path.join(self.directory, "bad")
            with open(path, "wb") as file:
                np.savez(file, **{**good, **changes})
            return path

        def with_meta(**changes):
            return rewrite(meta=np.array(json.dumps({**meta, **changes})))

        def raw_file(content):
            path = os.path.join(self.directory, "bad")
            with open(path, "wb") as file:
                file.write(content)
            return path

        with zipfile.ZipFile(self.path) as archive:
            entry = archive.getinfo("obs.npy")
        head = entry.header_offset + 26  # where the lengths of the name and extra field are
        start = head + 4 + sum(struct.unpack("<HH", raw[head:head + 4]))
        flipped = bytearray(raw)
        flipped[start + entry.compress_size // 2] ^= 0xFF
        nan_weights = good["online"].copy()
        nan_weights[0] = np.nan
        missing = {k: v for k, v in good.items() if k != "adam_v"}

        def without_array():
            path = os.path.join(self.directory, "bad")
            with open(path, "wb") as file:
                np.savez(file, **missing)
            return path

        cases = {
            "empty": lambda: raw_file(b""),
            "garbage": lambda: raw_file(b"not a checkpoint" * 100),
            "truncated": lambda: raw_file(raw[:len(raw) // 2]),
            "flipped byte": lambda: raw_file(bytes(flipped)),
            "missing array": without_array,
            "wrong version": lambda: with_meta(version=99),
            "wrong format": lambda: with_meta(format="other"),
            "missing version": lambda: with_meta(version=None),
            "unknown kind": lambda: with_meta(kind="other"),
            "bad step counter": lambda: with_meta(adam_t=-1),
            "bad alpha": lambda: with_meta(alpha=-1),
            "bad discount": lambda: rewrite(discounts=good["discounts"] + 1),
            "bad priority": lambda: rewrite(priorities=good["priorities"] * 0),
            "bad rng": lambda: with_meta(rng={"bit_generator": "nope"}),
            "bad redo rng": lambda: with_meta(redo={**meta["redo"], "rng": {"bit_generator": "nope"}}),
            "bad redo total": lambda: with_meta(redo={**meta["redo"], "total": -1}),
            "bad redo check": lambda: with_meta(redo={**meta["redo"], "last": 3}),
            "bad cursor": lambda: with_meta(cursor=3),
            "bad hyperparameter": lambda: with_meta(batch_size=0),
            "bad shape": lambda: rewrite(online=good["online"][:-1]),
            "bad dtype": lambda: rewrite(target=good["target"].astype(np.float64)),
            "non-finite": lambda: rewrite(online=nan_weights),
            "bad action": lambda: rewrite(actions=good["actions"] + 4),
            "pickled": lambda: rewrite(rewards=np.array([{}], dtype=object)),
        }
        victim = Brain(12, 4, seed=5, **SMALL)
        drive(victim, 6, 30)
        before = snapshot(victim)
        for label, make in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, "cannot load checkpoint") as caught:
                    victim.load(make())
                self.assertEqual(isinstance(caught.exception, Incompatible),
                                 label == "wrong version")
                self.assertSameState(before, snapshot(victim))

        for label, other in {
            "size": Brain(13, 4, **SMALL), "actions": Brain(12, 5, **SMALL),
            "hidden": Brain(12, 4, **{**SMALL, "hidden": (8, 8)}),
            "capacity": Brain(12, 4, **{**SMALL, "capacity": 60}),
            "skip": Brain(12, 4, **{**SMALL, "skip": 5}),
        }.items():
            with self.subTest(label):
                state = snapshot(other)
                with self.assertRaisesRegex(Incompatible, f"{label} mismatch"):
                    other.load(self.path)
                self.assertSameState(state, snapshot(other))

        with self.assertRaises(FileNotFoundError):
            victim.load(os.path.join(self.directory, "absent"))


class RedoTests(StateAssertions):
    """Dormant neurons are recycled as in ReDo (Sokar et al., ICML 2023, algorithm 1)."""

    FIRST, SECOND = [3, 70], [5]  # neurons put to sleep in each hidden layer

    def sleeper(self, **options):
        agent = Brain(154, 7, seed=1, capacity=2000, **{"warmup": 2000, **options})
        for item in transitions(2, 154, 7, 1500):
            agent.learn(*item)
        for (weights, bias), units in zip(agent._online, (self.FIRST, self.SECOND)):
            weights *= np.float32(0.01)
            bias[:] = 1  # far above what these weights can add: nobody else sleeps
            bias[units] = -1000
        agent._m[:], agent._v[:] = 1, 2
        return agent

    def test_score_is_relative_and_the_threshold_inclusive(self):
        # One input of 1 and two hidden layers: the activations are the weights themselves.
        first = np.array([[0.05 / 2.975, 1, 1]])  # normalised score of unit 0: 0.025
        exact = np.array([[0.0, 1, 1]])
        for weights, expected in ((first * [[.99, 1, 1]], [True, False, False]),
                                  (first * [[1.01, 1, 1]], [False] * 3), (exact, [True, False, False]),
                                  (exact * 0, [True] * 3), (exact * 0 + 1e-30, [False] * 3)):
            layers = [(weights, np.zeros(3)), (np.eye(3), np.zeros(3)), (np.ones((3, 2)), np.zeros(2))]
            with np.errstate(all="raise"):  # a silent layer never divides by zero
                masks = brain._dormant(layers, np.ones((4, 1)))
            self.assertEqual([m.tolist() for m in masks], [expected] * 2)
        with mock.patch.object(brain, "REDO_TAU", 0.5):  # scores 0.5, 1.5 without any rounding
            layers = [(np.array([[1.0, 3.0]]), np.zeros(2)), (np.ones((2, 1)), np.zeros(1))]
            self.assertEqual(brain._dormant(layers, np.ones((4, 1)))[0].tolist(), [True, False])

    def test_only_the_parameters_of_dormant_neurons_change(self):
        agent = self.sleeper()
        before = snapshot(agent)[0]
        rng, dims = json.dumps(agent.rng.bit_generator.state), (154, 128, 64, 7)
        real, drawn_obs = brain._dormant, []
        with mock.patch.object(brain, "_he", wraps=brain._he) as he, mock.patch.object(
                brain, "_dormant", side_effect=lambda layers, obs: drawn_obs.append(obs.copy()) or real(layers, obs)):
            agent._recycle()
        self.assertEqual([call.args[1:] for call in he.call_args_list], [(154, 2), (152, 1)])
        incoming, outgoing = (brain._layers(np.zeros(agent._theta.size, bool), dims, 24) for _ in range(2))
        for i, units in enumerate((self.FIRST, self.SECOND)):
            incoming[i][0][:, units] = True
            outgoing[i + 1][0][units] = True
        flat = lambda layers: np.concatenate([a.ravel() for layer in layers for a in layer])
        fresh, silent = flat(incoming), flat(outgoing)
        bias = np.zeros(agent._theta.size, bool)
        for (_, b), units in zip(brain._layers(bias, dims, 24), (self.FIRST, self.SECOND)):
            b[units] = True
        touched = fresh | silent | bias
        self.assertTrue((fresh & silent).any())  # two sleepers in a row: zero wins
        self.assertFalse(agent._theta[silent | bias].any())
        drawn = fresh & ~silent
        self.assertTrue((agent._theta[drawn] != before["online"][drawn]).all())
        np.testing.assert_array_equal(agent._theta[~touched], before["online"][~touched])
        for moment, value in ((agent._m, 1), (agent._v, 2)):
            self.assertFalse(moment[touched].any())
            self.assertTrue((moment[~touched] == value).all())
        # The 24 recalled values are no neurons: only the recycled destination gets new ones.
        recall = agent._online[1][0][128:]
        old = brain._layers(before["online"], dims, 24)[1][0][128:]
        np.testing.assert_array_equal(np.delete(recall, 5, axis=1), np.delete(old, 5, axis=1))
        self.assertTrue((recall[:, 5] != old[:, 5]).all() and recall[:, 5].all())
        for name in ("target", "obs", "priorities"):
            np.testing.assert_array_equal(snapshot(agent)[0][name], before[name])
        self.assertEqual((agent._adam_t, json.dumps(agent.rng.bit_generator.state)), (0, rng))
        self.assertEqual((len(drawn_obs), len(drawn_obs[0])), (2, 1024))
        np.testing.assert_array_equal(*drawn_obs)  # before and after: the very same draw
        after = [int(mask.sum()) for mask in brain._dormant(agent._online, drawn_obs[0])]
        last = agent.recycling()["last"]
        self.assertEqual([row.pop("after") for row in last["layers"]], after)
        self.assertEqual(last, dict(update=0, sample=1024, recycled=3, layers=[
            dict(size=128, before=2, recycled=2), dict(size=64, before=1, recycled=1)]))
        self.assertEqual((agent.recycling()["checks"], agent.recycling()["total"]), (1, 3))

    def test_new_weights_follow_the_initial_law_and_the_seed(self):
        agent = Brain(154, 7, seed=1, capacity=300)
        for item in transitions(2, 154, 7, 300):
            agent.learn(*item)
        agent._online[0][1][:] = agent._online[1][1][:] = -1000  # both layers silent
        twin = Brain(154, 7, seed=1, capacity=300)
        with tempfile.TemporaryDirectory() as directory:
            agent.save(os.path.join(directory, "x"))
            twin.load(os.path.join(directory, "x"))
        agent._recycle()
        twin._recycle()
        np.testing.assert_array_equal(agent._theta, twin._theta)
        self.assertAlmostEqual(float(agent._online[0][0].std()), math.sqrt(2 / 154), delta=0.003)
        self.assertFalse(agent._online[1][0][:128].any())
        self.assertAlmostEqual(float(agent._online[1][0][128:].std()), math.sqrt(2 / 152), delta=0.01)
        self.assertFalse(agent._online[2][0].any())
        last = agent.recycling()["last"]  # a short memory is read whole
        self.assertEqual((last["sample"], last["recycled"]), (300, 192))
        self.assertLess(last["layers"][0]["after"], 40)  # as many as in any new network

    def test_the_sample_is_uniform_without_repeats(self):
        agent = self.sleeper()
        agent._priorities[:] = 1e-6
        agent._priorities[0] = 1e6
        seen = []
        real = brain._dormant
        with mock.patch.object(brain, "_dormant", side_effect=lambda l, obs: seen.append(obs) or real(l, obs)):
            agent._recycle()
        self.assertIs(seen[0], seen[1])  # measured again on the very same observations
        self.assertEqual(len(np.unique(seen[0], axis=0)), 1024)

    def test_every_period_after_adam_and_before_the_target(self):
        calls, options = [], {**SMALL, "train_every": 1, "sync_every": 4}
        with mock.patch.object(brain, "REDO_EVERY", 4):
            for redo in (True, False):
                agent = Brain(12, 4, seed=1, redo=redo, **options)
                self.assertEqual(agent.recycling()["next"], 4 if redo else None)
                def recycle(real=agent._recycle, agent=agent):
                    calls.append((agent._updates, agent._adam_t))
                    agent._online[0][1][2] = -1000
                    self.assertFalse(np.array_equal(agent._theta, agent._target_theta))
                    real()
                    calls.append(agent._theta.copy())
                with mock.patch.object(agent, "_recycle", recycle):
                    for item in transitions(2, 12, 4, 19 + 9):
                        agent.learn(*item)
                self.assertEqual(agent._updates, 9)
        self.assertEqual([calls[0], calls[2], len(calls)], [(4, 4), (8, 8), 4])
        self.assertFalse(agent.recycling()["enabled"] or agent.recycling()["checks"])

    def test_the_target_takes_the_recycled_weights(self):
        with mock.patch.object(brain, "REDO_EVERY", 5):
            agent = Brain(12, 4, seed=1, **{**SMALL, "train_every": 1})
            agent._online[0][1][2] = -1000
            for item in transitions(2, 12, 4, 24):
                agent.learn(*item)
        self.assertEqual((agent._updates, agent.recycling()["last"]["update"]), (5, 5))
        self.assertGreater(agent.recycling()["total"], 0)
        np.testing.assert_array_equal(agent._target_theta, agent._theta)

    def test_without_dormant_neurons_nothing_differs(self):
        with mock.patch.object(brain, "REDO_EVERY", 5), mock.patch.object(brain, "REDO_TAU", -1):
            one, two = (Brain(12, 4, seed=1, redo=redo, **SMALL) for redo in (True, False))
            self.assertEqual(drive(one, 2, 200), drive(two, 2, 200))
        self.assertGreater(one.recycling()["checks"], 10)
        self.assertEqual(one.recycling()["total"], 0)
        np.testing.assert_array_equal(one._theta, two._theta)

    def test_resume_is_exact_across_recycling(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(brain, "REDO_EVERY", 7), \
                mock.patch.object(brain, "REDO_TAU", 0.4):  # a high bar, so that recycling is frequent
            path = os.path.join(directory, "x")
            for steps in (47, 48, 49, 137):  # around a period
                one = Brain(12, 4, seed=1, **SMALL)
                drive(one, 2, steps)
                one.save(path)
                two = Brain(12, 4, seed=99, **SMALL)
                drive(two, 5, 70)
                two.load(path)
                self.assertEqual(snapshot(one)[1], snapshot(two)[1])
                start = one.recycling()["total"]
                self.assertEqual(drive(one, 3, 150), drive(two, 3, 150))
                self.assertGreater(one.recycling()["total"], start)
                self.assertSameState(snapshot(one), snapshot(two))

    def test_files_without_redo_and_new_lives_start_afresh(self):
        with tempfile.TemporaryDirectory() as directory:
            path, light = (os.path.join(directory, name) for name in "xy")
            agent = self.sleeper()
            fresh = Brain(154, 7, seed=1).recycling()
            agent._recycle()
            agent.save(path)
            agent.save_policy(light)
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            meta = json.loads(str(arrays.pop("meta")))
            del meta["redo"]  # as V3.2 wrote it
            write_npz(path, meta, arrays)
            state = snapshot(agent)
            for restart in (lambda: agent.load(path), lambda: agent.load(light),
                            lambda: agent.adopt(Policy.load(light))):
                agent._recycle()
                restart()
                self.assertEqual(agent.recycling(), fresh)
                np.testing.assert_array_equal(agent._theta, state[0]["online"])

    def test_an_empty_memory_recycles_nothing(self):
        agent = Brain(12, 4, seed=1, **SMALL)
        before, state = agent._theta.copy(), agent._redo_rng.bit_generator.state
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            agent._recycle()
        redo = agent.recycling()
        self.assertEqual((redo["checks"], redo["total"], redo["last"]), (0, 0, None))
        np.testing.assert_array_equal(agent._theta, before)
        self.assertEqual(agent._redo_rng.bit_generator.state, state)

    def test_a_file_without_redo_recycles_alike_whatever_the_seed(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(brain, "REDO_EVERY", 7), \
                mock.patch.object(brain, "REDO_TAU", 0.4):
            path = os.path.join(directory, "x")
            source = Brain(12, 4, seed=1, **SMALL)
            drive(source, 2, 90)
            source.save(path)
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            meta = json.loads(str(arrays.pop("meta")))
            del meta["redo"]
            write_npz(path, meta, arrays)
            one, two = Brain(12, 4, seed=5, **SMALL), Brain(12, 4, seed=6, **SMALL)
            drive(two, 8, 120)  # its own generators have moved, and it has recycled
            self.assertGreater(two.recycling()["total"], 0)
            one.load(path)
            two.load(path)
            self.assertEqual(drive(one, 3, 150), drive(two, 3, 150))
            self.assertGreater(one.recycling()["total"], 0)
            self.assertSameState(snapshot(one), snapshot(two))
            other = dict(meta, rng=np.random.default_rng(3).bit_generator.state)
            write_npz(path, other, arrays)
            two.load(path)
            one.load(path)
            self.assertEqual(one._redo_rng.bit_generator.state, two._redo_rng.bit_generator.state)

    def test_choice_of_the_process_survives_a_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "x")
            Brain(12, 4, **SMALL).save(path)
            agent = Brain(12, 4, redo=False, **SMALL)
            agent.load(path)
            self.assertFalse(agent.redo)


def read_bytes(path):
    with open(path, "rb") as file:
        return file.read()


class SnapshotTests(StateAssertions):
    """Brain.snapshot(): written later, while learn() goes on."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.path = os.path.join(self.directory, "late")
        self.reference = os.path.join(self.directory, "reference")

    def agent(self, steps, **options):
        agent = Brain(12, 4, seed=1, **{**SMALL, **options})
        drive(agent, 2, steps)
        return agent

    def write_while(self, snapshot, meanwhile):
        """snapshot.write(), with `meanwhile()` run before any observation is read."""
        real, pending = brain._stream, [meanwhile]

        def stream(member, live, kept):
            while pending:
                pending.pop()()
            real(member, live, kept)

        with mock.patch.object(brain, "_stream", stream), \
                mock.patch.object(brain, "CHUNK", 3 * 48):  # three rows: many chunks
            snapshot.write(self.path)

    def test_file_is_the_instant_of_the_snapshot_while_learning_goes_on(self):
        for label, steps, margin, during in (
                ("full, wrapping", 137, 20, 20), ("full, all copied", 137, 50, 170),
                ("filling up and wrapping", 40, 25, 25), ("room to spare", 40, 3, 10),
                ("empty", 0, 0, 50), ("exactly full", 50, 7, 7)):
            with self.subTest(label):
                agent = self.agent(steps)
                agent.save(self.reference)
                expected = snapshot(agent)
                taken = agent.snapshot(margin)
                copied = sum(len(rows) for _, rows in taken._kept["obs"])
                self.assertEqual(copied, sum(
                    (agent._cursor + k) % 50 < agent._count for k in range(min(margin, 50))))
                self.write_while(taken, lambda: drive(agent, 3, during))
                self.assertEqual(read_bytes(self.path), read_bytes(self.reference))
                restored = Brain(12, 4, seed=9, **SMALL)
                restored.load(self.path)
                self.assertSameState(expected, snapshot(restored))

    def test_another_thread_writes_while_this_one_learns(self):
        agent = self.agent(5000, capacity=4000, warmup=4000, train_every=8)
        agent.save(self.reference)
        taken = agent.snapshot(margin=2000)
        writer = threading.Thread(target=taken.write, args=(self.path,))
        with mock.patch.object(brain, "CHUNK", 4096):
            writer.start()
            stream = transitions(3, 12, 4, 2000)
            for item in stream:
                agent.learn(*item)
                if not writer.is_alive():
                    break
            writer.join()
        self.assertEqual(read_bytes(self.path), read_bytes(self.reference))

    def test_learning_past_the_margin_or_replacing_the_memory_voids_it(self):
        other = self.agent(60)
        other.save(self.reference)
        for label, steps, margin, during, message in (
                ("full", 137, 5, lambda a: drive(a, 3, 6), "stored 6 .* allows 5"),
                ("filling up", 40, 12, lambda a: drive(a, 3, 13), "stored 13 .* allows 12"),
                ("room to spare", 40, 3, lambda a: drive(a, 3, 11), "stored 11 .* allows 10"),
                ("load", 40, 50, lambda a: a.load(self.reference), "replaced"),
                ("adopt", 40, 50, lambda a: a.adopt(other.policy()), "replaced")):
            for moment in ("during the write", "before it"):
                with self.subTest(label, moment=moment):
                    agent = self.agent(steps)
                    agent.save(self.path)
                    before, files = read_bytes(self.path), sorted(os.listdir(self.directory))
                    taken = agent.snapshot(margin)
                    if moment == "before it":
                        during(agent)
                    with self.assertRaisesRegex(brain.SnapshotExpired, message) as caught:
                        self.write_while(taken, (lambda: None) if moment == "before it"
                                         else lambda: during(agent))
                    self.assertIsInstance(caught.exception, OSError)
                    self.assertEqual(read_bytes(self.path), before)
                    self.assertEqual(sorted(os.listdir(self.directory)), files)

    def test_refused_load_voids_nothing_and_margin_is_validated(self):
        agent = self.agent(137)
        agent.save(self.reference)
        taken = agent.snapshot(0)
        with self.assertRaises(Incompatible):
            agent.adopt(Brain(14, 4, **SMALL).policy())
        with self.assertRaises(FileNotFoundError):
            agent.load(os.path.join(self.directory, "absent"))
        taken.write(self.path)
        self.assertEqual(read_bytes(self.path), read_bytes(self.reference))
        for bad in (-1, 1.5, None):
            with self.assertRaisesRegex(ValueError, "margin"):
                agent.snapshot(bad)

    def test_observations_are_compressed_and_uncompressed_files_still_load(self):
        agent = self.agent(137)
        agent.save(self.path)
        with zipfile.ZipFile(self.path) as archive:
            packed = [entry.filename for entry in archive.infolist()
                      if entry.compress_type != zipfile.ZIP_STORED]
        self.assertEqual(packed, ["obs.npy", "next_obs.npy"])
        with np.load(self.path) as data:
            arrays = {name: data[name] for name in data.files}
        meta = json.loads(str(arrays.pop("meta")))
        write_npz(self.reference, meta, arrays)  # as V3.3 wrote it
        restored = Brain(12, 4, seed=9, **SMALL)
        restored.load(self.reference)
        self.assertSameState(snapshot(agent), snapshot(restored))


def flip_observations(batch):
    """A stand-in mirror: reversed values; a first value above 0.7 has no mirror image."""
    batch = np.asarray(batch)
    return batch[:, ::-1].copy(), batch[:, 0] <= 0.7


SWAP = np.array([1, 0, 3, 2])


class MirrorTests(StateAssertions):
    def test_no_effect_without_a_mirror_or_with_an_identity(self):
        identity = (lambda x: (x.copy(), np.ones(len(x), bool))), np.arange(4)
        plain, same = (Brain(12, 4, seed=1, mirror=mirror, **SMALL) for mirror in (None, identity))
        self.assertEqual(drive(plain, 2, 200), drive(same, 2, 200))
        self.assertSameState(snapshot(plain), snapshot(same))

    def test_half_of_the_valid_rows_are_mirrored_and_never_the_others(self):
        agent = Brain(12, 4, seed=1, mirror=(flip_observations, SWAP),
                      **{**SMALL, "batch_size": 64})
        for item in transitions(2, 12, 4, 50):
            agent.learn(*item)
        stored = [array.copy() for array in (agent._obs, agent._next_obs, agent._actions)]
        batches, used, targets = [], [], agent._targets
        sample, loss = agent._sample, brain._loss_and_grad
        with mock.patch.object(agent, "_sample",
                               lambda beta: batches.append(sample(beta)) or batches[-1]), \
                mock.patch.object(agent, "_targets",
                                  lambda *args: used.append([args[1].copy()]) or targets(*args)), \
                mock.patch.object(brain, "_loss_and_grad", lambda layers, grads, obs, actions, *rest:
                                  used[-1].extend((obs.copy(), actions.copy()))
                                  or loss(layers, grads, obs, actions, *rest)):
            for _ in range(100):
                agent._train()
        flips = eligible = terminal_without_next = 0
        for (batch, _), (next_obs, obs, actions) in zip(batches, used):
            old_obs, old_next, old_actions = (array[batch] for array in stored)
            dones = agent._dones[batch]
            next_valid = flip_observations(old_next)[1]
            allowed = flip_observations(old_obs)[1] & (next_valid | dones)
            flipped = (obs != old_obs).any(axis=1)
            self.assertFalse((flipped & ~allowed).any())
            np.testing.assert_array_equal(obs, np.where(flipped[:, None], old_obs[:, ::-1], old_obs))
            np.testing.assert_array_equal(actions, np.where(flipped, SWAP[old_actions], old_actions))
            np.testing.assert_array_equal(next_obs, np.where(
                (flipped & ~dones)[:, None], old_next[:, ::-1], old_next))
            flips += flipped.sum()
            eligible += allowed.sum()
            terminal_without_next += (flipped & dones & ~next_valid).sum()
        self.assertAlmostEqual(flips / eligible, 0.5, delta=0.03)
        self.assertGreater(terminal_without_next, 0)
        for array, old in zip((agent._obs, agent._next_obs, agent._actions), stored):
            np.testing.assert_array_equal(array, old)

    def test_the_replay_draws_are_those_of_a_brain_without_mirror(self):
        plain, mirrored = (Brain(12, 4, seed=1, mirror=mirror, **SMALL)
                           for mirror in (None, (flip_observations, SWAP)))
        first, second = drive(plain, 2, 30), drive(mirrored, 2, 30)
        self.assertNotEqual(first, second)
        self.assertEqual(plain.rng.bit_generator.state, mirrored.rng.bit_generator.state)

    def test_resume_is_exact_and_files_without_mirror_state_load_alike(self):
        mirror = flip_observations, SWAP
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "x")
            one = Brain(12, 4, seed=1, mirror=mirror, **SMALL)
            drive(one, 2, 137)
            one.save(path)
            two = Brain(12, 4, seed=99, mirror=mirror, **SMALL)
            drive(two, 5, 70)
            two.load(path)
            self.assertEqual(drive(one, 3, 150), drive(two, 3, 150))
            self.assertSameState(snapshot(one), snapshot(two))
            self.assertEqual(one._mirror_rng.bit_generator.state,
                             two._mirror_rng.bit_generator.state)

            plain = Brain(12, 4, seed=1, **SMALL)
            drive(plain, 2, 90)
            plain.save(path)
            with np.load(path) as data:
                self.assertNotIn("mirror", json.loads(str(data["meta"])))
            three, four = (Brain(12, 4, seed=seed, mirror=mirror, **SMALL) for seed in (5, 6))
            drive(four, 8, 90)
            three.load(path)
            four.load(path)
            self.assertEqual(drive(three, 3, 100), drive(four, 3, 100))
            self.assertSameState(snapshot(three), snapshot(four))

            one.save(path)
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            meta = json.loads(str(arrays.pop("meta")))
            write_npz(path, {**meta, "mirror": {"rng": {"bit_generator": "nope"}}}, arrays)
            with self.assertRaisesRegex(ValueError, "cannot load checkpoint"):
                two.load(path)

    def test_a_bad_mirror_is_refused(self):
        for permutation in (np.arange(3), [0, 0, 1, 2], np.arange(4.0), [1, 2, 3, 4]):
            with self.assertRaisesRegex(ValueError, "mirror"):
                Brain(12, 4, mirror=(flip_observations, permutation), **SMALL)
        with self.assertRaisesRegex(ValueError, "mirror"):
            Brain(12, 4, mirror=(None, SWAP), **SMALL)


class BatchAndLightFileTests(unittest.TestCase):
    def test_values_are_the_q_of_act_without_any_draw(self):
        agent = Brain(30, 4, seed=1, **SMALL)
        drive(agent, 2, 80)
        batch = np.random.default_rng(0).uniform(-1, 1, (20, 30)).astype(np.float32)
        longer = np.concatenate((batch, np.full((20, 3), 7, np.float32)), axis=1)
        for network, given in ((agent, batch), (agent.policy(), batch), (agent.policy(), longer)):
            state = json.dumps(network.rng.bit_generator.state)
            q = network.values(given)
            self.assertEqual((q.shape, json.dumps(network.rng.bit_generator.state)), ((20, 4), state))
            np.testing.assert_allclose(q, [agent.act(obs, 0.0)[1] for obs in batch], rtol=1e-5,
                                       atol=1e-6)
            self.assertEqual(network.values(given[:0]).shape, (0, 4))
        nan = batch.copy()
        nan[3, 4] = np.nan
        for network, bad in ((agent, batch[0]), (agent, longer), (agent, nan),
                             (agent.policy(), batch[:, :29]), (agent.policy(), nan)):
            with self.assertRaisesRegex(ValueError, "observations"):
                network.values(bad)

    def test_policy_save_writes_what_save_policy_writes(self):
        agent = Brain(30, 4, seed=1, **SMALL)
        drive(agent, 2, 80)
        with tempfile.TemporaryDirectory() as directory:
            first, second = (os.path.join(directory, name) for name in "ab")
            frozen = agent.policy()
            agent.save_policy(first, {"wins": 7})
            drive(agent, 3, 40)  # the copy is frozen: it can be written later, elsewhere
            writer = threading.Thread(target=frozen.save, args=(second, {"wins": 7}))
            writer.start()
            writer.join()
            self.assertEqual(read_bytes(first), read_bytes(second))
            for info in ([1], {"x": float("nan")}):
                with self.assertRaisesRegex(ValueError, "info"):
                    frozen.save(second, info)
            old = os.path.join(directory, "v1")
            version_1_file(old)
            with self.assertRaisesRegex(Incompatible, "version 1"):
                Policy.load(old).save(second)


def write_npz(path, meta, arrays):
    with open(path, "wb") as file:
        np.savez(file, meta=np.array(json.dumps(meta)), **arrays)


def version_1_file(path):
    """A checkpoint of the previous format: plain 105 -> 128 -> 64 -> 13, no skip."""
    second = 105 * 128 + 128
    output = second + 128 * 64 + 64
    count = output + 64 * 13 + 13
    online = np.zeros(count, np.float32)
    online[3 * 128 + 0] = 1                # input 3 -> first layer unit 0
    online[second + 0 * 64 + 5] = 1        # unit 0 -> second layer unit 5
    online[output + 5 * 13 + 2] = 1        # unit 5 -> action 2
    meta = {
        "format": "lethal-neuro-blaze-brain", "version": 1, "size": 105, "actions": 13,
        "hidden": [128, 64], "capacity": 20000, "count": 3, "cursor": 3, "seen": 3,
        "updates": 0, "batch_size": 64, "train_every": 4, "warmup": 500,
        "sync_every": 500, "lr": 0.0005, "gamma": 0.99,
        "rng": np.random.default_rng(0).bit_generator.state,
    }
    arrays = {
        "online": online, "target": online.copy(),
        "adam_m": np.zeros(count, np.float32), "adam_v": np.zeros(count, np.float32),
        "obs": np.full((3, 105), 0.25, np.float32),
        "next_obs": np.full((3, 105), 0.75, np.float32),
        "actions": np.array([0, 7, 12], np.int64),
        "rewards": np.array([1, 0, -1], np.float32),
        "dones": np.array([False, False, True], np.bool_),
    }
    write_npz(path, meta, arrays)
    return meta, arrays


class Corridor:
    """Walk to the far end; the right action differs per cell and only the end pays.

    A wrong action steps back one cell. From cell 0 the goal is seven right moves
    away, so its reward has to be bootstrapped back through every cell.
    """

    LENGTH, ACTIONS, LIMIT = 8, 3, 20
    CORRECT = (2, 0, 1, 1, 2, 0, 2)
    GOAL_REWARD, STEP_REWARD = 0.99, -0.01
    OPTIMUM = GOAL_REWARD + (LENGTH - 2) * STEP_REWARD  # six steps, then the goal

    def __init__(self, codes):
        self.codes = codes

    def reset(self, start=0):
        self.position, self.steps = start, 0
        return self.codes[start]

    def step(self, action):
        self.steps += 1
        right = action == self.CORRECT[self.position]
        self.position = self.position + 1 if right else max(self.position - 1, 0)
        goal = self.position == self.LENGTH - 1
        reward = self.GOAL_REWARD if goal else self.STEP_REWARD
        return self.codes[self.position], reward, goal, goal or self.steps >= self.LIMIT


def greedy_return(agent, env):
    obs, total, over = env.reset(), 0.0, False
    while not over:
        obs, reward, _, over = env.step(agent.act(obs, 0.0)[0])
        total += reward
    return total


def random_return(seed, env, episodes=500):
    rng, total = np.random.default_rng(seed), 0.0
    for _ in range(episodes):
        env.reset()
        over = False
        while not over:
            _, reward, _, over = env.step(int(rng.integers(env.ACTIONS)))
            total += reward
    return total / episodes


def train(agent, env, steps, starts):
    """Epsilon-greedy training with exploring starts; returns (goals, episodes).

    Starting only at cell 0, a random policy reaches the goal in about 1.5 % of
    episodes and the replay memory holds almost no reward. Starting each training
    episode at a random cell makes the goal common. Evaluation starts at cell 0.
    """
    def begin():
        return env.reset(int(starts.integers(env.LENGTH - 1)))

    obs, goals, episodes = begin(), 0, 0
    for step in range(steps):
        epsilon = max(0.1, 1.0 - step / (0.6 * steps))
        action = agent.act(obs, epsilon)[0]
        next_obs, reward, goal, over = env.step(action)
        # Hitting the step limit is not terminal: the value of the state goes on.
        agent.learn(obs, action, reward, next_obs, goal)
        goals += goal
        episodes += over
        obs = begin() if over else next_obs
    return goals, episodes


LEARNING_OPTIONS = dict(capacity=4000, batch_size=32, lr=brain.LEARNING_RATE, gamma=0.95,
                        warmup=100, train_every=2, sync_every=100)
LEARNING_STEPS = {8: 6000, 600: 6000}
PASS_SCORE = 0.9  # share of the gap between the random return and the optimum


def run_corridor(size, seed, **overrides):
    """One training run, fully determined by (size, seed, overrides)."""
    if size == 8:
        codes = np.eye(8, dtype=np.float32)
    else:
        codes = np.random.default_rng(100 + seed).random((8, size), np.float32)
    env = Corridor(codes)
    agent = Brain(size, env.ACTIONS, seed=seed, **{**LEARNING_OPTIONS, **overrides})
    before = greedy_return(agent, env)
    goals, episodes = train(agent, env, LEARNING_STEPS[size], np.random.default_rng(seed))
    after = greedy_return(agent, env)
    baseline = random_return(seed, env)

    def score(value):
        return (value - baseline) / (env.OPTIMUM - baseline)

    return dict(seed=seed, random=baseline, before=before, after=after, score=score(after),
                score_before=score(before), goal_rate=goals / episodes)


class LearningTests(unittest.TestCase):
    """Pass criterion: every seed 0..N-1 closes at least 90 % of random -> optimum."""

    def check(self, label, size, seeds):
        print(f"\n{label}: optimum {Corridor.OPTIMUM:+.3f}, pass score {PASS_SCORE}, "
              f"{LEARNING_STEPS[size]} steps, seeds 0..{seeds - 1}")
        results = [run_corridor(size, seed) for seed in range(seeds)]
        for r in results:
            print(f"  seed {r['seed']}: random {r['random']:+.3f}  before {r['before']:+.3f}  "
                  f"after {r['after']:+.3f}  score {r['score']:.3f}  "
                  f"training episodes reaching goal {r['goal_rate']:.0%}")
        for r in results:
            with self.subTest(seed=r["seed"]):
                self.assertGreaterEqual(r["score"], PASS_SCORE)
                self.assertLess(r["score_before"], PASS_SCORE)

    def test_perfect_policy_earns_the_optimum(self):
        env = Corridor(np.eye(8, dtype=np.float32))
        env.reset()
        total = sum(env.step(action)[1] for action in Corridor.CORRECT)
        self.assertAlmostEqual(total, Corridor.OPTIMUM)
        self.assertAlmostEqual(Corridor.OPTIMUM, 0.93)

    def test_learns_corridor(self):
        self.check("corridor, one-hot size 8", 8, 5)

    def test_learns_corridor_with_size_600_observations(self):
        self.check("corridor, dense size 600", 600, 3)

    def test_learns_corridor_through_nstep(self):
        """The real pipeline: n-step transitions, cut() when the step limit ends an episode."""
        env = Corridor(np.eye(8, dtype=np.float32))
        for seed in range(3):
            with self.subTest(seed=seed):
                agent = Brain(8, env.ACTIONS, seed=seed, **LEARNING_OPTIONS)
                memory, starts = NStep(3, 0.95), np.random.default_rng(seed)
                obs = env.reset(int(starts.integers(env.LENGTH - 1)))
                for step in range(6000):
                    action = agent.act(obs, max(0.1, 1.0 - step / 3600))[0]
                    next_obs, reward, goal, over = env.step(action)
                    ready = memory.push(0, obs, action, reward, next_obs, goal)
                    if over and not goal:
                        ready += memory.cut(0)
                    for item in ready:
                        agent.learn(*item)
                    obs = env.reset(int(starts.integers(env.LENGTH - 1))) if over else next_obs
                self.assertAlmostEqual(greedy_return(agent, env), Corridor.OPTIMUM)

    def test_corridor_needs_bootstrapping(self):
        print("\ncontrol with gamma=0 (no bootstrapping), same training, seeds 0..4")
        results = [run_corridor(8, seed, gamma=0.0) for seed in range(5)]
        print("  greedy returns from cell 0:", [round(r["after"], 3) for r in results])
        for r in results:
            self.assertLess(r["score"], PASS_SCORE)


class NStepTests(unittest.TestCase):
    @staticmethod
    def step(memory, key, i, reward, done=False, trajectory=0):
        """Step i of a trajectory: the arrays say which trajectory and time they belong to."""
        return memory.push(key, [trajectory, i], i % 3, reward, [trajectory, i + 1], done)

    @staticmethod
    def plain(items):
        return [(obs.tolist(), action, reward, next_obs.tolist(), done, discount)
                for obs, action, reward, next_obs, done, discount in items]

    def test_sums_match_hand_computed_values(self):
        memory = NStep(3, 0.5)
        out = [self.plain(self.step(memory, "a", i, reward, i == 4))
               for i, reward in enumerate((1, 2, 4, 8, 16))]
        self.assertEqual(out, [
            [], [],
            [([0, 0], 0, 3.0, [0, 3], False, 0.125)],       # 1 + 2/2 + 4/4
            [([0, 1], 1, 6.0, [0, 4], False, 0.125)],       # 2 + 4/2 + 8/4
            [([0, 2], 2, 12.0, [0, 5], True, 0.125),        # 4 + 8/2 + 16/4
             ([0, 3], 0, 16.0, [0, 5], True, 0.25),         # 8 + 16/2
             ([0, 4], 1, 16.0, [0, 5], True, 0.5)],
        ])
        self.assertEqual(memory.cut(), [])

    def test_cut_flushes_partial_windows_as_non_terminal(self):
        memory = NStep(3, 0.5)
        self.step(memory, "a", 0, 1)
        self.step(memory, "a", 1, 2)
        self.step(memory, "b", 0, 4, trajectory=1)
        self.assertEqual(memory.cut("absent"), [])
        self.assertEqual(self.plain(memory.cut("a")), [
            ([0, 0], 0, 2.0, [0, 2], False, 0.25), ([0, 1], 1, 2.0, [0, 2], False, 0.5)])
        self.assertEqual(memory.cut("a"), [])
        self.step(memory, "c", 0, 8, trajectory=2)
        self.assertEqual(self.plain(memory.cut()), [
            ([1, 0], 0, 4.0, [1, 1], False, 0.5), ([2, 0], 0, 8.0, [2, 1], False, 0.5)])
        self.assertEqual(memory.cut(), [])
        # The next step under a cut key starts a new window, with nothing left over.
        self.assertEqual(self.step(memory, "a", 0, 1, True, trajectory=9)[0][2], 1.0)

    def test_default_horizon_and_single_step(self):
        memory = NStep()
        self.assertEqual((memory.n, memory.gamma), (3, brain.GAMMA))
        single = NStep(1, 0.9)
        self.assertEqual(self.plain(self.step(single, 0, 0, 2.0)),
                         [([0, 0], 0, 2.0, [0, 1], False, 0.9)])

    def test_never_mixes_trajectories_or_keys(self):
        """Random episodes on several keys, ended or cut at random, interleaved."""
        for n in (1, 2, 3, 5):
            with self.subTest(n=n):
                rng = np.random.default_rng(n)
                memory = NStep(n, 0.9)
                logs, fed, got, current = {}, {}, {}, {}
                trajectories = 0
                for _ in range(2000):
                    key = int(rng.integers(4))
                    if key not in current:
                        current[key], trajectories = trajectories, trajectories + 1
                        logs[current[key]] = []
                        fed.setdefault(key, [])
                        got.setdefault(key, [])
                    trajectory = current[key]
                    log = logs[trajectory]
                    reward, fate = float(rng.normal()), rng.random()
                    fed[key].append((trajectory, len(log)))
                    log.append(reward)
                    got[key] += self.step(memory, key, len(log) - 1, reward, fate < 0.1,
                                          trajectory)
                    if 0.1 <= fate < 0.2:
                        got[key] += memory.cut(key)
                    if fate < 0.2:
                        del current[key]
                        logs[trajectory] = (log, fate < 0.1)
                for item in memory.cut():
                    key = next(k for k, t in current.items() if t == item[0][0])
                    got[key].append(item)
                for trajectory in current.values():
                    logs[trajectory] = (logs[trajectory], False)
                for key, items in got.items():
                    # One output per step, in order, on its own key.
                    self.assertEqual([tuple(map(int, item[0])) for item in items], fed[key])
                    for obs, action, total, next_obs, done, discount in items:
                        trajectory, start = map(int, obs)
                        rewards, terminal = logs[trajectory]
                        end = int(next_obs[1])
                        self.assertEqual(int(next_obs[0]), trajectory)
                        self.assertEqual(end, min(start + n, len(rewards))
                                         if not done else len(rewards))
                        self.assertLessEqual(end - start, n)
                        self.assertEqual(done, terminal and end == len(rewards)
                                         and start + n >= len(rewards))
                        self.assertEqual(action, start % 3)
                        self.assertAlmostEqual(total, sum(
                            0.9 ** k * r for k, r in enumerate(rewards[start:end])))
                        self.assertAlmostEqual(discount, 0.9 ** (end - start))

    def test_arrays_are_copied_and_bad_steps_change_nothing(self):
        memory = NStep(3, 0.5)
        obs, next_obs = np.ones(4, np.float32), np.full(4, 2, np.float32)
        memory.push("a", obs, 1, 1.0, next_obs, False)
        obs[:] = next_obs[:] = -9
        bad = np.full(4, np.nan)
        for args in ((bad, 0, 0.0, obs), (obs, 0, 0.0, bad), (obs, -1, 0.0, obs),
                     (obs, 0, float("nan"), obs), (obs, 0, 0.0, obs[:3]),
                     (np.ones((2, 2)), 0, 0.0, np.ones((2, 2)))):
            with self.assertRaises(ValueError):
                memory.push("a", *args, False)
        self.assertEqual(self.plain(memory.cut()), [([1] * 4, 1, 1.0, [2] * 4, False, 0.5)])
        for n, gamma in ((0, 0.9), (3, 1.5), (3, float("nan"))):
            with self.assertRaises(ValueError):
                NStep(n, gamma)

    def test_output_feeds_learn(self):
        agent, memory = Brain(2, 3, **SMALL), NStep(3, 0.5)
        for i in range(5):
            for item in self.step(memory, 0, i, 1.0, i == 4):
                agent.learn(*item)
        self.assertEqual(agent._count, 5)
        np.testing.assert_array_equal(agent._rewards[:5], [1.75, 1.75, 1.75, 1.5, 1.0])
        np.testing.assert_array_equal(agent._discounts[:5], [0.125, 0.125, 0.125, 0.25, 0.5])


class ReplayTests(StateAssertions):
    OPTIONS = dict(hidden=(16, 8), capacity=64, batch_size=8, warmup=64, train_every=1)

    def filled(self, count=64, **options):
        agent = Brain(6, 3, **{**self.OPTIONS, **options})
        rng = np.random.default_rng(0)
        for i in range(count):
            agent._obs[i], agent._next_obs[i] = rng.random(6), rng.random(6)
            agent._rewards[i], agent._discounts[i] = rng.normal(), 0.5
        agent._actions[:count] = rng.integers(3, size=count)
        agent._priorities[:count] = rng.uniform(0.05, 3, count)
        agent._count = agent._seen = count
        agent._cursor = count % agent.capacity
        return agent

    def test_discount_is_stored_defaults_to_gamma_and_is_validated(self):
        agent = Brain(4, 2, gamma=0.5, **SMALL)
        x = np.ones(4)
        agent.learn(x, 0, 0, x, False)
        agent.learn(x, 0, 0, x, False, discount=0.125)
        np.testing.assert_array_equal(agent._discounts[:2], [0.5, 0.125])
        before = snapshot(agent)
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "discount"):
                agent.learn(x, 0, 0, x, False, discount=bad)
        self.assertSameState(before, snapshot(agent))
        rewards = np.ones(2, np.float32)
        next_obs = np.ones((2, 4), np.float32)
        value = agent._targets(rewards, next_obs, np.array([False, False]),
                               np.ones(2, np.float32)) - 1
        np.testing.assert_allclose(
            agent._targets(rewards, next_obs, np.array([False, True]),
                           np.array([0.25, 0.25], np.float32)), [1 + 0.25 * value[0], 1])

    def test_priorities_follow_the_capped_td_error(self):
        agent = self.filled()
        agent._rewards[3], agent._dones[3] = 1000, True  # far beyond the cap
        batch = np.arange(8)
        targets = agent._targets(agent._rewards[batch], agent._next_obs[batch],
                                 agent._dones[batch], agent._discounts[batch])
        q = brain._forward(agent._online, agent._obs[batch])[0]
        error = np.abs(q[batch, agent._actions[batch]] - targets)
        untouched = agent._priorities[8:].copy()
        with mock.patch.object(agent, "_sample", return_value=(batch, np.linspace(1, 4, 8))):
            loss = agent._train()
        np.testing.assert_allclose(agent._priorities[:8],
                                   (np.minimum(error, 10) + 1e-3) ** 0.6, rtol=1e-6)
        self.assertAlmostEqual(float(agent._priorities[3]), 10.001 ** 0.6, places=5)
        np.testing.assert_array_equal(agent._priorities[8:], untouched)
        huber = np.where(error <= 1, 0.5 * error ** 2, error - 0.5)
        self.assertAlmostEqual(loss / np.mean(np.linspace(0.25, 1, 8) * huber), 1, places=5)

    def test_new_transitions_get_the_current_maximum_priority(self):
        agent = Brain(4, 2, **{**SMALL, "warmup": 50})
        x = np.ones(4)
        agent.learn(x, 0, 0, x, False)
        self.assertEqual(agent._priorities[0], 1)
        agent._priorities[0] = 7
        agent.learn(x, 0, 0, x, False)
        self.assertEqual(agent._priorities[1], 7)

    def test_sampling_is_proportional_and_weights_undo_the_bias(self):
        agent = self.filled(batch_size=32)
        priorities = agent._priorities[:64].astype(np.float64)
        probability = priorities / priorities.sum()
        # Correlated with the priorities, so that uncorrected sampling would be biased.
        values = priorities + np.random.default_rng(1).normal(0, 0.3, 64)
        counts, estimate, rounds = np.zeros(64), 0.0, 4000
        for _ in range(rounds):
            batch, weights = agent._sample(1.0)  # raw weights, not yet normalised
            counts += np.bincount(batch, minlength=64)
            estimate += np.mean(weights * values[batch])
        np.testing.assert_allclose(counts / counts.sum(), probability, rtol=0.05, atol=5e-4)
        np.testing.assert_allclose(weights, 1 / (64 * probability[batch]), rtol=1e-6)
        self.assertAlmostEqual(estimate / rounds, values.mean(), delta=0.01)
        self.assertGreater(counts @ values / counts.sum() - values.mean(), 0.2)

    def test_alpha_zero_is_uniform(self):
        agent = self.filled(alpha=0.0)
        agent._priorities[:64] = 1
        for _ in range(100):
            agent._train()
        np.testing.assert_array_equal(agent._priorities[:64], np.ones(64))
        counts = np.zeros(64)
        for _ in range(2000):
            batch, weights = agent._sample(0.4)
            counts += np.bincount(batch, minlength=64)
            np.testing.assert_array_equal(weights, np.ones(8))
        np.testing.assert_allclose(counts, 250, rtol=0.2)

    def test_rare_rewarded_transitions_are_sampled_more_than_uniform(self):
        agent = Brain(16, 4, capacity=1000, batch_size=32, warmup=1000, train_every=1)
        rng = np.random.default_rng(0)
        rewarded = np.arange(1000) % 50 == 49  # 2 %
        for flag in rewarded:
            x = rng.random(16)
            agent.learn(x, int(rng.integers(4)), float(flag), x, True)
        drawn, sample = [], agent._sample
        with mock.patch.object(agent, "_sample",
                               lambda beta: drawn.append(sample(beta)) or drawn[-1]):
            for _ in range(400):
                agent._train()
        share = np.mean([rewarded[batch] for batch, _ in drawn])
        print(f"\nrewarded transitions: 2.0 % of memory, {share:.1%} of the samples")
        self.assertGreater(share, 0.05)

    def test_beta_is_annealed_from_updates(self):
        agent = self.filled()
        for updates, expected in ((0, 0.4), (25_000, 0.7), (50_000, 1.0), (90_000, 1.0)):
            agent._updates = updates
            agent._train()
            self.assertAlmostEqual(agent.stats["beta"], expected)

    def test_stats(self):
        agent = self.filled()
        self.assertEqual(agent.stats, dict.fromkeys(
            ("loss", "td_error", "grad_norm", "q_mean", "beta")))
        batch = np.arange(8)
        targets = agent._targets(agent._rewards[batch], agent._next_obs[batch],
                                 agent._dones[batch], agent._discounts[batch])
        chosen = brain._forward(agent._online, agent._obs[batch])[0][batch, agent._actions[batch]]
        with mock.patch.object(agent, "_sample", return_value=(batch, np.ones(8))):
            loss = agent._train()
        self.assertEqual(agent.stats["loss"], loss)
        self.assertAlmostEqual(agent.stats["td_error"], np.abs(chosen - targets).mean(), places=5)
        self.assertAlmostEqual(agent.stats["q_mean"], chosen.mean(), places=5)
        self.assertAlmostEqual(agent.stats["grad_norm"], np.linalg.norm(agent._grad), places=4)
        self.assertEqual(agent.stats["beta"], 0.4)
        self.assertTrue(all(type(value) is float for value in agent.stats.values()))

    def test_skipped_step_changes_neither_priorities_nor_weights(self):
        agent = self.filled()
        real = brain._loss_and_grad

        def overflow(layers, grads, *args):
            loss = real(layers, grads, *args)
            grads[0][0][0, 0] = np.inf
            return loss

        before = snapshot(agent)
        with mock.patch("brain._loss_and_grad", overflow):
            self.assertIsNone(agent._train())
        arrays, rest = snapshot(agent)
        for name in arrays:
            np.testing.assert_array_equal(arrays[name], before[0][name], err_msg=name)
        self.assertEqual(rest[:-1], before[1][:-1])  # only the random generator moved
        self.assertIsNone(agent.stats["loss"])

    def test_events_counts_rewarded_transitions(self):
        agent = Brain(4, 2, **{**SMALL, "capacity": 10, "warmup": 10})
        self.assertEqual(agent.events(), 0.0)
        rng = np.random.default_rng(0)
        x = np.ones(4)
        for _ in range(60):
            agent.learn(x, 0, float(rng.choice([0, 0, 1, -0.5, 1e-60])), x, False)
            expected = np.count_nonzero(agent._rewards[:agent._count]) / agent._count
            self.assertEqual(agent.events(), expected)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "events")
            agent.save(path)
            other = Brain(4, 2, **{**SMALL, "capacity": 10})
            other.load(path)
        self.assertEqual(other.events(), agent.events())
        self.assertGreater(agent.events(), 0)


class ExplainTests(unittest.TestCase):
    def check(self, agent, obs, explained, action):
        q = np.array(agent.act(obs, 0.0)[1])
        advantage, layers = explained["advantage"], explained["layers"]
        recall, inputs, biases = explained["recall"], explained["inputs"], explained["biases"]
        self.assertAlmostEqual(advantage, q[action] - q.mean(), places=4)
        self.assertEqual([len(layer) for layer in layers], list(agent.hidden))
        self.assertEqual((len(recall), len(inputs), len(biases)),
                         (agent.skip, agent.size, len(agent.hidden) + 1))
        self.assertAlmostEqual(advantage, biases[-2] + sum(layers[-1]), places=9)
        for i in range(len(agent.hidden) - 1):
            self.assertAlmostEqual(advantage, biases[i] + sum(layers[i]) + sum(recall), places=9)
        self.assertAlmostEqual(advantage, biases[-1] + sum(inputs), places=9)
        json.dumps(explained, allow_nan=False)

    def test_identities_hold_for_every_shape(self):
        rng = np.random.default_rng(0)
        for size, options in ((200, {}), (200, {"skip": 0}), (10, {}), (12, {"hidden": (16,)}),
                              (20, {"hidden": (12, 10, 8), "skip": 4})):
            with self.subTest(size=size, **options):
                agent = Brain(size, 5, **options)
                agent._theta += rng.normal(0, 0.05, agent._theta.size).astype(np.float32)
                for action in range(5):
                    obs = rng.uniform(-1, 1, size).astype(np.float32)
                    self.check(agent, obs, agent.explain(obs, action), action)

    def test_inputs_are_the_local_gradient_times_the_observation(self):
        rng = np.random.default_rng(1)
        agent = Brain(30, 4, hidden=(16, 8), skip=6)
        agent._theta += rng.normal(0, 0.05, agent._theta.size).astype(np.float32)
        x = rng.uniform(-1, 1, 30)

        def advantage(vector):
            q = brain._forward(agent._online, vector)[0]
            return q[2] - q.mean()

        explained = agent.explain(x, 2)
        x = x.astype(np.float32).astype(np.float64)
        numeric = np.array([(advantage(x + step) - advantage(x - step)) / 2e-6
                            for step in np.eye(30) * 1e-6])
        np.testing.assert_allclose(explained["inputs"], numeric * x, atol=1e-6)
        self.assertTrue(any(explained["recall"]))

    def test_policy_explains_a_longer_observation_and_bad_actions_are_refused(self):
        agent = Brain(30, 4)
        obs = np.random.default_rng(2).random(40, np.float32)
        explained = agent.policy().explain(obs, 1)
        self.assertEqual(explained, agent.explain(obs[:30], 1))
        for bad in (-1, 4, 1.5):
            with self.assertRaisesRegex(ValueError, "action"):
                agent.explain(obs[:30], bad)
        with self.assertRaisesRegex(ValueError, "obs"):
            agent.explain(obs, 1)


class PolicyTests(StateAssertions):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.full = os.path.join(self.directory, "full")
        self.light = os.path.join(self.directory, "light")

    def trained(self, seed=1):
        agent = Brain(30, 4, seed=seed, **SMALL)
        drive(agent, 2, 80)
        return agent

    def test_policy_is_a_frozen_copy(self):
        agent = self.trained()
        policy = agent.policy()
        obs = np.linspace(-1, 1, 30, dtype=np.float32)
        expected = agent.act(obs, 0.0)
        self.assertEqual(policy.act(obs), expected)
        self.assertFalse(policy.explored)
        self.assertEqual((policy.size, policy.actions, policy.hidden, policy.skip,
                          policy.seen, policy.updates, policy.version, policy.info),
                         (30, 4, (16, 8), 24, agent._seen, agent._updates, 2, {}))
        drive(agent, 3, 40)
        self.assertNotEqual(agent.act(obs, 0.0)[1], expected[1])
        self.assertEqual(policy.act(obs), expected)
        self.assertEqual(policy.act(np.append(obs, [np.nan, 5])), expected)
        self.assertEqual(len({policy.act(obs, 1.0)[0] for _ in range(100)}), 4)
        self.assertTrue(policy.explored)
        with self.assertRaisesRegex(ValueError, "at least 30"):
            policy.act(obs[:29])
        with self.assertRaisesRegex(ValueError, "epsilon"):
            policy.act(obs, 2)
        self.assertFalse(hasattr(policy, "learn"))
        for weights, bias in policy._online:
            for array in (weights, bias):
                with self.assertRaises(ValueError):
                    array[...] = 0

    def test_full_and_light_files_give_the_same_policy(self):
        agent = self.trained()
        agent.save(self.full)
        agent.save_policy(self.light, {"name": "gen 3", "wins": 7})
        read = []
        item = np.lib.npyio.NpzFile.__getitem__
        with mock.patch.object(np.lib.npyio.NpzFile, "__getitem__",
                               lambda data, key: read.append(key) or item(data, key)):
            from_full, from_light = Policy.load(self.full), Policy.load(self.light)
        self.assertEqual(set(read), {"meta", "online"})  # never the replay
        obs = np.linspace(-1, 1, 30, dtype=np.float32)
        self.assertEqual(from_full.act(obs), from_light.act(obs))
        self.assertEqual(from_full.digest, from_light.digest)
        self.assertEqual(from_full.digest, agent.policy().digest)
        self.assertRegex(from_full.digest, "^[0-9a-f]{16}$")
        self.assertNotEqual(from_full.digest, self.trained(seed=2).policy().digest)
        self.assertEqual((from_light.info, from_full.info), ({"name": "gen 3", "wins": 7}, {}))
        self.assertEqual((from_light.seen, from_light.updates), (agent._seen, agent._updates))

    def test_light_archive_is_small(self):
        Brain(200, 20).save_policy(self.light)
        kilobytes = os.path.getsize(self.light) / 1e3
        print(f"\nlight archive, size 200, 20 actions: {kilobytes:.0f} KB")
        self.assertLess(kilobytes, 160)

    def test_light_load_restarts_memory_and_optimiser(self):
        source = self.trained()
        source.save_policy(self.light)
        agent = self.trained(seed=5)
        generator = json.dumps(agent.rng.bit_generator.state)
        agent.load(self.light)
        np.testing.assert_array_equal(agent._theta, source._theta)
        np.testing.assert_array_equal(agent._target_theta, source._theta)
        for array in (agent._m, agent._v, agent._priorities):
            self.assertFalse(array.any())
        self.assertEqual((agent._count, agent._cursor, agent._adam_t, agent.events()),
                         (0, 0, 0, 0.0))
        self.assertEqual((agent._seen, agent._updates), (source._seen, source._updates))
        self.assertEqual(json.dumps(agent.rng.bit_generator.state), generator)
        self.assertIsNone(agent.stats["loss"])
        agent._updates = 100_000  # an old brain: Adam must still restart gently
        before = agent._theta.copy()
        for t in transitions(0, 30, 4, 200):
            previous = agent._theta.copy()
            if agent.learn(*t) is not None:
                break
        self.assertEqual(agent._count, SMALL["warmup"])
        self.assertLessEqual(np.abs(agent._theta - previous).max(), agent.lr * 1.001)
        self.assertFalse(np.array_equal(before, agent._theta))

    def test_bad_archives(self):
        agent = self.trained()
        agent.save_policy(self.light)
        with open(self.light, "rb") as file:
            raw = file.read()
        with np.load(self.light) as data:
            meta, online = json.loads(str(data["meta"])), data["online"]
        bad = os.path.join(self.directory, "bad")

        def content(value):
            with open(bad, "wb") as file:
                file.write(value)

        def rewrite(online=online, **changes):
            write_npz(bad, {**meta, **changes}, {"online": online})

        victim = self.trained(seed=3)
        state = snapshot(victim)
        cases = {
            "garbage": (lambda: content(b"nothing" * 50), False),
            "truncated": (lambda: content(raw[:len(raw) // 2]), False),
            "wrong format": (lambda: rewrite(format="other"), False),
            "bad shape": (lambda: rewrite(online=online[:-1]), False),
            "non-finite": (lambda: rewrite(online=online * np.nan), False),
            "bad counter": (lambda: rewrite(seen=-1), False),
            "future version": (lambda: rewrite(version=3), True),
        }
        for label, (make, incompatible) in cases.items():
            for load in (Policy.load, victim.load):
                with self.subTest(label, load=load.__qualname__):
                    make()
                    with self.assertRaisesRegex(ValueError, "cannot load checkpoint") as caught:
                        load(bad)
                    self.assertEqual(isinstance(caught.exception, Incompatible), incompatible)
                    self.assertSameState(state, snapshot(victim))
        for name, other in {"size": Brain(31, 4, **SMALL), "actions": Brain(30, 5, **SMALL),
                            "hidden": Brain(30, 4, **{**SMALL, "hidden": (8, 8)}),
                            "skip": Brain(30, 4, **{**SMALL, "skip": 0})}.items():
            with self.subTest(name):
                before = snapshot(other)
                with self.assertRaisesRegex(Incompatible, f"{name} mismatch"):
                    other.load(self.light)
                self.assertSameState(before, snapshot(other))
        for load in (Policy.load, victim.load):
            with self.assertRaises(FileNotFoundError):
                load(os.path.join(self.directory, "absent"))

    def test_save_policy_is_atomic_and_refuses_bad_info(self):
        agent = self.trained()
        for info in ([1], {"x": object()}, {"x": float("nan")}):
            with self.assertRaisesRegex(ValueError, "info"):
                agent.save_policy(self.light, info)
        self.assertEqual(os.listdir(self.directory), [])
        agent.save_policy(self.light)
        with open(self.light, "rb") as file:
            previous = file.read()
        with mock.patch("brain.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaises(OSError):
                agent.save_policy(self.light, {"new": 1})
        self.assertEqual(os.listdir(self.directory), ["light"])
        with open(self.light, "rb") as file:
            self.assertEqual(file.read(), previous)


class PerformanceTests(unittest.TestCase):
    def measure(self, size, actions):
        """Latency with a full replay and the default hyperparameters."""
        agent = Brain(size, actions, warmup=brain.CAPACITY)
        rng = np.random.default_rng(0)
        pool = rng.random((256, size), np.float32)
        for i in range(brain.CAPACITY - 1):
            agent.learn(pool[i % 256], i % actions, 0.1, pool[(i + 1) % 256], i % 100 == 0)

        def timed(call):
            start = time.perf_counter()
            result = call()
            return result, (time.perf_counter() - start) * 1000

        acts = [timed(lambda: agent.act(pool[i % 256], 0.05))[1] for i in range(500)]
        explains = [timed(lambda: agent.explain(pool[i % 256], i % actions))[1]
                    for i in range(500)]
        policy = agent.policy()
        frozen = [timed(lambda: policy.act(pool[i % 256]))[1] for i in range(500)]
        stored, trained = [], []
        for i in range(800):
            loss, elapsed = timed(lambda: agent.learn(
                pool[i % 256], i % actions, 0.1, pool[(i + 3) % 256], False))
            (stored if loss is None else trained).append(elapsed)

        def summary(samples):
            return (f"median {np.median(samples):.3f} ms, p99 {np.percentile(samples, 99):.3f} ms, "
                    f"max {max(samples):.3f} ms")

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "full.ckpt")
            _, save_ms = timed(lambda: agent.save(path))
            megabytes = os.path.getsize(path) / 1e6
            _, load_ms = timed(lambda: agent.load(path))
        replay = sum(array.nbytes for array in (agent._obs, agent._next_obs, agent._actions,
                                                agent._rewards, agent._dones)) / 1e6
        print(f"\nsize {size}, {actions} actions, OPENBLAS_NUM_THREADS="
              f"{os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}"
              f"\n  act:                  {summary(acts)}"
              f"\n  policy act:           {summary(frozen)}"
              f"\n  explain:              {summary(explains)}"
              f"\n  learn, store only:    {summary(stored)}"
              f"\n  learn, gradient step: {summary(trained)} ({len(trained)} steps)"
              f"\n  replay memory {replay:.1f} MB; full checkpoint {megabytes:.1f} MB, "
              f"save {save_ms:.0f} ms, load {load_ms:.0f} ms")
        self.assertTrue(math.isfinite(sum(agent.act(pool[0], 0)[1])))
        self.assertLess(np.median(acts), 20)
        self.assertLess(np.median(trained), 250)

    def test_latency_and_checkpoint_size_24(self):
        self.measure(24, 13)

    def test_latency_size_200_20_actions(self):
        self.measure(200, 20)

    def test_size_600_smoke(self):
        self.measure(600, 13)


if __name__ == "__main__":
    unittest.main()
