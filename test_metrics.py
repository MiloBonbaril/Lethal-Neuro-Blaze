import json
import timeit
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from arena import Frame, Player
from metrics import UNSCORED, Link, Meter, merge, report

DT = 1 / 60


def frame(x=0.5, bx=0.3, by=0.2, owner=1, phase=0, dir_x=0.0, dir_y=1.0, speed=2.0, alive=True):
    me = Player(0, x, 0.0, lives=1 if alive else 0)
    return Frame(me, (Player(1, 0.5, 0.75, team=1),), bx, by, owner, phase=phase, speed=speed, dir_x=dir_x, dir_y=dir_y)


def column(meter, steps, dt=DT, **change):
    """The ball flying straight up and down at x 0.3."""
    for _ in range(steps):
        meter.step(frame(**change), dt)


class ColumnTest(unittest.TestCase):
    def test_all_vertical_time_counts_and_a_block_needs_one_second(self):
        meter = Meter()
        column(meter, 60)  # the first frame only opens it: 59 steps
        self.assertAlmostEqual(meter.sums()["vertical"], 59 * DT)
        self.assertEqual((meter.sums()["columns"], meter.sums()["longest"]), (0, 0))
        self.assertAlmostEqual(meter.report()["vertical"]["current"], 59 * DT)
        column(meter, 1)  # 60 steps of 1/60 fall a hair short of 1.0 in floats
        self.assertEqual(meter.sums()["columns"], 1)
        column(meter, 120)
        row = meter.report()["vertical"]
        self.assertEqual(row["count"], 1)
        for key in ("seconds", "longest", "current"):
            self.assertAlmostEqual(row[key], 3.0)
        self.assertAlmostEqual(row["share"], 180 / 181)

    def test_rebounds_and_freezes_are_tolerated_and_speed_is_free(self):
        meter = Meter()
        column(meter, 40)
        column(meter, 15, phase=6, dir_x=0.7)  # the direction is not read while frozen
        column(meter, 15, phase=6, dir_y=0.0, speed=0.0)
        column(meter, 40, speed=9.0, by=0.8, bx=0.35, dir_x=-0.0099, dir_y=-1.0)
        self.assertEqual(meter.sums()["columns"], 1)
        self.assertAlmostEqual(meter.sums()["longest"], 109 * DT)

    def test_it_only_starts_in_flight_and_upright(self):
        for change in (dict(dir_x=0.01), dict(dir_x=-0.5), dict(dir_y=0.0), dict(dir_y=0.01),
                       dict(phase=6), dict(phase=6, dir_y=0.0), dict(phase=1)):
            with self.subTest(change):
                meter = Meter()
                column(meter, 90, **change)
                self.assertEqual(meter.sums()["vertical"], 0)

    def test_a_still_ball_in_play_is_not_vertical(self):
        meter = Meter()
        column(meter, 60, dt=0.05, speed=0.0, dir_y=0.0)
        self.assertEqual((meter.sums()["vertical"], meter.sums()["columns"], meter.sums()["longest"]), (0, 0, 0))
        self.assertEqual(meter.report()["vertical"]["current"], 0.0)

    def test_each_cut_ends_the_sequence_and_a_new_one_starts_from_zero(self):
        cuts = dict(
            lean=lambda m: m.step(frame(dir_x=0.01), DT),
            stopped=lambda m: m.step(frame(speed=0.0, dir_y=0.0), DT),
            owner=lambda m: m.step(frame(owner=0), DT),
            frozen_owner=lambda m: m.step(frame(owner=0, phase=6), DT),
            hit=lambda m: m.step(frame(dir_x=0.9), DT, hit=True),
            service=lambda m: m.step(frame(phase=1), DT),
            held=lambda m: m.step(frame(phase=11), DT),
            special=lambda m: m.step(frame(phase=7), DT),
            gone=lambda m: m.step(frame(alive=False), DT),
            cut=lambda m: m.cut(),
        )
        for name, interrupt in cuts.items():
            with self.subTest(name):
                meter = Meter()
                column(meter, 90)
                before = meter.sums()["vertical"]
                interrupt(meter)
                self.assertEqual(meter.sums()["vertical"], before)
                column(meter, 50)
                self.assertEqual(meter.sums()["columns"], 1)
                column(meter, 30)
                self.assertEqual(meter.sums()["columns"], 2)
                self.assertAlmostEqual(meter.sums()["longest"], 89 * DT)

    def test_cut_adds_no_time(self):
        meter = Meter()
        column(meter, 10)
        before = meter.sums()
        meter.cut()
        self.assertEqual(meter.sums(), before)


def loiter(meter, *seconds, dt=0.5, active=False, **change):
    """One step per value shown by the inactivity tracker."""
    for value in seconds:
        meter.step(frame(**change), dt, idle=SimpleNamespace(seconds=value, active=active))


def idled(meter):
    row = meter.report()["idle"]
    return row["seconds"], row["count"], row["longest"]


class IdleTest(unittest.TestCase):
    def test_a_sequence_counts_past_one_second_and_then_in_full(self):
        meter = Meter()
        loiter(meter, 0.0, 0.5, 1.0, 1.0 + 1e-10)  # one second sharp is not enough
        self.assertEqual(idled(meter), (0, 0, 0.0))
        loiter(meter, 1.5)
        self.assertEqual(idled(meter), (1.5, 1, 1.5))
        loiter(meter, 2.0, 2.5, active=True)
        self.assertEqual(idled(meter), (2.5, 1, 2.5))
        row = meter.report()["idle"]
        self.assertEqual((row["share"], row["current"], row["active"]), (2.5 / 3.5, 2.5, True))

    def test_a_second_made_of_float_steps_is_not_past_it(self):
        meter = Meter()
        seconds = 0.0
        for _ in range(60):
            seconds += DT
            loiter(meter, seconds, dt=DT)
        self.assertEqual(meter.sums()["idle_count"], 0)
        loiter(meter, seconds + DT, dt=DT)
        self.assertEqual(meter.sums()["idle_count"], 1)
        self.assertAlmostEqual(meter.sums()["idle"], 61 * DT)

    def test_a_frozen_counter_is_the_same_sequence(self):
        meter = Meter()
        loiter(meter, 0.5, 1.0, 1.5)
        loiter(meter, 1.5, 1.5, phase=6)
        loiter(meter, 1.5, phase=1)  # serving
        loiter(meter, 1.5, alive=False)
        meter.step(frame(), 0.5, hit=True, idle=SimpleNamespace(seconds=1.5, active=False))
        loiter(meter, 2.0)
        self.assertEqual(idled(meter), (2.0, 1, 2.0))

    def test_going_back_or_a_cut_starts_a_new_sequence(self):
        meter = Meter()
        loiter(meter, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        loiter(meter, 0.5)  # restarted: the zero in between was never seen
        self.assertEqual(idled(meter), (3.0, 1, 3.0))
        loiter(meter, 1.0)
        self.assertEqual(idled(meter), (3.0, 1, 3.0))
        loiter(meter, 1.5)
        self.assertEqual(idled(meter), (4.5, 2, 3.0))
        meter.cut()
        row = meter.report()["idle"]
        self.assertEqual((row["current"], row["active"]), (0.0, False))
        loiter(meter, 0.5, 1.0, 1.5)
        self.assertEqual(idled(meter), (6.0, 3, 3.0))

    def test_never_more_than_the_time_measured(self):
        meter = Meter()
        loiter(meter, 9.0)  # carried over from before this meter
        self.assertEqual(idled(meter), (0.5, 1, 0.5))
        loiter(meter, 9.0, alive=False)
        self.assertEqual(idled(meter), (0.5, 1, 0.5))
        self.assertEqual(meter.report()["idle"]["share"], 1.0)

    def test_inactive_time_never_exceeds_active_time(self):
        matches = []
        for leaked in (0.0, 50.0):  # an honest tracker, then one that was not reset
            meter, seconds = Meter(), leaked
            for i in range(600):
                alive = i % 7 != 3
                dt = float("nan") if i % 11 == 5 else DT * (1 + i % 3)
                if i % 250 == 249:
                    seconds = 0.0
                elif alive and dt > 0:
                    seconds += dt
                meter.step(frame(alive=alive), dt, idle=SimpleNamespace(seconds=seconds, active=False))
                row = meter.report()
                self.assertLessEqual(row["idle"]["seconds"], row["seconds"])
                self.assertLessEqual(row["idle"]["longest"], row["seconds"])
            self.assertGreater(row["idle"]["seconds"], 0)
            matches.append(meter.sums())
        unmeasured = Meter()
        unmeasured.step(frame(), 100.0)
        row = report(merge([*matches, unmeasured.sums()]))
        self.assertLessEqual(row["idle"]["seconds"], row["seconds"])
        self.assertLessEqual(row["idle"]["share"], 1.0)

    def test_penalty_is_shown_and_left_out_of_events(self):
        meter = Meter()
        meter.step(frame(), 1.0, {"inactivite": -0.002, "potentiel": 0.5, "mort": -2.0},
                   idle=SimpleNamespace(seconds=0.0, active=True))
        row = meter.report()
        self.assertEqual(row["idle"]["malus"], -0.002)
        self.assertEqual(row["reward"]["events"], -2.0)
        self.assertAlmostEqual(row["reward"]["total"], -1.502)

    def test_old_sums_are_not_read_as_zero(self):
        old = Meter()
        old.step(frame(), 100.0)
        self.assertIsNone(old.report()["idle"])
        self.assertIsNone(report(merge([old.sums(), old.sums()]))["idle"])
        first, second = Meter(), Meter()
        loiter(first, 1.5, dt=1.5)
        loiter(second, 1.0, 3.0, dt=2.0)
        saved = json.loads(json.dumps([old.sums(), first.sums(), second.sums()], allow_nan=False))
        row = report(merge(saved))
        self.assertEqual(row["idle"], dict(seconds=4.5, share=4.5 / 5.5, count=2, longest=3.0, malus=0.0))
        self.assertEqual(row["seconds"], 105.5)


class SpaceTest(unittest.TestCase):
    def test_corner_distance_and_ball_speed(self):
        meter = Meter()
        meter.step(frame(x=0.05, bx=0.05, by=0.3, speed=2.0), 1.0)
        meter.step(frame(x=0.95, bx=0.95, by=0.1, speed=4.0), 3.0)
        meter.step(frame(x=0.10), 1.0)  # the limit itself is outside
        meter.step(frame(x=0.5, phase=1, speed=9.0), 5.0)  # serving: no ball measure
        row = meter.report()
        self.assertEqual((row["seconds"], row["corner"]), (10.0, dict(seconds=4.0, share=0.4)))
        self.assertAlmostEqual(row["distance"], (0.3 + 3 * 0.1 + (0.2 ** 2 + 0.2 ** 2) ** 0.5) / 5)
        self.assertAlmostEqual(row["distance_x"], (0.0 + 3 * 0.0 + 0.2) / 5)
        self.assertEqual(row["ball"], dict(speed_mean=(2 + 12 + 2) / 5, speed_max=4.0))

    def test_hits_per_minute_and_time_since_the_last_one(self):
        meter = Meter()
        meter.step(frame(), 10.0)
        self.assertEqual(meter.report()["hits"], dict(count=0, per_minute=0.0, offensive=0,
                                                      offensive_per_minute=0.0, since=None))
        meter.step(frame(), 10.0, None, True, True)
        meter.step(frame(), 10.0)
        meter.step(frame(alive=False), 100.0)  # not active play
        meter.cut()
        self.assertEqual(meter.report()["hits"], dict(count=1, per_minute=2.0, offensive=1,
                                                      offensive_per_minute=2.0, since=10.0))
        meter.step(frame(alive=False), 1.0, hit=True, offensive=True)  # counted on the KO step
        self.assertEqual((meter.sums()["hits"], meter.sums()["offensive"]), (2, 2))

    def test_the_terminal_step_keeps_its_reward_but_no_space(self):
        meter = Meter()
        meter.step(frame(), 1.0, {"contact": 0.15})
        meter.step(frame(x=0.0, alive=False), 1.0, {"contact": 0.15, "issue": -2.0})
        row = meter.report()
        self.assertEqual((row["steps"], row["seconds"], row["corner"]["seconds"]), (2, 1.0, 0.0))
        self.assertEqual(row["reward"]["parts"], {"contact": 0.3, "issue": -2.0})
        self.assertAlmostEqual(row["reward"]["total"], -1.7)

    def test_events_leave_the_guide_out(self):
        meter = Meter()
        self.assertEqual(meter.report()["reward"], dict(total=0.0, events=0.0, parts={}))
        meter.step(frame(), DT, {"potentiel": 0.5, "contact": 0.15, "mort": -2.0})
        reward = meter.report()["reward"]
        self.assertAlmostEqual(reward["total"], -1.35)
        self.assertAlmostEqual(reward["events"], -1.85)
        self.assertEqual(reward["parts"]["potentiel"], 0.5)

    def test_nothing_measured_is_null(self):
        for dt in (None, 0.0, -1.0, float("nan"), float("inf")):
            meter = Meter()
            if dt is not None:
                meter.step(frame(), dt, hit=True)
            row = meter.report()
            self.assertEqual(
                (row["corner"]["share"], row["vertical"]["share"], row["distance"],
                 row["hits"]["per_minute"], row["ball"]["speed_mean"], row["seconds"]),
                (None, None, None, None, None, 0))
            json.dumps([row, meter.sums()], allow_nan=False)


class MergeTest(unittest.TestCase):
    def play(self, meter, part):
        if part:
            meter.step(frame(x=0.95, speed=5.0), 0.25, {"b": 1.0}, hit=True)
            column(meter, 70, dt=0.03125)
        else:
            column(meter, 40, dt=0.03125)
            meter.step(frame(), 0.5, {"a": 0.5, "b": 0.25}, hit=True)

    def test_equals_one_continuous_measure(self):
        whole, first, second = Meter(), Meter(), Meter()
        self.play(whole, False)
        whole.cut()
        self.play(whole, True)
        self.play(first, False)
        self.play(second, True)
        joined, continuous = merge([first.sums(), second.sums()]), whole.sums()
        for key in ("distance", "distance_x"):  # the order of float additions differs
            self.assertAlmostEqual(joined.pop(key), continuous.pop(key))
        self.assertEqual(joined, continuous)
        self.assertEqual(report(whole.sums())["vertical"]["count"], 2)
        self.assertEqual(merge([]), Meter().sums())

    def test_sums_survive_json_and_are_copies(self):
        meter = Meter()
        self.play(meter, True)
        saved = json.loads(json.dumps(meter.sums(), allow_nan=False))
        self.assertEqual(merge([saved]), meter.sums())
        merge([saved, saved])
        meter.sums()["parts"]["b"] = 9
        self.assertEqual((saved["parts"]["b"], meter.sums()["parts"]["b"]), (1.0, 1.0))
        row = report(saved)
        self.assertNotIn("since", row["hits"])
        self.assertNotIn("current", row["vertical"])

    def test_a_step_is_cheap(self):
        meter, one = Meter(), frame()
        seconds = min(timeit.repeat(lambda: meter.step(one, DT, {"a": 0.1}), number=2000, repeat=5))
        self.assertLess(seconds / 2000, 50e-6)


class HoleTest(unittest.TestCase):
    """A short hole, as the session calls it: one step without parts nor hit, over the real time."""

    def test_a_vertical_column_goes_on(self):
        meter = Meter()
        column(meter, 40, dt=0.03125)
        meter.step(frame(), 0.125, None, idle=None)
        column(meter, 1, dt=0.03125)
        self.assertEqual(meter.sums()["columns"], 1)
        self.assertEqual(meter.sums()["longest"], 39 * 0.03125 + 0.125 + 0.03125)
        self.assertEqual((meter.sums()["parts"], meter.sums()["hits"]), ({}, 0))
        meter.step(frame(owner=2), 0.125)  # the ball changed hands in the hole: no touch is invented
        self.assertEqual(meter.column, dict(owner=2, seconds=0.0, block=False))

    def test_an_inactivity_sequence_goes_on(self):
        meter = Meter()
        loiter(meter, 0.5, 1.0, 1.5)
        meter.step(frame(), 0.125, None, idle=SimpleNamespace(seconds=1.625, active=True))
        loiter(meter, 2.125)
        self.assertEqual(idled(meter), (2.125, 1, 2.125))
        self.assertEqual(meter.sums()["seconds"], 2.125)
        self.assertEqual(meter.sums()["parts"], {})

    def test_the_danger_bonus_is_shown_and_left_out_of_events(self):
        self.assertEqual(UNSCORED, ("potentiel", "inactivite", "danger"))
        meter = Meter()
        meter.step(frame(), DT, {"danger": 0.1, "contact": 0.15})
        reward = meter.report()["reward"]
        self.assertEqual((reward["parts"]["danger"], reward["events"]), (0.1, 0.15))
        self.assertAlmostEqual(reward["total"], 0.25)


class LinkTest(unittest.TestCase):
    EMPTY = dict(p50=None, p95=None, p99=None, max=None)

    def test_nothing_received(self):
        row = Link().report()
        self.assertEqual(row, dict(deadline_ms=6, game_ms=8, packets=0, answered=0, late=0, missing=0, holes=0,
                                   silences=0, invalid=0, cuts=0, bridged=0, latency=self.EMPTY,
                                   wait=self.EMPTY, learn=self.EMPTY, window=0))

    def test_counts_and_clear(self):
        link = Link()
        for _ in range(5):
            link.packet()
        link.answered(0.002, 0.0001)
        link.late(0.0071, 0.003)
        link.gap(3)
        link.gap(np.int64(1))
        link.gap(0)
        link.gap(-4)
        link.silence()
        link.invalid()
        link.cut()
        link.cut(True)
        link.cut(bridged=np.bool_(True))
        link.learned(0.012346)
        row = link.report()
        self.assertEqual([row[k] for k in ("packets", "answered", "late", "missing", "holes", "silences",
                                           "invalid", "cuts", "bridged", "window")],
                         [5, 1, 1, 4, 2, 1, 1, 3, 2, 2])
        self.assertEqual((row["latency"]["max"], row["latency"]["p50"], row["wait"]["max"]), (7.1, 4.55, 3.0))
        self.assertEqual(row["learn"], dict(p50=12.35, p95=12.35, p99=12.35, max=12.35))
        json.dumps(row, allow_nan=False)
        self.assertTrue(all(type(v) in (int, dict) for v in row.values()))
        link.clear()
        self.assertEqual(link.report(), Link().report())

    def test_percentiles_cover_the_latest_two_thousand(self):
        link = Link()
        for _ in range(100):
            link.answered(5.0, 5.0)  # out of the window, still counted
        values = np.random.default_rng(0).random(2000) * 0.008
        for value in values:
            link.answered(float(value), 0.0)
        for bad in (float("nan"), float("inf"), -1.0):
            link.learned(bad)
        row = link.report()
        expected = np.percentile(values, (50, 95, 99, 100)) * 1000
        for got, want in zip(row["latency"].values(), expected):
            self.assertAlmostEqual(got, want, delta=0.0051)
        self.assertEqual((row["answered"], row["window"], row["learn"]), (2100, 2000, self.EMPTY))
        self.assertTrue(all(type(v) is float for v in row["latency"].values()))

    def test_it_is_cheap(self):
        link = Link()
        decision = min(timeit.repeat(lambda: (link.packet(), link.answered(0.002, 0.0001), link.learned(0.003)),
                                     number=3000, repeat=5)) / 3000
        self.assertLess(decision, 20e-6)
        self.assertLess(min(timeit.repeat(link.report, number=100, repeat=5)) / 100, 1e-3)


if __name__ == "__main__":
    unittest.main()
