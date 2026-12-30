import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from arena import Frame, Player
from evaluation import Evaluation, append, best, compare, main, read, trend, wilson
from metrics import Meter


class Stub:
    digest, actions, hidden = "a" * 64, 20, (3, 2)


def frame(lives=(3, 3, 3), kills=(0, 0, 0), deaths=(0, 0, 0), cpu=(False, True, True), characters=(0, 1, 2)):
    players = [
        Player(i, 0.2 * (i + 1), 0.0, lives=lives[i], kills=kills[i], deaths=deaths[i],
               character=characters[i], team=i, cpu=cpu[i])
        for i in range(len(lives))
    ]
    return Frame(players[0], tuple(players[1:]), 0.5, 0.5)


def play(run, result="win", placement=1, **end):
    run.frame(frame())
    run.decision(2, [1, 0, 0, 1, 0], None)
    run.frame(frame(**end))
    return run.end(result, placement)


def row(model="generation-000010.npz", digest="d1", label="niv 5", signature="s", score=0.5,
        matches=3, known=None, complete=True, ko=0.0, wins=1):
    return dict(model=model, digest=digest, label=label, signature=signature, score=score, complete=complete,
                matches=matches, known=matches if known is None else known, wins=wins, win_rate=wins / matches,
                placement=2.0, ko_balance=ko, time="2026-12-30T10:00:00+0100")


class EvaluationTest(unittest.TestCase):
    def test_counts_until_target_and_summarises(self):
        run = Evaluation("m.npz", Stub(), 3, "CPU niv 5")
        self.assertTrue(run.state()["waiting"])
        self.assertFalse(play(run, kills=(2, 0, 0), deaths=(0, 1, 1)))
        self.assertFalse(play(run, "loss", 3, lives=(0, 3, 3), deaths=(3, 0, 0)))
        self.assertTrue(play(run, "unknown", None))
        state = run.state()
        self.assertEqual((state["done"], state["target"]), (3, 3))
        self.assertEqual(state["results"][1], dict(result="loss", placement=3, players=3, kills=0, deaths=3))
        self.assertEqual(state["signature"], "J1 Raptor humain 3 vies | J2 Switch CPU 3 vies | J3 Candyman CPU 3 vies")
        out = run.summary(True)
        self.assertEqual((out["matches"], out["known"], out["wins"], out["step_count"]), (3, 2, 1, 3))
        self.assertEqual((out["placement"], out["score"]), (2.0, 0.5))
        self.assertAlmostEqual(out["win_rate"], 1 / 3)
        self.assertAlmostEqual(out["ko_balance"], -1 / 3)
        self.assertEqual(out["action_entropy"], 0)
        self.assertEqual([layer["silent"] for layer in out["diagnostics"]], [2, 1])
        json.dumps(out, allow_nan=False)

    def test_no_known_placement_has_no_score(self):
        run = Evaluation("m.npz", Stub(), 1, "")
        play(run, "unknown", None)
        out = run.summary(True)
        self.assertEqual((out["matches"], out["score"], out["placement"], out["win_rate"]), (1, None, None, 0))

    def test_a_match_seen_mid_way_is_not_counted(self):
        run = Evaluation("m.npz", Stub(), 1, "x")
        run.frame(frame(kills=(1, 0, 0), deaths=(0, 1, 0), lives=(3, 2, 3)))
        run.decision(1, [0] * 5, None)
        self.assertIn("en cours", run.state()["reason"])
        self.assertTrue(run.state()["waiting"])
        self.assertFalse(run.end("win", 1))
        self.assertEqual((run.summary(False)["matches"], run.summary(False)["step_count"]), (0, 0))
        self.assertTrue(play(run))

    def test_new_match_without_rematch_restarts_the_count(self):
        run = Evaluation("m.npz", Stub(), 2, "x")
        run.frame(frame())
        run.decision(1, [1] * 5, None)
        run.frame(frame(lives=(2, 3, 3), deaths=(1, 0, 0)))
        run.frame(frame())  # quit to the menu and started again
        run.decision(3, [1] * 5, None)
        run.end("win", 1)
        self.assertEqual((run.summary(False)["step_count"], run.summary(False)["matches"]), (1, 1))

    def test_human_opponents_and_other_signatures_are_refused_with_a_reason(self):
        run = Evaluation("m.npz", Stub(), 5, "x")
        run.frame(frame(cpu=(False, True, False)))
        self.assertIn("CPU", run.state()["reason"])
        run.end("win", 1)
        play(run)
        run.frame(frame(characters=(0, 1, 5)))
        self.assertIn("différents", run.state()["reason"])
        run.end("win", 1)
        run.frame(frame(lives=(5, 5, 5)))
        self.assertIn("différents", run.state()["reason"])
        run.end("win", 1)
        self.assertEqual(run.state()["done"], 1)
        run.frame(frame())
        self.assertIsNone(run.state()["reason"])
        self.assertFalse(run.state()["waiting"])

    def test_teams_are_refused(self):
        run = Evaluation("m.npz", Stub(), 1, "x")
        start = frame()
        run.frame(replace(start, me=replace(start.me, team=1)))
        self.assertIn("Équipes", run.state()["reason"])

    def test_arguments_are_validated(self):
        for name, matches, label in (("", 1, "x"), ("m", 0, "x"), ("m", 101, "x"), ("m", True, "x"),
                                     ("m", 1.0, "x"), ("m", 1, "x" * 81), ("m", 1, "a\nb"), ("m", 1, None)):
            with self.assertRaises(ValueError):
                Evaluation(name, Stub(), matches, label)


class HistoryTest(unittest.TestCase):
    def test_truncated_line_loses_only_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evaluations.jsonl"
            self.assertEqual(read(path), [])
            append(path, row(digest="one"))
            with path.open("a") as out:
                out.write('{"model": "cut')
            self.assertEqual([r["digest"] for r in read(path)], ["one"])
            append(path, row(digest="two"))
            self.assertEqual([r["digest"] for r in read(path)], ["one", "two"])

    def test_best_needs_matches_completion_and_the_same_weights(self):
        available = {"a": "d1", "b": "d2"}
        self.assertIsNone(best([], available))
        for bad in (row("a", matches=2), row("a", known=2), row("a", complete=False),
                    row("a", digest="old"), row("gone")):
            self.assertIsNone(best([bad], available))
        self.assertEqual(best([row("a")], available)["model"], "a")

    def test_best_compares_within_one_protocol_only(self):
        available = {"a": "d1", "b": "d2", "c": "d3"}
        rows = [row("a", "d1", score=0.2), row("b", "d2", score=0.4),
                row("c", "d3", label="niv 1", score=1.0)]
        self.assertEqual(best(rows, available)["model"], "b")
        # Same number of models in both protocols: the latest one wins.
        rows.append(row("a", "d1", label="niv 1", score=0.1))
        self.assertEqual(best(rows, available)["model"], "c")

    def test_best_pools_by_weights_then_breaks_ties(self):
        available = {"a": "d1", "b": "d2"}
        rows = [row("a", score=1.0, matches=3), row("a", score=0.0, matches=9), row("b", "d2", score=0.4)]
        found = best(rows, available)
        self.assertEqual(found["model"], "b")
        rows = [row("a", ko=1.0), row("b", "d2", ko=0.0)]
        self.assertEqual(best(rows, available)["model"], "a")
        rows = [row("a", matches=8), row("b", "d2")]
        self.assertEqual(best(rows, available)["model"], "a")

    def test_compare_and_table(self):
        rows = [row("a", wins=2), row("a", wins=1), row("b", "d2", score=0.9, matches=12),
                row("c", "d3", label="autre"), row("d", "d4", complete=False)]
        groups = compare(rows)
        self.assertEqual([g["label"] for g in groups], ["autre", "niv 5"])
        self.assertEqual([m["model"] for m in groups[1]["models"]], ["b", "a"])
        self.assertEqual((groups[1]["models"][1]["matches"], groups[1]["models"][1]["wins"]), (6, 3))
        low, high = wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=4)
        self.assertAlmostEqual(high, 0.7634, places=4)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "live-v3.4").mkdir()
            path = Path(tmp) / "live-v3.4/evaluations.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            before = path.read_bytes()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--runs", tmp])
            self.assertEqual(path.read_bytes(), before)
            self.assertIn("moins de 10 matchs", output.getvalue())
            self.assertIn("niv 5", output.getvalue())
            self.assertIn("frappes réussies/min - (offensives -) • coin - • vertical -", output.getvalue())


def sums(seconds=30.0, hits=0, corner=0.0, longest=0.0, speed_max=None):
    meter = Meter()
    out = meter.sums()
    out.update(steps=10, seconds=seconds, hits=hits, corner=corner, longest=longest, vertical=longest,
               live=seconds, distance=seconds * 0.25, distance_x=seconds * 0.125, speed=seconds * 2,
               speed_max=speed_max, offensive=hits // 2, parts=dict(potentiel=50.0, contact=0.75 * hits))
    return out


class BehaviourTest(unittest.TestCase):
    def test_only_counted_matches_are_measured(self):
        run = Evaluation("m.npz", Stub(), 2, "x")
        self.assertIsNone(run.state()["metrics"])
        run.frame(frame(kills=(1, 0, 0), deaths=(0, 1, 0), lives=(3, 2, 3)))
        run.end("win", 1, sums(hits=99))  # taken mid way
        self.assertIsNone(run.state()["metrics"])
        self.assertEqual((run.summary(False)["metrics"], run.summary(False)["sums"]), (None, None))
        run.frame(frame())
        run.end("win", 1, sums(hits=3, speed_max=4.0))
        run.frame(frame())
        run.end("win", 1, sums(hits=1, speed_max=3.0))
        run.frame(frame())
        run.end("win", 1, sums(hits=99))  # past the target
        out = run.summary(True)
        self.assertEqual((out["sums"]["hits"], out["sums"]["seconds"], out["sums"]["speed_max"]), (4, 60.0, 4.0))
        self.assertEqual(out["metrics"]["hits"], dict(count=4, per_minute=4.0, offensive=1, offensive_per_minute=1.0))
        self.assertEqual((out["metrics"]["label"], out["metrics"]["model"]), ("Ale 1", "m.npz"))
        self.assertEqual(run.state()["metrics"], out["metrics"])
        self.assertNotIn("sums", run.state()["results"][0])
        json.dumps([out, run.state()], allow_nan=False)

    def test_old_lines_stay_readable_and_new_sums_pool_exactly(self):
        rows = [row("a"), dict(row("a"), sums=sums(hits=2, longest=1.5, speed_max=5.0), metrics={}),
                dict(row("a"), sums=sums(seconds=90.0, hits=2, corner=30.0, longest=3.0, speed_max=2.0)),
                dict(row("a"), sums=None, metrics=None)]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "live-v3").mkdir()
            for one in rows:
                append(Path(tmp) / "live-v3/evaluations.jsonl", one)
            self.assertEqual(len(read(Path(tmp) / "live-v3/evaluations.jsonl")), 4)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--runs", tmp, "--folder", "live-v3"])
            self.assertIn("frappes réussies/min 2.0 (offensives 1.0) • coin 25% • vertical 4%"
                          " • plus long blocage vertical 3.0 s • distance directe 0.25 • écart horizontal 0.12"
                          " • vitesse moy/max 2.00/5.00 • événements/match +0.50"
                          " • temps inactif - • plus longue inactivité - • malus d'inactivité/match -",
                          output.getvalue())
            self.assertNotIn("100", output.getvalue().split("frappes")[1])  # never the raw total
        pooled = compare(rows)[0]["models"][0]
        self.assertEqual((pooled["matches"], pooled["sums"]["seconds"], pooled["sums"]["hits"]), (12, 120.0, 4))
        self.assertEqual((pooled["sums"]["longest"], pooled["sums"]["speed_max"]), (3.0, 5.0))
        old = compare([row("a")])[0]["models"][0]
        self.assertEqual((old["metrics"], old["sums"]), (None, None))
        self.assertIsNone(pooled["metrics"]["idle"])  # these sums carry no inactivity

    def test_inactivity_covers_the_measured_matches_only(self):
        new = sums()
        new.update(idle=6.0, idle_base=30.0, idle_count=2, idle_longest=4.5)
        new["parts"]["inactivite"] = -0.6
        rows = [dict(row("a"), sums=sums(seconds=90.0)), dict(row("a"), sums=new)]
        pooled = compare(rows)[0]["models"][0]
        self.assertEqual(pooled["metrics"]["idle"],
                         dict(seconds=6.0, share=0.2, count=2, longest=4.5, malus=-0.6))
        with tempfile.TemporaryDirectory() as tmp:
            for one in rows:
                append(Path(tmp) / "live-v3.4/evaluations.jsonl", one)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--runs", tmp])
        self.assertIn("temps inactif 20% • plus longue inactivité 4.5 s • malus d'inactivité/match -0.200",
                      output.getvalue())


def exam(updates, reference="r" * 16, result="win", placement=1, **change):
    """One regular measurement, as the session writes it: a summary of one match and its context."""
    run = Evaluation("auto.npz", Stub(), 1, "mesure")
    play(run)
    out = run.summary(True)
    score = None if placement is None else (3 - placement) / 2
    out.update(wins=int(result == "win"), placement=placement, score=score, known=int(placement is not None),
               sums=sums(hits=2, longest=1.5), updates=updates, seen=updates * 4, reference=reference)
    return dict(out, **change)


class ExamTest(unittest.TestCase):
    def test_blocks_of_consecutive_matches_per_reference(self):
        rows = [exam(100 * i, result="win" if i < 3 else "loss", placement=1 if i < 3 else 3) for i in range(7)]
        rows.insert(2, exam(150, reference="s" * 16))
        rows += [exam(900, complete=False), exam(950, matches=0)]
        first, second = trend(rows, 5)
        self.assertEqual((first["reference"], first["matches"], first["signatures"]), ("r" * 16, 7, 1))
        self.assertEqual((second["reference"], second["matches"]), ("s" * 16, 1))
        early, late = first["blocks"]
        self.assertEqual((early["matches"], early["updates"], early["wins"]), (5, (0, 400), 3))
        self.assertEqual((late["matches"], late["updates"], late["wins"]), (2, (500, 600), 0))
        self.assertAlmostEqual(early["placement"], 1.8)
        self.assertAlmostEqual(early["score"], 0.6)
        self.assertEqual(early["interval"], wilson(3, 5))
        self.assertEqual((early["metrics"]["hits"]["per_minute"], early["metrics"]["vertical"]["longest"]), (4.0, 1.5))
        self.assertEqual(trend([], 5), [])
        with self.assertRaises(ValueError):
            trend(rows, 0)

    def test_printed_apart_from_the_evaluations(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "live-v3.4"
            for i in range(3):
                append(folder / "mesures.jsonl", exam(1000 + i, signature=f"places {i // 2}"))
            append(folder / "mesures.jsonl", exam(2000, placement=None, result="unknown", sums=None))
            before = (folder / "mesures.jsonl").read_bytes()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--runs", tmp, "--exams", "--block", "3"])
                main(["--runs", tmp])
            text = output.getvalue()
            self.assertEqual((folder / "mesures.jsonl").read_bytes(), before)
            self.assertIn("référence rrrrrrrr • 4 matchs", text)
            self.assertIn("1000 à 1002", text)
            self.assertIn("2000 à 2000", text)
            self.assertIn("moins de 10 matchs", text)
            self.assertIn("différents au fil", text)
            self.assertIn("Aucune évaluation complète", text)  # measurements never compare models
            with contextlib.redirect_stdout(io.StringIO()) as empty:
                main(["--runs", tmp, "--folder", "absent", "--exams"])
            self.assertIn("Aucune mesure régulière", empty.getvalue())


if __name__ == "__main__":
    unittest.main()
