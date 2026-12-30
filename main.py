"""Aletheia • local training and OBS telemetry."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
from dataclasses import asdict, dataclass, replace
import gc
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import select
import shutil
import socket
import struct
import subprocess
import signal
import sys
import threading
import time

import numpy as np

import diagnostics
import evaluation
import league
from arena import (CHARACTERS, INPUTS, KEYS, MASKS, MIRROR_ACTIONS, OBS_SIZE, PORTRAITS, VERSION,
                   Drill, Idle, Vertical, allied, contact, decode, mirror, playable, strike)
from arena import GAMMA as GUIDE, reward as judge
from brain import Brain, Incompatible, NStep, Policy
from diagnostics import Activity, Stability, measure
from metrics import UNSCORED, Link, Meter, report

ROOT = Path(__file__).resolve().parent
AUTO = "auto.npz"
BACKUP = "auto-precedent.npz"
REFERENCE = "reference-initiale.npz"
END = bytes((VERSION, 1, 0, 0))
STEPS = 3             # rewards summed before bootstrapping
FOLDERS = dict(live="live-v3.4", lab="lab-v3.4")
ORIGIN = "live-v3.3"    # V3.4 starts from its last weights, nothing in it is ever written
MEMORY = 200_000        # transitions, about 40 minutes of four seats
RATE = 1e-4             # learning rate
WARMUP = 5_000          # transitions stored before learning from the new, empty memory
FIRST = 0.15            # exploration of weights that already play
MINIMUM = 0.05          # exploration never decays below this
EXPLORATION = 100_000   # transitions from the first to the minimal exploration
DEADLINE = 0.006        # seconds from the arrival of a packet to its answer, the game waits 8 ms
MICRO = 0.150           # seconds up to which a hole does not reset the counters of a seat
EXAMS = 10              # matches between two measures against fixed opponents
EXAM = "Autojeu • Ale 1 figée contre 3 références initiales"
SAMPLE_AFTER = 10_000   # transitions in memory before the reference sample is drawn
SAMPLE = 2_000
TIMESTAMP = getattr(socket, "SO_TIMESTAMPNS", 35)  # Linux: when the packet reached the machine
OVER = "Évaluation terminée • nouvelle série depuis la régie, puis revanche à la main"
SAVE_EVERY = 120      # seconds between full saves, written beside the game

RECALL = ["Ale x", "Ale y", "Cible x", "Cible y", "Balle x", "Balle y", "Balle dx", "Balle dy",
          "Balle |dx|", "Balle |dy|", "Cible dx", "Cible dy", "Ale vx", "Ale vy", "Cible vx",
          "Cible vy", "Balle vx", "Balle vy", "Ale PV", "Cible PV", "Balle à Ale",
          "Balle à la cible", "Balle en jeu", "Frappe précédente"]
RECALL_GROUPS = [dict(name="Ale", indices=[0, 1, 12, 13, 18, 23]),
                 dict(name="Cible", indices=[2, 3, 10, 11, 14, 15, 19]),
                 dict(name="Balle", indices=[4, 5, 6, 7, 8, 9, 16, 17, 20, 21, 22])]


def unscored(parts):
    return sum((parts or {}).get(name, 0.0) for name in UNSCORED)


@dataclass(frozen=True)
class Options:
    """What changes the learning. Every combination has its own folder: rewards never mix."""
    lr: float = RATE
    memory: int = MEMORY
    mirror: bool = False
    approach: bool = True
    danger: bool = True
    redo: bool = True

    def suffix(self):
        parts = [f"lr{self.lr:g}" * (self.lr != RATE), f"memoire{self.memory}" * (self.memory != MEMORY),
                 "miroir" * self.mirror, "sans-approche" * (not self.approach),
                 "sans-danger" * (not self.danger), "sans-redo" * (not self.redo)]
        return "".join("-" + part for part in parts if part)


def fair(players):
    """An untouched board: nobody was hit yet."""
    return all(p.hp >= 1 and not p.kills and not p.deaths for p in players)


def table(players):
    """Four seats without teams, the first held by a human and the others by the CPU."""
    return (len(players) == 4 and len({p.team for p in players}) == 4
            and not players[0].cpu and all(p.cpu for p in players[1:]))


def same(before, now):
    """The same life of the same players, who moved no more than a short hole allows."""
    return len(before) == len(now) and all(
        (a.index, a.character, a.team, a.cpu, a.lives, a.kills, a.deaths)
        == (b.index, b.character, b.team, b.cpu, b.lives, b.kills, b.deaths)
        and abs(a.x - b.x) < 0.25 and abs(a.y - b.y) < 0.35 for a, b in zip(before, now))


def waiting(sock):
    """Whether the game already asks for its next decision."""
    return bool(select.select([sock], [], [], 0)[0])


class Session:
    def __init__(self, mode, root, seed=42, *, observe=False, selfplay=False, league=False,
                 evaluate=None, matches=5, label="", exams=EXAMS, **options):
        if selfplay and (observe or mode != "live"):
            raise ValueError("Autojeu réservé au Versus local")
        if league and (observe or mode != "live"):
            raise ValueError("Ligue réservée au Versus local")
        if evaluate and (observe or selfplay or league or mode != "live"):
            raise ValueError("Évaluation réservée au Versus local contre CPU")
        self.league = league
        self.selfplay = selfplay or league  # four Ale seats on the same bridge protocol
        self.frozen = bool(evaluate)  # this process never trains nor touches auto.npz
        # Older folders hold other architectures and are never opened here.
        self.options = Options(**options)
        self.path = root / (FOLDERS[mode] + self.options.suffix())
        self.path.mkdir(exist_ok=True, parents=True)
        self.logdir = self.path / ("league" if league else "selfplay" if selfplay else "")
        self.logdir.mkdir(exist_ok=True)
        self.model = Brain(OBS_SIZE, len(KEYS), seed, capacity=self.options.memory, lr=self.options.lr,
                           warmup=min(WARMUP, self.options.memory), redo=self.options.redo,
                           mirror=(mirror, MIRROR_ACTIONS) if self.options.mirror else None)
        self.nstep = NStep(STEPS, self.model.gamma)
        self.queue = []  # mature transitions waiting to be learned
        self.defer = False  # exchange() answers the game first, then learns
        self.outcome = None  # KO whose bookkeeping waits for that answer
        self.background = False  # run() saves from a thread, so that the game never waits for a disk
        self.writer = None
        self.saving = dict(seconds=None, at=None, error=None)
        self.texts = {}  # rows already turned into JSON, see encode()
        self.seed = seed
        self.lock = threading.Lock()
        self.pending = None
        self.feedback = None
        self.drill = None
        self.paused = False
        self.steps = 0
        self.last_packet = 0
        self.last_save = None
        self.warning = ""
        self.view = None
        self.last_seq = None
        self.in_match = False
        self.elapsed = 0.0  # real seconds since the previous packet
        self.link = Link()
        self.severed = False  # the link broke: the next frame tells whether the counters go on
        self.bridged = False  # they do, over a hole that nothing learns from
        self.vertical = Vertical()  # of the ball, common to every seat
        self.meters = self.fresh()  # behaviour of each Ale seat over the current match
        self.idle = [Idle() for _ in self.meters]  # how long each seat has been inactive in a corner
        self.finished = None  # its rows once the match is over, shown until the next one
        self.board = None  # players of the last frame, to notice a match left without a rematch
        self.board_at = 0.0
        self.evaluation = None
        self.kept = None  # (name, policy) kept on the seat between two evaluations of a frozen session
        self.ready = False
        self.resume = None
        self.opponents = []  # frozen league policies, seats 2 and 3
        self.activity = {}
        self.history = self.read("episodes")
        self.matches = self.read("matches")
        self.match = len(self.matches)  # keeps counting beyond the 200 rows shown
        self.evaluations = evaluation.read(self.path / "evaluations.jsonl")
        training = not observe and not self.frozen
        # Regular measures against fixed opponents, in matches of their own.
        self.every = int(exams) if self.selfplay else 0
        if self.every < 0:
            raise ValueError("Intervalle des mesures négatif")
        self.exam = None  # (evaluation, frozen initial reference) while one is played
        self.played = 0  # matches since the last one
        self.exams = evaluation.read(self.path / "mesures.jsonl")
        self.stability = Stability(self.path, write=training)
        self.state = dict(
            mode=mode,
            mode_label="observation" if observe else "ligue" if league else "autojeu" if selfplay
            else "evaluation" if self.frozen else "entrainement",
            status="waiting",
            message="Initialisation",
            observe=observe,
            selfplay=self.selfplay,
            rate=0.0,
            updates_rate=0.0,
            samples=[0] * 4,
            training=training,
            episode=self.history[-1]["episode"] + 1 if self.history else 1,
            step=self.history[-1]["step"] if self.history else 0,
            reward=0.0,  # raw learning total, guidance included: not a score
            reward_events=0.0,  # the same without the guidance
            speed=1,
            epsilon=1.0 if training else 0.0,
            loss=None,
            transitions=0,
            updates=0,
            fps=0.0,
            action=None,
            explored=None,
            actions=list(KEYS),
            q=[],
            neurons=[],
            brain=None,
            diagnostics=None,
            view_seat=None,
            vision="",
            history=self.history,
            matches=self.matches,
            players=[],
            placement=None,
            checkpoints=[],
            evaluables=[],
            origin=None,
            metrics=None,
        )
        self.generation = "initial"
        self.low_space = False
        self.first = 1.0  # exploration of the very first transition
        self.start(root)
        self.explore = self.first
        if training:
            self.state["epsilon"] = self.explore
        # Read now: a measure starts on a frame that the game waits for.
        self.fixed = Policy.load(self.path / REFERENCE) if training and (self.path / REFERENCE).exists() else None
        self.refresh()
        if self.frozen:
            self.evaluate(dict(model=evaluate, matches=matches, label=label))
        else:
            self.restore()
        if league:
            self.draw()

    def start(self, root):
        """Freeze the starting weights once: those of V3.3, with a new memory and optimiser.

        Its transitions are left behind: inputs and rewards have changed. The weights of the
        new inputs start at zero, so that Ale first plays exactly as before.
        """
        reference, live = self.path / REFERENCE, self.state["mode"] == "live"
        options = asdict(self.options)
        if reference.exists():
            policy = Policy.load(reference)
            if policy.info.get("options", options) != options:
                raise ValueError(f"{self.path.name} a été entraîné avec d’autres options, utiliser un autre --runs")
            self.model.adopt(policy)
        elif any((self.path / name).exists() for name in (AUTO, BACKUP)):
            return  # already trained, its starting point is lost and cannot be made again
        else:
            source, former = self.inherit(root / ORIGIN) if live else (None, None)
            info = dict(role="initiale", seed=self.seed, options=options)
            if former:
                self.model.adopt(former)
                info.update(source=source, digest=former.digest, seen=former.seen, exploration=FIRST)
            policy = self.model.policy()
            policy.info = info
            if not self.state["observe"]:
                self.model.save_policy(reference, info)
        self.first = float(policy.info.get("exploration", 1.0))
        if live:
            self.state["origin"] = dict(source=policy.info.get("source"), digest=policy.digest,
                                        seen=policy.info.get("seen", 0), exploration=self.first)

    @staticmethod
    def inherit(folder):
        """(name, weights) of the former version, or (None, None) when it was never trained."""
        errors = []
        for name in (AUTO, BACKUP):
            if (folder / name).exists():
                try:
                    return f"{folder.name}/{name}", Policy.load(folder / name)
                except ValueError as error:
                    errors.append(f"{name} : {error}")
        if errors:
            raise ValueError(f"Sauvegarde de {folder.name} illisible • " + " • ".join(errors))
        return None, None

    def restore(self):
        """Resume from auto.npz, or from the previous save when it is damaged."""
        auto, backup = self.path / AUTO, self.path / BACKUP
        if auto.exists():
            try:
                return self.load(AUTO)
            except Incompatible:
                raise
            except ValueError as error:
                if not backup.exists():
                    raise
                if not self.state["observe"]:
                    os.replace(auto, self.path / f"auto-illisible-{time.time_ns()}.npz")
                self.warning = "Sauvegarde illisible, reprise sur la précédente"
                print(f"{self.warning} • {error}", flush=True)
                self.refresh()
        if backup.exists():
            self.load(BACKUP)

    def read(self, name):
        """Last 200 rows. A line cut short by a crash must not prevent a restart."""
        path, rows = self.logdir / (name + ".jsonl"), []
        for line in path.read_text().splitlines() if path.exists() else []:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows[-200:]

    def record(self, name, items, **fields):
        row = dict(episode=self.state["episode"], **fields)
        with (self.logdir / (name + ".jsonl")).open("a") as out:
            print(json.dumps(row), file=out)
        items.append(row)
        del items[:-200]

    def refresh(self):
        names = sorted(p.name for p in self.path.glob("*.npz")
                       if p.is_file() and not p.name.startswith("auto-illisible")
                       and p.name not in (diagnostics.SAMPLE, diagnostics.PREVIOUS))
        # Exported V2 weights can be evaluated on request. Nothing else ever lists them.
        extra = sorted("references/" + p.name for p in (self.path / "references").glob("*.npz"))
        self.state.update(checkpoints=names, evaluables=names + extra)

    def load(self, name):
        if name not in self.state["checkpoints"]:
            raise ValueError("Sauvegarde inconnue")
        self.settle()
        self.model.load(self.path / name)
        self.model.lr = self.options.lr  # chosen by the process, never by a file
        self.nstep = NStep(STEPS, self.model.gamma)
        self.queue.clear()
        self.activity.clear()
        for tracker in (*self.idle, self.vertical):
            tracker.cut()
        self.generation = name
        self.explore = max(MINIMUM, self.first - self.model._seen * self.slope())
        self.state.update(transitions=self.model._seen, updates=self.model._updates)
        self.state.update(
            loss=None, epsilon=self.explore if self.state["training"] else 0.0
        )

    def settle(self):
        """Wait for the save being written, if any."""
        if self.writer:
            self.writer.join()
            self.writer = None

    def keep(self, wait=True, archive=None):
        """Full save, the former one staying available as a backup, and what goes with it.

        Unless wait is set, a thread writes a snapshot while the game and learning go on.
        False when a save failed, or when the former one is still being written.
        """
        if self.writer and self.writer.is_alive() and not wait:
            return False
        self.settle()
        self.last_save = time.monotonic()
        model, count = self.model, self.model._count
        rows = model._obs[:count]
        light = archive and not self.low_space and not (self.path / archive).exists()
        seen = rows[:: max(1, count // 1000)][:1000].copy() if count else None
        sample = None
        if light and self.state["mode"] == "live" and not self.stability.ready and count >= SAMPLE_AFTER:
            rng = np.random.default_rng(self.seed)
            sample = rows[np.sort(rng.choice(count, SAMPLE, replace=False))]
        task = dict(shot=model.snapshot(), policy=model.policy(), seen=seen, sample=sample,
                    archive=archive if light else None, episode=self.state["episode"])
        self.saving["error"] = None
        if wait:
            return self.write(**task)
        self.writer = threading.Thread(target=self.write, kwargs=task, daemon=True)
        self.writer.start()
        return True

    def write(self, shot, policy, seen, sample, archive, episode):
        """Write a snapshot. Touches neither the learner nor the trajectories: it may run in a thread."""
        auto, spare = self.path / AUTO, self.path / ".auto-precedent.tmp"
        start, warning = time.monotonic(), ""
        try:
            try:
                if auto.exists():
                    spare.unlink(missing_ok=True)
                    os.link(auto, spare)
                    os.replace(spare, self.path / BACKUP)
                    spare.unlink(missing_ok=True)  # renaming onto the same inode does nothing
                shot.write(auto)
                self.low_space = shutil.disk_usage(self.path).free < max(64 << 20, 3 * auto.stat().st_size)
            except (OSError, RuntimeError) as error:
                # Training goes on in memory. The last good file is still in place.
                warning = f"Sauvegarde impossible • {getattr(error, 'strerror', None) or error}"
            if archive and not self.low_space:
                try:  # weights only, about 150 kB: enough to evaluate, to replay against or to restart from
                    policy.save(self.path / archive, dict(mode=self.state["mode_label"], episode=episode))
                    self.generation = archive
                except OSError as error:
                    warning = warning or f"Archive impossible • {error.strerror or error}"
            if seen is not None:
                self.state["diagnostics"] = dict(model=AUTO, samples=len(seen), layers=measure(policy, seen))
            if archive:
                warning = self.steady(policy, sample, episode) or warning
        except Exception as error:  # a thread must never fail in silence
            warning = f"Suivi impossible • {error}"
        self.warning = warning
        self.saving = dict(seconds=round(time.monotonic() - start, 3), at=time.monotonic(), error=warning or None)
        self.refresh()
        return not warning.startswith("Sauvegarde")

    def steady(self, policy, sample, episode):
        """Compare the greedy choices of this generation with the previous one, on fixed situations."""
        try:
            if sample is not None:
                self.stability.sample(sample, np.random.default_rng(self.seed))
            if self.stability.ready and self.fixed:
                self.stability.measure(policy, self.fixed, episode, policy.updates)
        except (OSError, ValueError) as error:
            return f"Stabilité non mesurée • {error}"
        return ""

    def fresh(self):
        return [Meter() for _ in range(4 if self.selfplay else 1)]

    def still(self, index, frame, old, done):
        """Follow one seat over a real step, before its observation: the penalty of this step."""
        idle = self.idle[index]
        malus = idle.step(frame, self.elapsed, bool(old) and strike(old, frame))
        if done:
            idle.cut()
            return 0.0
        return malus

    def signals(self):
        """Players with their inactivity, read when shown so that a cut never leaves it lit."""
        rows = [dict(row) for row in self.state["players"]]
        if self.state["mode"] == "live" and not self.state["observe"]:
            for row, idle in zip(rows, self.idle):
                row["idle"] = (dict(seconds=0.0, active=False) if self.severed  # held, not shown, over a hole
                               else dict(seconds=idle.seconds, active=idle.active))
        return rows

    def rows(self, live=True):
        """Behaviour of every Ale seat, from real steps and never from n-step returns."""
        rows = []
        for i, meter in enumerate(self.meters):
            role, model = self.seat(i)[:2]
            row = dict(seat=i, label=f"Ale {i + 1}", role=role, model=model)
            row.update(meter.report() if live else dict(report(meter.sums()), sums=meter.sums()))
            if live and self.severed and row["idle"]:
                row["idle"].update(current=0.0, active=False)
            rows.append(row)
        return rows

    def sever(self):
        """The link broke: no trajectory crosses the hole, and the keys played are forgotten.

        The counters of the seats wait for the next frame, see reconnect().
        """
        self.severed = True
        self.pending = None
        self.queue += self.nstep.cut()

    def interrupt(self):
        """The trajectories stop here without a terminal state, and every counter starts over."""
        self.sever()
        self.severed = self.bridged = False
        for tracker in (*self.meters, *self.idle, self.vertical):
            tracker.cut()

    def reconnect(self, players, now):
        """After a break: a short hole in the same life keeps the counters, anything else resets them."""
        ok = bool(self.board) and 0 < now - self.board_at < MICRO and same(self.board, players)
        self.link.cut(bridged=ok)
        if not ok:
            self.interrupt()
        self.severed, self.bridged = False, ok
        if ok:
            self.elapsed = now - self.board_at

    def drain(self, sock=None):
        """Learn every mature transition. With a socket, the game goes first: the rest waits."""
        s, done = self.state, 0
        for item in self.queue:
            loss = self.model.learn(*item)
            done += 1
            if loss is not None:
                s["loss"] = loss
                if sock and waiting(sock):
                    break
        del self.queue[:done]
        s.update(transitions=self.model._seen, updates=self.model._updates)

    def finish(self, result, closing=False):
        s = self.state
        self.interrupt()
        if s["training"]:
            self.drain()
        if self.steps and not self.evaluation and not self.frozen:
            self.record(
                "episodes",
                self.history,
                reward=round(s["reward"], 4),
                events=round(s["reward_events"], 4),
                steps=self.steps,
                result=result,
                training=s["training"],
                step=s["step"],
                updates=self.model._updates,
                source=self.generation,
            )
            live = s["mode"] == "live"
            if s["training"] and (live or s["episode"] % 20 == 0):
                now, archive = time.monotonic(), None
                if s["episode"] % (10 if live else 500) == 0:
                    prefix = "ligue" if self.league else "autojeu" if self.selfplay else "generation"
                    archive = f"{prefix}-{s['episode']:06}.npz"
                if not live or archive or self.last_save is None or now - self.last_save >= SAVE_EVERY:
                    if self.keep(wait=not self.background, archive=archive):
                        closing = False
            s["episode"] += 1
        if closing and s["training"] and self.model._seen:
            self.keep(wait=not self.background)
        self.steps = 0
        self.drill = None
        s["reward"] = s["reward_events"] = 0.0

    # Evaluation: one frozen network, no exploration, no learning, no write to auto.npz.

    def evaluate(self, value):
        s = self.state
        if s["observe"] or self.selfplay or s["mode"] != "live":
            raise ValueError("Évaluation réservée au Versus local contre CPU")
        if value is None:
            if self.evaluation is None:
                raise ValueError("Aucune évaluation en cours")
            return self.conclude(False)
        if not isinstance(value, dict):
            raise ValueError("Évaluation • modèle, nombre de matchs et étiquette attendus")
        if self.evaluation is not None:
            raise ValueError("Une évaluation est déjà en cours")
        name = value.get("model", REFERENCE)
        if name not in s["evaluables"]:
            raise ValueError("Modèle inconnu")
        policy = Policy.load(self.path / name)
        if policy.size > OBS_SIZE or policy.actions > len(KEYS):
            raise ValueError("Modèle incompatible avec les entrées actuelles")
        trial = evaluation.Evaluation(name, policy, value.get("matches", 5), value.get("label", ""))
        self.finish("unknown")
        self.resume = s["training"]
        self.evaluation = trial
        self.ready = not self.in_match  # a match already started would not be comparable
        self.activity.pop("evaluee", None)
        self.blank()
        s.update(training=False, epsilon=0.0, mode_label="evaluation",
                 message="Évaluation • en attente d’un nouveau match")

    def conclude(self, complete):
        s, trial = self.state, self.evaluation
        self.interrupt()
        if trial.state()["done"]:
            row = trial.summary(complete)
            evaluation.append(self.path / "evaluations.jsonl", row)
            self.evaluations.append(row)
            print("Évaluation • " + json.dumps(row, ensure_ascii=False), flush=True)
        self.evaluation = None
        self.steps, s["reward"], s["reward_events"] = 0, 0.0, 0.0
        if self.frozen:
            self.kept = trial.name, trial.policy
        else:
            s.update(training=self.resume, epsilon=self.explore if self.resume else 0.0,
                     mode_label="entrainement")
        s["message"] = "Évaluation terminée" if complete else "Évaluation arrêtée"

    # Regular measure: one whole match of the present weights, frozen, against three copies of the
    # starting point. It never explores, learns, nor reaches the episodes, the matches or the league.

    def examine(self, players):
        """On a new board: start the measure that is due, or start again the one left unfinished."""
        s = self.state
        if self.exam:
            policy, reference = self.exam[0].policy, self.exam[1]
        elif (self.every and self.played >= self.every and s["training"] and fair(players) and table(players)
              and self.fixed):
            policy, reference = self.model.policy(), self.fixed
        else:
            return
        for role in ("evaluee", "reference"):
            self.activity.pop(role, None)
        self.exam = evaluation.Evaluation(AUTO, policy, 1, EXAM), reference
        self.exam_cuts = self.link.report()["cuts"]

    def examined(self, result):
        """End of the match of a measure. Unless it was whole, it is played again."""
        s, (trial, reference) = self.state, self.exam
        counted, trial_cuts = trial.counting, self.link.report()["cuts"] - self.exam_cuts
        trial.end(result, s["placement"], self.meters[0].sums())
        self.exam = None
        if counted and result != "unknown":
            row = dict(trial.summary(True), updates=trial.policy.updates, seen=trial.policy.seen,
                       reference=reference.digest, cuts=trial_cuts)
            evaluation.append(self.path / "mesures.jsonl", row)
            self.exams.append(row)
            self.played = 0

    # League: seats 0 and 1 learn, seats 2 and 3 replay frozen V3 archives.

    def draw(self):
        self.opponents = league.choose(self.path, self.evaluations, self.match, self.seed)
        self.match += 1
        for key in ("ancienne", "meilleure"):
            self.activity.pop(key, None)

    def seat(self, index):
        """(role, model name, fallback, frozen policy or None) of an Ale seat."""
        if self.exam:
            trial, reference = self.exam
            return ("evaluee", AUTO, None, trial.policy) if index == 0 else ("reference", REFERENCE, None, reference)
        if self.league and index >= 2:
            row = self.opponents[index - 2]
            return row["role"], row["model"], row["fallback"], row["policy"]
        if self.evaluation:
            return "evaluee", self.evaluation.name, None, self.evaluation.policy
        if self.kept:
            return "evaluee", self.kept[0], None, self.kept[1]
        if self.state["observe"]:  # the weights really shown, there may be no auto.npz yet
            name = self.generation if self.generation != "initial" else (self.state["origin"] or {}).get("source")
            return "observatrice", name or REFERENCE, None, None
        return "apprenante", AUTO, None, None

    def control(self, command, value=None):
        s = self.state
        if s["observe"] and command not in ("pause", "resume", "load"):
            raise ValueError("Observation seule • commandes de jeu et apprentissage désactivés")
        if (self.frozen or self.evaluation) and command not in ("pause", "resume", "evaluate"):
            raise ValueError("Évaluation en cours • poids figés, apprentissage et sauvegardes désactivés")
        if self.exam and command not in ("pause", "resume", "view"):
            raise ValueError("Mesure en cours • poids et réglages figés jusqu’à la fin du match")
        if command in ("pause", "resume"):
            self.paused = command == "pause"
            if self.exam and self.paused:  # four idle seats prove nothing: this match will not count
                self.exam[0].counting, self.exam[0].reason = False, "Mesure interrompue par une pause"
            self.interrupt()
            s.update(
                status="paused" if self.paused else "waiting",
                message="Agent en pause" if self.paused else "Reprise",
            )
        elif command == "evaluate":
            self.evaluate(value)
        elif command == "view" and self.selfplay and (
                value is None or type(value) is int and 0 <= value <= 3):
            s["view_seat"] = value
        elif command == "save":
            self.model.save_policy(
                self.path / f"episode-{s['episode']:06}-{time.time_ns()}.npz",
                dict(mode=s["mode_label"], episode=s["episode"]),
            )
            self.refresh()
        elif command == "load":
            if value not in s["checkpoints"]:
                raise ValueError("Sauvegarde inconnue")
            if s["training"] and self.model._seen and value not in (AUTO, BACKUP):
                # Archives carry no replay: keep the current learner before leaving it.
                self.interrupt()
                self.drain()
                if not self.keep():
                    raise ValueError(self.warning)
                spare = self.path / "avant-chargement.npz"
                if value != spare.name:
                    spare.unlink(missing_ok=True)
                    os.link(self.path / AUTO, spare)
            self.load(value)
            self.steps = 0
            self.finish("unknown")
            self.refresh()
            self.view = None
            self.blank()
            s.update(vision="", message="Modèle chargé")
        elif command == "training" and type(value) is bool:
            if value != s["training"]:
                self.finish("unknown")
                s.update(training=value, epsilon=self.explore if value else 0.0)
        elif command == "epsilon" and type(value) in (float, int) and 0 <= value <= 1:
            self.explore = float(value)
            s["epsilon"] = self.explore if s["training"] else 0.0
        elif (
            command == "speed"
            and s["mode"] == "lab"
            and type(value) is int
            and value in (1, 4, 16)
        ):
            s["speed"] = value
        elif command == "end":
            self.finish("unknown")
        else:
            raise ValueError("Commande ou valeur invalide")

    def slope(self):
        return (self.first - MINIMUM) / EXPLORATION

    def cool(self, count):
        """Exploration decays with the raw experiences."""
        self.explore = max(min(MINIMUM, self.explore), self.explore - count * self.slope())
        self.state["epsilon"] = self.explore

    def act(self, index, obs):
        """Choice of one seat: (action, q, neurons, explored)."""
        role, _, _, policy = self.seat(index)
        actor = policy or self.model
        action, q, neurons = actor.act(obs, 0.0 if policy else self.state["epsilon"])
        if role not in self.activity:
            self.activity[role] = Activity(actor.hidden)
        self.activity[role].add(neurons)
        return action, q, neurons, actor.explored

    def blank(self):
        """No decision to show: its figures leave together, never one without its owner."""
        self.state.update(action=None, explored=None, q=[], neurons=[], brain=None)

    def show(self, index, obs, choice):
        """Publish what the displayed seat really computed for this decision.

        `brain` names its owner, so that it stays right once this seat or this match is over.
        """
        player = self.state["players"][index] if index < len(self.state["players"]) else {}
        role, name, _, policy = self.seat(index)
        actor = policy or self.model
        action, q, neurons, explored = choice
        why = actor.explain(obs, action)
        layers, start = [], 0
        for i, row in enumerate(self.activity[role].layers()):
            layers.append(dict(
                name=f"Couche {i + 1}", **row, values=neurons[start:start + row["size"]],
                contributions=why["layers"][i], bias=why["biases"][i]))
            start += row["size"]
        groups, start = [], 0
        for name_, size in INPUTS:
            groups.append(dict(name=name_, start=start, stop=start + size,
                               contribution=float(sum(why["inputs"][start:start + size]))))
            start += size
        skip = len(why["recall"])
        self.state.update(
            action=action, explored=explored, q=q, neurons=neurons,
            brain=dict(
                version=3, seat=index, role=role, model=name,
                label="J1" if self.state["observe"] else f"Ale {index + 1}",
                character=player.get("character"), character_name=player.get("character_name"),
                color=player.get("color"),
                frozen=bool(policy) or self.state["observe"],  # weights that never learn here
                epsilon=0.0 if policy else self.state["epsilon"],  # of this very decision
                explored=explored, layers=layers,
                window=self.activity[role].count, window_max=2000,
                recall=dict(size=skip, values=obs[:skip].tolist(), contributions=why["recall"],
                            labels=RECALL[:skip], groups=RECALL_GROUPS if skip else []),
                inputs=dict(size=len(obs), values=obs.tolist(), groups=groups, bias=why["biases"][-1]),
                decision=dict(action=action, reference="moyenne des Q", advantage=why["advantage"]),
            ))

    def decide(self, frame, old=None, feedback=None):
        s = self.state
        before = self.pending
        if not old and not self.bridged:
            self.interrupt()
        live = s["mode"] == "live"
        malus = self.still(0, frame, old, bool(feedback and feedback[1])) if live else 0.0
        if self.bridged and live and not s["observe"]:
            self.meters[0].step(frame, self.elapsed, None, idle=self.idle[0])
        # No controller data in observation mode. Never feed a suggestion back as a real hit.
        obs = frame.obs(old, before[2] if old and before and not s["observe"] else None, self.idle[0].inputs)
        if feedback:
            reward, result, parts = feedback
            if parts:
                parts = {**parts, "inactivite": malus}
                reward += malus
                self.meters[0].step(frame, self.elapsed, parts, strike(old, frame), contact(old, frame),
                                    self.idle[0])
            s["reward"] += reward
            s["reward_events"] += reward - unscored(parts)
            if s["training"]:
                self.queue += self.nstep.push(0, before[1], before[2], reward, obs, result is not None)
                if not self.defer:
                    self.drain()
                self.cool(1)
            if result:
                if self.defer:
                    self.outcome = result
                else:
                    self.finish(result)
                return 0
        choice = self.act(0, obs)
        action = choice[0]
        self.steps += 1
        self.show(0, obs, choice)
        if self.evaluation and self.ready:
            self.evaluation.decision(action, choice[2], obs)
        s.update(
            status="running",
            step=s["step"] + 1,
            message="Interception • un seul essai"
            if s["mode"] == "lab"
            else "Observation • tu joues, Ale propose" if s["observe"]
            else "Évaluation • poids figés, sans exploration" if self.evaluation
            else "Évaluation terminée • poids figés" if self.frozen
            else f"Versus local • {len(s['players'])} joueurs",
        )
        self.pending = (frame, obs, action)
        self.view = frame, old
        return 0 if s["observe"] else MASKS[action]

    def snapshot(self):
        with self.lock:
            s, model = self.state, self.model
            state = s.copy()
            state.update(history=self.history.copy(), matches=self.matches.copy(), samples=s["samples"].copy(),
                         players=self.signals())
            stats = model.stats
            state["learning"] = dict(
                n_step=STEPS, gamma=model.gamma, seen=model._seen, updates=model._updates,
                loss=stats["loss"], td_error=stats["td_error"], grad_norm=stats["grad_norm"],
                q_mean=stats["q_mean"],
                replay=dict(count=model._count, capacity=model.capacity, alpha=model.alpha,
                            beta=stats["beta"], events=model.events()))
            # Always the learner, whatever seat is shown.
            state["redo"] = dict(model.recycling(),
                                 active=model.redo and s["training"] and not self.paused and not self.exam)
            now, saving = time.monotonic(), self.saving
            state["options"] = dict(asdict(self.options), capacity=model.capacity, folder=self.path.name,
                                    exam_every=self.every)
            state["link"] = self.link.report() if s["mode"] == "live" else None
            state["saving"] = dict(
                active=bool(self.writer and self.writer.is_alive()), seconds=saving["seconds"],
                age=round(now - saving["at"], 1) if saving["at"] is not None else None, error=saving["error"])
            state["stability"] = self.stability.report() if s["mode"] == "live" else None
            state["exam"] = None
            if self.selfplay:
                state["exam"] = dict(every=self.every, active=bool(self.exam), count=len(self.exams),
                                     next=max(0, self.every - self.played) if self.every else None,
                                     last=self.exams[-1] if self.exams else None, history=self.exams[-50:])
            if self.frozen:  # --evaluate has no learner: nothing that could pass for the figures of the model
                state.update(learning=None, redo=None, transitions=None, updates=None)
            state["evaluations"] = self.evaluations[-50:]
            state["evaluation"] = None
            if self.evaluation:
                trial = self.evaluation.state()
                trial["waiting"] = bool(trial.get("waiting") or not self.ready)
                state["evaluation"] = trial
            if s["mode"] == "live" and not s["observe"]:
                rows = self.finished or self.rows()
                state["metrics"] = dict(
                    scope="mesure" if self.exam and not self.finished
                    else "evaluation" if self.evaluation or self.frozen else "match",
                    seats=[{k: v for k, v in row.items() if k != "sums"} for row in rows])
            state["league"] = None
            if self.league:
                state["league"] = dict(active=True, match=self.match, seats=[
                    dict(zip(("index", "role", "model", "fallback"), (i, *self.seat(i)[:3])))
                    for i in range(4)])
            if self.warning:
                state["message"] += " • " + self.warning
            if self.low_space:
                state["message"] += " • Espace faible, générations suspendues, sauvegarde automatique active"
            view = self.view
        if view:
            state["vision"] = view[0].vision(view[1], state["observe"], self.selfplay)
        return state

    def encode(self):
        """The state as JSON. Old rows are encoded once: a long encoding would hold up the game."""
        state, kept = self.snapshot(), {}

        def rows(items):
            texts = []
            for row in items:
                known = self.texts.get(id(row))
                kept[id(row)] = known if known and known[0] is row else (row, json.dumps(row, allow_nan=False))
                texts.append(kept[id(row)][1])
            return "[" + ", ".join(texts) + "]"

        def body(values):
            return "{" + ", ".join(f'"{key}": {value}' for key, value in values.items()) + "}"

        long, exam = {key: rows(state.pop(key)) for key in ("history", "matches", "evaluations")}, state["exam"]
        texts = {key: json.dumps(value, allow_nan=False) for key, value in state.items()}
        if exam:
            former = rows(exam.pop("history"))
            texts["exam"] = body({**{key: json.dumps(value) for key, value in exam.items()}, "history": former})
        self.texts = kept
        return body({**texts, **long}).encode()

    def lab(self):
        if self.paused:
            return
        if self.drill is None:
            self.drill = Drill(self.seed + self.state["episode"])
        if self.pending is None:
            self.decide(self.drill.frame)
        else:
            feedback = (*self.drill.step(self.pending[2]), None)
            self.decide(self.drill.frame, self.pending[0], feedback)

    def four(self, frame):
        """Four Ale seats, separate trajectories. Ale 1 anchors episode stats."""
        s = self.state
        seats = (frame.me, *frame.others)
        if not table(seats):
            self.interrupt()
            self.blank()
            s.update(status="waiting", message="Autojeu • choisir quatre joueurs sans équipes")
            return bytes(4)
        seats = tuple(replace(p, cpu=False) for p in seats)
        previous = self.pending or {}
        pending, experiences, shown = {}, [], {}
        masks = bytearray(4)
        result = None
        self.view = (replace(frame, me=seats[0], others=seats[1:]), None)
        for row in s["players"]:
            row["target"] = False
        for i, player in enumerate(seats):
            role, name, fallback, policy = self.seat(i)
            row = s["players"][i]
            row.update(kind="ale", label=f"Ale {i+1}", move=None,
                       role=role, model=name, fallback=fallback)
            current = replace(frame, me=player, others=seats[:i] + seats[i+1:])
            old, before, action = previous.get(i, (None, None, None))
            parts, done = self.judge(old, current) if old else ({}, None)
            active = playable(current)
            if not old:
                self.queue += self.nstep.cut(i)
                if not self.bridged:
                    self.meters[i].cut()
                    self.idle[i].cut()
            if not active and not done:
                self.idle[i].cut()
                continue
            malus = self.still(i, current, old, done)
            obs = current.obs(old, action, self.idle[i].inputs)
            if self.bridged:
                self.meters[i].step(current, self.elapsed, None, idle=self.idle[i])
            if old:
                parts = {**parts, "inactivite": malus}
                reward = sum(parts.values())
                self.meters[i].step(current, self.elapsed, parts, strike(old, current), contact(old, current),
                                    self.idle[i])
                if i == 0 and not self.exam:
                    s["reward"] += reward
                    s["reward_events"] += reward - unscored(parts)
                    result = done
                if s["training"] and not policy:
                    experiences.append((i, before, action, reward, obs, bool(done)))
            if not active or done:
                continue
            choice = self.act(i, obs)
            if i == 0 and self.exam:
                self.exam[0].decision(choice[0], choice[2], obs)
            pending[i] = (current, obs, choice[0])
            shown[i] = (current, old, obs, choice)
            masks[i] = MASKS[choice[0]]
            row["move"] = s["actions"][choice[0]]
        if shown:
            i = s["view_seat"] if s["view_seat"] in shown else min(shown)
            current, old, obs, choice = shown[i]
            self.view = (current, old)
            s["players"][current.rivals[0].index]["target"] = True
            self.show(i, obs, choice)
            s["message"] = (f"Mesure • vision Ale {i+1} • Ale 1 figée contre 3 références" if self.exam else
                            f"{'Ligue' if self.league else 'Autojeu'} • vision Ale {i+1} • bilan Ale 1")
        else:
            self.blank()
            s.update(message=f"{'Ligue' if self.league else 'Autojeu'} • attente du service")
        s.update(status="running" if pending else "waiting")
        if not self.exam:
            s["step"] += len(pending)
            self.steps += 0 in pending  # the episode is Ale 1's, like its rewards
        self.pending = pending
        self.feedback = experiences, result
        return bytes(masks)

    def judge(self, old, new):
        return judge(old, new, approach=self.options.approach, danger=self.options.danger)

    def update_four(self, sock=None):
        # Train and save after replying, outside the game's input deadline.
        experiences, result = self.feedback
        self.feedback = None
        for i, before, action, reward, obs, done in experiences:
            self.queue += self.nstep.push(i, before, action, reward, obs, done)
            self.state["samples"][i] += 1
        # A seat that left the stage without a KO starts a new trajectory later.
        for i in range(4):
            if i not in (self.pending or {}):
                self.queue += self.nstep.cut(i)
        if self.state["training"]:
            self.drain(sock)
        if experiences:
            self.cool(len(experiences))
        if result:
            self.checkpoint(result)

    def checkpoint(self, result):
        """Close Ale 1's episode while the other seats go on."""
        kept = self.pending, self.nstep, self.meters, self.idle, self.vertical, self.severed, self.bridged
        self.nstep, self.meters, self.idle, self.vertical = NStep(STEPS, self.model.gamma), [], [], Vertical()
        self.finish(result)
        self.pending, self.nstep, self.meters, self.idle, self.vertical, self.severed, self.bridged = kept

    def rematch(self):
        """Whether to ask for another match, decided before the slow bookkeeping.

        A finished --evaluate series stops on the result screen. The next match is then
        started by hand, with or without a new series launched from the interface.
        """
        if not self.frozen:
            return True
        if self.evaluation is None:
            return False
        done = len(self.evaluation.results) + bool(self.ready and self.evaluation.counting)
        return done < self.evaluation.target

    def end_match(self):
        """Result from the last frame seen; an unfinished board stays unknown."""
        s = self.state
        others = s["players"][1:]
        result = "unknown"
        if others:
            if not s["players"][0]["alive"]:
                result = "loss"
            elif not any(p["alive"] for p in others):
                result = "win"
                s["placement"] = 1
        self.in_match, self.board = False, None
        self.interrupt()
        self.finished = self.rows(live=False)
        again = self.rematch()
        if self.evaluation:
            self.steps, s["reward"], s["reward_events"] = 0, 0.0, 0.0
            if self.ready and self.evaluation.end(result, s["placement"], self.meters[0].sums()):
                self.conclude(True)
            self.ready = True
        elif self.exam:
            self.examined(result)
        elif not self.frozen:
            self.played += s["training"]  # weights that do not change need no other measure
            self.record(
                "matches",
                self.matches,
                result=result,
                placement=s["placement"],
                players=len(s["players"]),
                character=s["players"][0]["character"] if s["players"] else None,
                opponents=[dict(kind=p["kind"], character=p["character"], role=p["role"], model=p["model"])
                           for p in others],
                training=s["training"],
                source=self.generation,
                metrics=self.finished,
            )
            self.finish("unknown", closing=True)
            if self.league:
                self.draw()
        s.update(status="waiting", message="Revanche demandée" if again else OVER)
        return again

    def exchange(self, data, addr, sock, received, read=None):
        """Answer the game first, then learn. received is when the packet reached this machine.

        read is when it was taken from the queue: a packet that waited there too long was
        already given up by the game, so that its action must be treated as never played.
        """
        # The rematch deadline is shorter than a full replay save.
        observe = self.state["observe"]
        if (not observe and not self.paused and data[4:] == END
                and int.from_bytes(data[:4], "little") != self.last_seq):
            sock.sendto(data[:4] + bytes([self.rematch()]), addr)
            self.packet(data, received)
            return
        self.defer = True
        try:
            reply = self.packet(data, received)
        except ValueError:
            self.link.invalid()
            self.sever()
            reply = 0
        finally:
            self.defer = False
        if observe:
            return
        now = time.monotonic()
        late, wait = now - received >= DEADLINE, max(0.0, (read or received) - received)
        if not late:
            if self.selfplay and len(data) != 8:
                payload = reply if isinstance(reply, bytes) else bytes(4)
            else:
                payload = bytes([reply])
            sock.sendto(data[:4] + payload, addr)
        (self.link.late if late else self.link.answered)(now - received, wait)
        if self.feedback is not None:
            self.update_four(sock)
        if late:
            # The previous action was played, but this new one missed the deadline.
            self.sever()
        self.drain(sock)
        if self.outcome:
            result, self.outcome = self.outcome, None
            self.finish(result)
        self.link.learned(time.monotonic() - now)

    def packet(self, data, received=None):
        self.feedback = None
        self.bridged = False
        if len(data) < 8 or data[4] != VERSION:
            self.state["message"] = "Passerelle ancienne • relancer bridge/build.sh"
            return 0
        seq = int.from_bytes(data[:4], "little")
        now = time.monotonic() if received is None else received
        if self.last_seq is not None and seq == self.last_seq:
            return 0
        self.link.packet()
        self.elapsed = max(0.0, now - self.last_packet)
        silent = self.elapsed > 2
        if self.last_seq is None or seq < self.last_seq:  # first packet, or the game started again
            self.interrupt()
        else:
            if seq - self.last_seq > 1:
                self.link.gap(seq - self.last_seq - 1)
                self.sever()
            if self.elapsed > 0.5:
                if self.in_match and not self.paused:
                    self.link.silence()
                self.sever()
        self.last_seq = seq
        self.last_packet = now
        if self.paused:
            return 0
        s = self.state
        if data[4:] == END:
            if s["observe"]:
                self.interrupt()
                return 0
            return int(self.end_match())
        frame = decode(data)
        me, others = frame.me, frame.others
        alive = sum(p.lives > 0 for p in others)
        rows = frame.roster(s["observe"])
        for row in rows:
            row.update(role=None, model=None, fallback=None, idle=None)
        if not self.selfplay:
            role, name, _, _ = self.seat(0)
            rows[0].update(role=role, model=name)
        s.update(
            players=rows,
            lives=me.lives,
            other_lives=others[0].lives if len(others) == 1 else None,
            placement=None if me.lives > 0 else (s["placement"] or max(2, alive + 1)),
        )
        players = (me, *others)
        # A match left without a rematch: this board is a new one. Before any KO the
        # counters cannot tell, but an untouched board after a silence can.
        new = not self.board or evaluation.restarted(self.board, players) or silent and fair(players)
        if new:
            self.interrupt()
            self.meters, self.finished = self.fresh(), None
            if self.board and self.evaluation:
                self.ready = True
            self.examine(players)
        elif self.severed:
            self.reconnect(players, now)
        self.in_match, self.board, self.board_at = True, players, now
        frame = self.vertical.step(frame, self.elapsed)
        if self.exam:
            self.exam[0].frame(frame)
        if self.evaluation and self.ready:
            self.evaluation.frame(frame)
        if self.selfplay:
            return self.four(frame)
        if allied(frame):
            self.interrupt()
            s.update(status="waiting", message="Équipes non prises en charge • FFA")
            return 0
        old = self.pending[0] if self.pending else None
        if old and len(old.others) != len(others):
            old = None
            self.interrupt()
        feedback = None
        if old and not s["observe"]:
            parts, result = self.judge(old, frame)
            feedback = sum(parts.values()), result, parts
        if feedback and feedback[1]:
            return self.decide(frame, old, feedback)
        if not playable(frame):
            self.interrupt()
            s.update(
                status="waiting",
                message="En attente du service"
                if me.lives > 0
                else f"J1 éliminé • {alive} en jeu" if s["observe"]
                else f"Ale est éliminée • {alive} en jeu",
            )
            return 0
        return self.decide(frame, old, feedback)

    def close(self):
        """Clean stop: nothing learned is lost, an unfinished evaluation is marked as such."""
        if self.evaluation:
            self.conclude(False)
        if self.state["observe"] or self.frozen:
            return
        self.interrupt()
        self.drain()
        self.settle()
        if self.model._seen:
            self.keep()


def handler(session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, code=200, mime="text/html"):
            asset = isinstance(data, bytes)
            body = data if asset else json.dumps(data, allow_nan=False).encode()
            self.send_response(code)
            kind = mime if asset else "application/json"
            if kind != "image/png":
                kind += "; charset=utf-8"
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/overlay", "/index.html"):
                self.send((ROOT / "web/index.html").read_bytes())
            elif path in ("/app.js", "/style.css"):
                mime = "text/javascript" if path.endswith(".js") else "text/css"
                self.send((ROOT / "web" / path[1:]).read_bytes(), mime=mime)
            elif path == "/state":
                self.send(session.encode(), mime="application/json")
            elif path in {f"/portrait/{name}.png" for name in CHARACTERS}:
                try:
                    self.send((PORTRAITS / path[10:]).read_bytes(), mime="image/png")
                except FileNotFoundError:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            hosts = [
                f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")
            ]
            if (
                self.path != "/control"
                or self.headers.get("Host") not in hosts
                or self.headers.get("Origin")
                not in (None, "http://" + self.headers["Host"])
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(403)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 1024:
                    raise ValueError("Taille incorrecte")
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict):
                    raise ValueError("Objet JSON attendu")
                with session.lock:
                    session.control(body.get("command"), body.get("value"))
            except (ValueError, OSError) as exc:
                self.send(dict(ok=False, error=str(exc)), 400)
            else:
                self.send(dict(ok=True))

    return Handler


def receive(sock):
    """(data, address, arrival, reading), both times on the monotonic clock."""
    data, extra, _, addr = sock.recvmsg(1024, 64)
    read, waited = time.monotonic(), 0.0
    for level, kind, value in extra:
        if (level, kind) == (socket.SOL_SOCKET, TIMESTAMP) and len(value) == 16:
            seconds, nanoseconds = struct.unpack("qq", value)
            waited = time.time() - seconds - nanoseconds / 1e9
    return data, addr, read - (waited if 0 < waited < 60 else 0.0), read  # a clock set back counts for nothing


def run(session, port, play=False):
    s = session.state
    live = s["mode"] == "live"
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
        ThreadingHTTPServer(("127.0.0.1", port), handler(session)) as http,
    ):
        if live:
            sock.bind(("127.0.0.1", 19863 if session.selfplay else 19862 if s["observe"] else 19861))
            sock.settimeout(0.2)
            sock.setsockopt(socket.SOL_SOCKET, TIMESTAMP, 1)
            session.background = True
        # The interface must hand the interpreter back well within the deadline of the game.
        sys.setswitchinterval(0.0005)
        gc.collect()
        gc.freeze()
        game = None
        if play:
            env = dict(os.environ, ALE_SELFPLAY="1" if session.selfplay else "0", ALE_OBSERVE="1" if s["observe"] else "0")
            game = subprocess.Popen(["bash", ROOT / "bridge/play.sh"], env=env)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        print(f"http://127.0.0.1:{port} • {s['mode']}", flush=True)
        start = time.monotonic()
        steps = s["step"]
        seen, updates = s["transitions"], s["updates"]
        try:
            while game is None or game.poll() is None:
                tick = time.monotonic()
                if live:
                    try:
                        data, addr, received, read = receive(sock)
                    except TimeoutError:
                        if tick - session.last_packet > 1:
                            with session.lock:
                                session.interrupt()  # the next packet would do it, but may never come
                        if not session.paused and tick - session.last_packet > 1:
                            s.update(
                                status="waiting",
                                fps=0.0, rate=0.0, updates_rate=0.0,
                                message="Observation • héberger un salon privé en J1"
                                if s["observe"] else "Autojeu • Versus local J1 + 3 CPU" if session.selfplay
                                else OVER if session.kept and not session.evaluation else "Lancer un Versus local • 2 à 4 joueurs",
                            )
                        continue
                    with session.lock:
                        session.exchange(data, addr, sock, received, read)
                else:
                    with session.lock:
                        session.lab()
                    time.sleep(max(0, 0.05 / s["speed"] - (time.monotonic() - tick)))
                if tick - start >= 1:
                    s["fps"] = round((s["step"] - steps) / (tick - start), 1)
                    s["rate"] = round(max(0, s["transitions"] - seen) / (tick - start), 1)
                    s["updates_rate"] = round(max(0, s["updates"] - updates) / (tick - start), 1)
                    seen, updates = s["transitions"], s["updates"]
                    steps, start = s["step"], tick
        except KeyboardInterrupt:
            pass
        finally:
            http.shutdown()
            with session.lock:
                session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["lab", "live"])
    parser.add_argument(
        "--play", action="store_true", help="Lancer aussi la copie locale de LLBlaze"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--selfplay", action="store_true", help="Quatre Ale en Versus local")
    modes.add_argument("--league", action="store_true", help="Deux Ale apprennent face à deux archives figées")
    modes.add_argument(
        "--evaluate", nargs="?", const=REFERENCE, metavar="MODELE",
        help="Évaluer un modèle figé contre les CPU, sans exploration ni apprentissage (défaut : modèle initial)",
    )
    modes.add_argument("--observe", action="store_true", help="Hôte privé J1, observation seule")
    parser.add_argument("--matches", type=int, default=5, help="Nombre de matchs complets à évaluer")
    parser.add_argument("--label", default="", help="Niveau des CPU et terrain, non détectés par la passerelle")
    parser.add_argument("--no-redo", dest="redo", action="store_false",
                        help="Ne pas recycler les neurones dormants")
    parser.add_argument("--lr", type=float, default=RATE, help="Pas d’apprentissage, 0.0005 jusqu’à la V3.3")
    parser.add_argument("--memory", type=int, default=MEMORY, help="Expériences gardées en mémoire, 20000 jusqu’à la V3.3")
    parser.add_argument("--mirror", action="store_true", help="Apprendre aussi les situations inversées gauche-droite")
    parser.add_argument("--no-approach", dest="approach", action="store_false",
                        help="Sans guide renforcé vers une balle verticale éloignée")
    parser.add_argument("--no-danger", dest="danger", action="store_false",
                        help="Sans bonus pour une frappe dangereuse")
    parser.add_argument("--exam-every", type=int, default=EXAMS, metavar="N",
                        help="Autojeu et ligue, une mesure contre 3 références fixes tous les N matchs, 0 pour aucune")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    for option in ("selfplay", "league", "evaluate"):
        if getattr(args, option) and args.mode != "live":
            parser.error(f"--{option} nécessite le mode live")
    if args.observe and args.mode != "live":
        parser.error("--observe nécessite le mode live")
    if args.play and args.mode != "live":
        parser.error("--play nécessite le mode live")
    if args.play and not (ROOT / ".local/current/LLBlaze.x86_64").is_file():
        parser.error("Préparer la copie avec bash bridge/build.sh")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        session = Session(args.mode, args.runs, observe=args.observe, selfplay=args.selfplay,
                          league=args.league, evaluate=args.evaluate, matches=args.matches,
                          label=args.label, exams=args.exam_every, redo=args.redo, lr=args.lr,
                          memory=args.memory, mirror=args.mirror, approach=args.approach, danger=args.danger)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    run(session, args.port, args.play)
