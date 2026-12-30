"""Behaviour of one seat, measured once per real step. Pure observation, no learning.

Meter keeps raw sums that add up exactly across matches; report() makes them readable.
Link counts how the game is answered: packets, holes and latencies.
"""

import math

import numpy as np

from arena import PHASES, distance, playable

PENALTY = "inactivite"  # the reward part paid for staying in a corner
UNSCORED = ("potentiel", PENALTY, "danger")  # steering, penalty and bonus, left out of events
LIVE = PHASES["en jeu"] | PHASES["figée"]
CORNER = 0.10  # share of the width, from either wall
UPRIGHT = 0.01  # straight up or down: less than this across, more than this along the vertical
BLOCKED = 1.0  # seconds from which a vertical sequence is a block
IDLED = 1.0  # seconds an inactivity sequence must exceed to count, then from its start
# Sums added up like ADDED, plus idle_longest. Absent from matches where inactivity was not measured.
IDLE = ("idle", "idle_base", "idle_count")
EPSILON = 1e-9
DEADLINE_MS, GAME_MS = 6, 8  # the latest answer still sent, what the game itself waits for
WINDOW = 2000  # latest values behind the percentiles of the link
COUNTS = ("packets", "answered", "late", "missing", "holes", "silences", "invalid", "cuts", "bridged")
ADDED = ("steps", "seconds", "corner", "vertical", "columns", "live", "distance", "distance_x",
         "speed", "hits", "offensive")


def empty():
    return dict(dict.fromkeys(ADDED, 0), longest=0.0, speed_max=None, parts={})


def merge(rows):
    """Sums of several matches: added up, except the maxima."""
    total = empty()
    for row in rows:
        for key in ADDED:
            total[key] += row[key]
        total["longest"] = max(total["longest"], row["longest"])
        if row["speed_max"] is not None:
            total["speed_max"] = max(total["speed_max"] or 0.0, row["speed_max"])
        for name, value in row["parts"].items():
            total["parts"][name] = total["parts"].get(name, 0.0) + value
        if "idle" in row:
            for key in IDLE:
                total[key] = total.get(key, 0) + row[key]
            total["idle_longest"] = max(total.get("idle_longest", 0.0), row["idle_longest"])
    return total


def ratio(value, total):
    return value / total if total > 0 else None


def report(sums, current=None):
    """Readable figures, None when not measurable yet. `current` holds the live values.

    reward.total is no score, the guide grows even when Ale stands still: compare reward.events.
    """
    seconds, live = sums["seconds"], sums["live"]
    minutes = seconds / 60
    row = dict(
        steps=sums["steps"],
        seconds=seconds,
        corner=dict(seconds=sums["corner"], share=ratio(sums["corner"], seconds)),
        vertical=dict(
            seconds=sums["vertical"],
            share=ratio(sums["vertical"], seconds),
            count=sums["columns"],
            longest=sums["longest"],
        ),
        idle=dict(
            seconds=sums["idle"],
            share=ratio(sums["idle"], sums["idle_base"]),  # of the measured seconds only
            count=sums["idle_count"],
            longest=sums["idle_longest"],
            malus=sums["parts"].get(PENALTY, 0.0),
        ) if "idle" in sums else None,
        distance=ratio(sums["distance"], live),
        distance_x=ratio(sums["distance_x"], live),
        hits=dict(
            count=sums["hits"],
            per_minute=ratio(sums["hits"], minutes),
            offensive=sums["offensive"],
            offensive_per_minute=ratio(sums["offensive"], minutes),
        ),
        ball=dict(speed_mean=ratio(sums["speed"], live), speed_max=sums["speed_max"]),
        reward=dict(
            total=sum(sums["parts"].values(), 0.0),
            events=sum((v for name, v in sums["parts"].items() if name not in UNSCORED), 0.0),
            parts=dict(sums["parts"]),
        ),
    )
    if current:
        row["vertical"]["current"] = current["current"]
        row["hits"]["since"] = current["since"]
        if row["idle"]:
            row["idle"].update(current=current["idle"], active=current["active"])
    return row


class Meter:
    """One seat. A column is the ball going straight up and down under one owner."""

    def __init__(self):
        self.total = empty()
        self.since = None  # active seconds since this seat last hit
        self.cut()

    def cut(self):
        """The trajectory was interrupted: the running sequences stop, no time is added."""
        self.column = None
        self.idle_now = self.idle_counted = 0.0
        self.idle_active = False

    def step(self, frame, dt, parts=None, hit=False, offensive=False, idle=None):
        """frame as this seat sees it, dt real seconds since its previous step.

        hit is any strike that sent the ball off, offensive one that is paid.
        idle is the seat's inactivity tracker (seconds, active), after its own step.
        Across a short hole: one step without parts, dt the whole time, running sequences go on.
        """
        total = self.total
        dt = float(dt) if 0 < dt < math.inf else 0.0
        total["steps"] += 1
        for name, value in (parts or {}).items():  # also on the terminal step
            total["parts"][name] = total["parts"].get(name, 0.0) + float(value)
        active = playable(frame)
        if active:
            total["seconds"] += dt
            if self.since is not None:
                self.since += dt
        if idle is not None:
            self.loiter(idle, dt if active else 0.0)
        total["offensive"] += bool(offensive)
        if hit:
            total["hits"] += 1
            self.since = 0.0
            self.column = None
        if not active:
            self.column = None  # not cut(): the inactivity sequence is only frozen
            return
        me = frame.me
        if me.x < CORNER or me.x > 1 - CORNER:
            total["corner"] += dt
        if frame.phase not in LIVE:
            self.column = None
            return
        total["live"] += dt
        total["distance"] += math.hypot(me.x - frame.bx, me.y - frame.by) * dt
        total["distance_x"] += float(distance(frame)) * dt
        total["speed"] += float(frame.speed) * dt
        total["speed_max"] = max(total["speed_max"] or 0.0, float(frame.speed))
        self.follow(frame, dt)

    def loiter(self, idle, dt):
        """A sequence counts once it goes past IDLED, its first second included, then as it grows.

        Its seconds stand still while frozen and go back when a new sequence starts.
        """
        total, seconds = self.total, float(idle.seconds)
        for key in IDLE:
            total.setdefault(key, 0)
        total.setdefault("idle_longest", 0.0)
        total["idle_base"] += dt
        if seconds < self.idle_now - EPSILON:
            self.idle_counted = 0.0
        self.idle_now, self.idle_active = seconds, bool(idle.active)
        if seconds <= IDLED + EPSILON:
            return
        # Never more than the time this seat was measured, whatever the tracker carried over.
        more = min(seconds - self.idle_counted, total["idle_base"] - total["idle"])
        if more > 0:
            total["idle_count"] += not self.idle_counted
            total["idle"] = min(total["idle"] + more, total["idle_base"])  # not an ulp above
            self.idle_counted += more
            total["idle_longest"] = max(total["idle_longest"], self.idle_counted)

    def follow(self, frame, dt):
        """Starts in flight only, lasts through freezes until the ball leans, stops or changes hands."""
        flying = frame.phase in PHASES["en jeu"]
        upright = abs(frame.dir_x) < UPRIGHT < abs(frame.dir_y)  # a still ball has no direction
        column = self.column
        if column is None or frame.owner != column["owner"] or flying and not upright:
            self.column = dict(owner=frame.owner, seconds=0.0, block=False) if flying and upright else None
            return
        column["seconds"] += dt
        self.total["vertical"] += dt
        if column["seconds"] >= BLOCKED - EPSILON:
            self.total["columns"] += not column["block"]
            column["block"] = True
            self.total["longest"] = max(self.total["longest"], column["seconds"])

    def sums(self):
        return dict(self.total, parts=dict(self.total["parts"]))

    def report(self):
        current = dict(current=self.column["seconds"] if self.column else 0.0, since=self.since,
                       idle=self.idle_now, active=self.idle_active)
        return report(self.sums(), current)


class Ring:
    """The latest WINDOW durations, in seconds."""

    def __init__(self):
        self.values = np.zeros(WINDOW)
        self.count = self.cursor = 0

    def add(self, value):
        if 0 <= value < math.inf:  # also refuses NaN
            self.values[self.cursor] = value
            self.cursor = (self.cursor + 1) % WINDOW
            if self.count < WINDOW:
                self.count += 1

    def summary(self):
        """Percentiles (linear, as np.percentile) and maximum in milliseconds, None while empty."""
        row = dict.fromkeys(("p50", "p95", "p99", "max"))
        if self.count:
            data, last = np.sort(self.values[:self.count]), self.count - 1
            for name, share in zip(row, (0.5, 0.95, 0.99, 1.0)):
                at = last * share
                low = int(at)
                below, above = float(data[low]), float(data[min(low + 1, last)])
                row[name] = round(1000 * (below + (above - below) * (at - low)), 2)
        return row


class Link:
    """The game link since launch. Called on every decision before its deadline: keep it trivial.

    latency goes from reception to answer, sent or too late; wait is the part spent before
    reading the packet; learn is the work done after answering.
    """

    def __init__(self):
        self.clear()

    def clear(self):
        self.counts = dict.fromkeys(COUNTS, 0)
        self.latency, self.wait, self.learn = Ring(), Ring(), Ring()

    def packet(self):
        self.counts["packets"] += 1

    def answered(self, latency, wait):
        self.counts["answered"] += 1
        self.latency.add(latency)
        self.wait.add(wait)

    def late(self, latency, wait):
        """An answer not sent, it missed the deadline."""
        self.counts["late"] += 1
        self.latency.add(latency)
        self.wait.add(wait)

    def gap(self, missing):
        """One hole of `missing` sequence numbers never received."""
        if missing > 0:
            self.counts["missing"] += int(missing)
            self.counts["holes"] += 1

    def silence(self):
        self.counts["silences"] += 1

    def invalid(self):
        self.counts["invalid"] += 1

    def cut(self, bridged=False):
        """A broken trajectory; bridged when vertical and inactivity sequences go on across it."""
        self.counts["cuts"] += 1
        if bridged:
            self.counts["bridged"] += 1

    def learned(self, seconds):
        self.learn.add(seconds)

    def report(self):
        """state.link; window is the number of answers behind the latency percentiles."""
        return dict(deadline_ms=DEADLINE_MS, game_ms=GAME_MS, **self.counts, latency=self.latency.summary(),
                    wait=self.wait.summary(), learn=self.learn.summary(), window=self.latency.count)
