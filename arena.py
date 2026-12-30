"""Sensor coordinates are fractions of stage width and height, origin bottom left."""

import base64
import io
import math
import os
import random
import struct
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

KEYS = {
    "Repos": 0,
    "Gauche": 1,
    "Droite": 2,
    "Saut": 16,
    "Frappe": 32,
    "Amorti": 64,
    "Saisie": 128,
    "Saut ←": 17,
    "Saut →": 18,
    "Frappe basse": 40,  # plunging strike in the air; the real smash is Frappe ←/→ there
    "Lob": 36,
    "Frappe ←": 33,
    "Frappe →": 34,
    # Added in V3, after the first 13 so older transitions keep their meaning.
    "Haut": 4,
    "Bas": 8,
    "Frappe basse ←": 41,
    "Frappe basse →": 42,
    "Amorti ←": 65,
    "Amorti →": 66,
    "Amorti bas": 72,
}
MASKS = list(KEYS.values())


# Order of the game's Character enum. The network sees it as a one-hot vector.
CHARACTERS = {
    "kid": "Raptor",
    "robot": "Switch",
    "candy": "Candyman",
    "boom": "Sonata",
    "croc": "Latch",
    "pong": "Dice",
    "boss": "Doombox",
    "cop": "Nitro",
    "electro": "Grid",
    "skate": "Jet",
    "graf": "Toxic",
    "bag": "Dust & Ashes",
}
CHARACTER_KEYS = list(CHARACTERS)
IDENTITY = len(CHARACTERS) + 1  # the last cell means unknown
SLOT = 9 + IDENTITY
VERSION = 3  # bridge protocol, fifth byte of every packet

# Order of the game's PlayerState, HitPauseState and BallState enums.
STATES = 10
PAUSES = 4  # swing, special, bunt, grab; the next value means none
PHASES = {
    "en jeu": {0},
    "figée": {6},
    "service": {1, 2, 3, 4, 5, 21},
    "tenue": {11, 12, 20, 22, 23},
    "amortie": {19},
    "spéciale": {7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 24, 25},
    "absente": {26, 27, 28},
}
HELD = (1, 2, 4, 8, 16, 32, 64, 128)

# Named blocks of the observation, in order. The first 105 inputs are those of V2.
INPUTS = [
    ("Joueur, cible et balle", 24),
    ("Vies", 2),
    ("Personnage d'Ale", IDENTITY),
    ("Adversaire 1", SLOT),
    ("Adversaire 2", SLOT),
    ("Adversaire 3", SLOT),
    ("État d'Ale", STATES + PAUSES),
    ("Corps d'Ale", 7),
    ("Énergie et charge", 5),
    ("État de la balle", len(PHASES)),
    ("Vol de la balle", 5),
    ("Touches tenues", len(HELD) + 1),
    # Added in V3.2, after the first 152 so older weights keep their meaning.
    ("Inactivité", 2),
    # Added in V3.4, after the first 154.
    ("Balle selon le regard", 8),
]
OBS_SIZE = sum(size for _, size in INPUTS)
# The game's own trail colours, one per team. In a free-for-all each player is a team.
COLORS = ["#e64638", "#228be7", "#e5d044", "#49e049"]
NEUTRAL = "#ffffff"


# Images from the player's own installation, kept outside the repository.
PORTRAITS = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "lethal-neuro-blaze/portraits"
)
FACE = 38
faces = {}


def face(character):
    """Small cached portrait, or None when it is unknown, missing or unreadable."""
    if not 0 <= character < len(CHARACTERS):
        return None
    path = PORTRAITS / f"{CHARACTER_KEYS[character]}.png"
    if path not in faces:
        try:
            with Image.open(path) as im:
                faces[path] = im.convert("RGBA").resize((FACE, FACE), Image.LANCZOS)
        except (OSError, ValueError):
            return None  # not cached, so images installed later appear
    return faces[path]


def one_hot(value, size):
    return [float(value == k) for k in range(size)]


def identity(character):
    cells = [0.0] * IDENTITY
    cells[character if 0 <= character < len(CHARACTERS) else -1] = 1.0
    return cells


@dataclass(frozen=True)
class Player:
    index: int
    x: float
    y: float
    hp: float = 1
    lives: int = 1
    kills: int = 0
    deaths: int = 0
    character: int = -1
    team: int = -1
    cpu: bool = True
    active: bool = True
    state: int = 0  # PlayerState
    pause: int = PAUSES  # HitPauseState
    ground: bool = True
    left_wall: bool = False
    right_wall: bool = False
    right: bool = True  # facing right
    hittable: bool = True  # by the ball
    full: bool = False  # enough energy for the special
    charging: bool = False
    jumps: int = 0  # air jumps left
    energy: float = 0.0  # share of a full gauge
    charge: float = 0.0  # share of the longest charge
    clock: float = 0.0  # seconds in the current ability state
    stun: float = 0.0  # seconds of hitstun left

    @property
    def visible(self):
        """On the stage right now, neither eliminated nor waiting to respawn."""
        return (
            self.active and self.lives > 0 and inside(self.x) and inside(self.y)
        )

    @property
    def color(self):
        return COLORS[self.team if 0 <= self.team < len(COLORS) else self.index]

    @property
    def label(self):
        if self.index == 0:
            return "ALE"
        return f"{'CPU ' if self.cpu else 'J'}{self.index + 1}"


def inside(v):
    return -0.2 <= v <= 1.2


@dataclass(frozen=True)
class Frame:
    me: Player
    others: tuple  # one to three opponents
    bx: float
    by: float
    owner: int = -1
    active: bool = True
    phase: int = 0  # BallState
    hittable: bool = True  # by players
    speed: float = 0.0  # stored speed in pixels per frame, even while the ball is frozen
    dir_x: float = 0.0
    dir_y: float = 0.0
    stun: float = 0.0  # seconds before a frozen ball leaves
    ratio: float = 0.41  # stage height over width, both in pixels
    vertical: float = 0.0  # how long the ball has kept bouncing up and down, see Vertical

    @property
    def rivals(self):
        """Visible opponents, nearest first."""
        return sorted(
            (p for p in self.others if p.visible),
            key=lambda p: (p.x - self.me.x) ** 2 + (p.y - self.me.y) ** 2,
        )

    def player(self, index):
        return next((p for p in (self.me, *self.others) if p.index == index), None)

    @property
    def gap(self):
        """Distance between Ale and the ball, in stage widths."""
        return math.hypot(self.bx - self.me.x, (self.by - self.me.y) * self.ratio)

    def aim(self, old, target):
        """The ball as Ale faces it. Nothing here changes when the stage is mirrored."""
        me = self.me
        side = 1.0 if me.right else -1.0
        ahead, above = side * (self.bx - me.x), self.by - me.y
        return [
            ahead,  # positive in front of Ale, negative behind her back
            ahead / 0.1,  # the same up close, where a strike is decided
            above / 0.3,
            self.gap,
            in_play(self) and reachable(ahead, above),
            (old.gap - self.gap) * 10,  # positive when they get closer
            side * (target.x - me.x),
            self.vertical,
        ]

    def obs(self, old, action, idle=(0.0, 0.0)):
        """OBS_SIZE inputs, laid out as INPUTS. The first 105 are those of V2.

        action is the index really played before this frame, or None when unknown.
        idle is Idle.inputs of this seat, already stepped to this frame.
        """
        old = old or self
        mask = 0 if action is None else MASKS[action]
        me, was = self.me, old.me
        rivals = self.rivals
        target = rivals[0] if rivals else self.others[0]
        before = old.player(target.index) or target
        dx, dy = self.bx - me.x, self.by - me.y
        values = [
            me.x,
            me.y,
            target.x,
            target.y,
            self.bx,
            self.by,
            dx,
            dy,
            abs(dx),
            abs(dy),
            target.x - me.x,
            target.y - me.y,
            (me.x - was.x) * 10,
            (me.y - was.y) * 10,
            (target.x - before.x) * 10,
            (target.y - before.y) * 10,
            (self.bx - old.bx) * 10,
            (self.by - old.by) * 10,
            me.hp,
            target.hp,
            self.owner == me.index,
            self.owner == target.index,
            self.active,
            bool(mask & 32),
            me.lives / 10,
            sum(p.lives > 0 for p in self.others) / 3,
            *identity(me.character),
        ]
        for p in rivals:
            before = old.player(p.index) or p
            values += [
                1.0,
                p.x - me.x,
                p.y - me.y,
                (p.x - before.x) * 10,
                (p.y - before.y) * 10,
                p.hp,
                p.lives / 10,
                self.owner == p.index,
                p.cpu,
                *identity(p.character),
            ]
        values += [0.0] * (3 - len(rivals)) * SLOT
        # Only what Ale's own player would feel. Rivals keep the V2 inputs.
        values += [
            *one_hot(me.state, STATES),
            *one_hot(me.pause, PAUSES),
            me.ground,
            me.left_wall,
            me.right_wall,
            1.0 if me.right else -1.0,
            me.hittable,
            me.jumps / 2,
            me.stun,
            me.full,
            me.energy,
            me.charging,
            me.charge,
            me.clock,
            *(self.phase in states for states in PHASES.values()),
            self.hittable,
            math.log2(1 + max(0.0, self.speed)) / 10,
            self.dir_x,
            self.dir_y,
            self.stun,
            *(bool(mask & bit) for bit in HELD),
            action is not None,
            *idle,
            *self.aim(old, target),
        ]
        return np.clip(np.array(values, dtype=np.float32), -1, 1)

    def roster(self, observe=False):
        """Every player as the interface shows them."""
        rivals = self.rivals
        rows = []
        for p in (self.me, *self.others):
            key = CHARACTER_KEYS[p.character] if 0 <= p.character < 12 else None
            rows.append(
                dict(
                    index=p.index,
                    label="J1" if observe and p is self.me else p.label,
                    color=p.color,
                    kind="ale" if p is self.me and not observe else "cpu" if p.cpu else "human",
                    character=key,
                    character_name=CHARACTERS.get(key, "Personnage inconnu"),
                    hp=round(p.hp, 4),
                    lives=p.lives,
                    kills=p.kills,
                    alive=p.lives > 0,
                    target=bool(rivals) and p is rivals[0],
                    owner=self.owner == p.index,
                )
            )
        return rows

    def vision(self, old, observe=False, selfplay=False):
        im = Image.new("RGB", (480, 270), "#090e19")
        draw = ImageDraw.Draw(im)
        for x in range(20, 461, 44):
            draw.line((x, 25, x, 245), "#1a2738")
        for y in range(25, 246, 44):
            draw.line((20, y, 460, y), "#1a2738")

        def xy(x, y):
            return round(20 + 440 * x), round(245 - 220 * y)

        for p in (*self.others, self.me):
            if not p.visible:
                continue
            x, y = xy(p.x, p.y)
            color = p.color
            half, image = FACE // 2, face(p.character)
            top = y - FACE
            if image:
                draw.rectangle((x - half - 1, top - 1, x + half, y), "#131d2b", color)
                im.paste(image, (x - half, top), image)
            else:
                draw.rounded_rectangle((x - 8, y - 28, x + 8, y), 4, color)
                top = y - 28
            label = "J1" if observe and p is self.me else p.label
            if selfplay:
                label = f"Ale {p.index + 1}"
            draw.text((x, top - 6), label, color, anchor="ms")
            draw.line((x - half, top - 4, x - half + FACE * p.hp, top - 4), color, 2)
        if self.active:
            x, y = xy(self.bx, self.by)
            hitter = self.player(self.owner)
            color = hitter.color if hitter else NEUTRAL
            if old and old.active:
                draw.line((*xy(old.bx, old.by), x, y), color, 3)
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), color)
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=1)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Drill:
    """Isolated timing exercise. Intercept a horizontal target with a fresh swing."""

    def __init__(self, seed):
        rng = random.Random(seed)
        self.x = rng.uniform(0.25, 0.75)
        self.b = rng.choice([0.05, 0.95])
        self.v = (1 if self.b < 0.5 else -1) * rng.uniform(0.022, 0.042)
        self.frame = self.look()

    def look(self):
        return Frame(Player(0, self.x, 0), (Player(1, 0.5, 0.75),), self.b, 0.08)

    def step(self, action):
        key = MASKS[action]
        dist = abs(self.b - self.x)
        self.x = min(0.98, max(0.02, self.x + 0.045 * ((key & 2 > 0) - (key & 1 > 0))))
        self.b += self.v
        self.frame = self.look()
        gap = abs(self.b - self.x)
        swing = bool(key & 32)
        if swing and gap < 0.085:
            return 1.0, "win"
        if swing or not 0 < self.b < 1:
            return -1.0, "loss"
        return 0.6 * (dist - gap) - 0.01, None


def decode(data):
    """Version 3 frame from the bridge: header, 8 globals, ball, then 48 bytes per player."""
    if len(data) < 8:
        raise ValueError("Taille invalide")
    version, kind, me, count = data[4:8]
    if (version, kind, me) != (VERSION, 0, 0) or not 2 <= count <= 4:
        raise ValueError("Protocole inconnu")
    if len(data) != 60 + 48 * count:
        raise ValueError("Taille invalide")
    left, bottom, right, top, bx, by, owner, active = stage = struct.unpack_from(
        "<8f", data, 8
    )
    phase, _, ball_hittable, _, *flight = struct.unpack_from("<4B4f", data, 40)
    if not np.isfinite((*stage, *flight)).all() or right <= left or top <= bottom:
        raise ValueError("État invalide")

    def place(x, y):
        return (x - left) / (right - left), (y - bottom) / (top - bottom)

    players = []
    for i in range(count):
        index, character, team, flags, *values = struct.unpack_from(
            "<4B6f", data, 60 + 48 * i
        )
        state, pause, body, jumps, *gauges = struct.unpack_from(
            "<4B4f", data, 88 + 48 * i
        )
        if not np.isfinite((*values, *gauges)).all() or index > 3:
            raise ValueError("Joueur invalide")
        x, y, hp, lives, kills, deaths = values
        ground, left_wall, right_wall, facing, hittable, full, charging = (
            bool(body & 1 << k) for k in range(7)
        )
        players.append(
            Player(
                index,
                *place(x, y),
                # Standard match, Linux build 20415526, fixed-point units.
                min(1.0, max(0.0, hp / 2418337.5)),
                int(lives),
                int(kills),
                int(deaths),
                character,
                team,
                bool(flags & 1),
                bool(flags & 2),
                state,
                pause,
                ground,
                left_wall,
                right_wall,
                facing,
                hittable,
                full,
                charging,
                jumps,
                *gauges,
            )
        )
    if [p.index for p in players] != sorted({p.index for p in players}) or players[
        0
    ].index:
        raise ValueError("Joueurs invalides")
    return Frame(
        players[0],
        tuple(players[1:]),
        *place(bx, by),
        int(owner),
        bool(active),
        phase,
        bool(ball_hittable),
        *flight,
        ratio=(top - bottom) / (right - left),
    )


def allied(f):
    return any(p.team == f.me.team for p in f.others)


def playable(f):
    return bool(
        f.active and inside(f.bx) and inside(f.by) and f.me.visible and f.rivals
    )


GAMMA = 0.99  # discount of the learner, checked against brain.GAMMA by the tests
FROZEN = 6  # BallState during any hitstun, strikes and bounces alike
FLYING = PHASES["en jeu"] | PHASES["spéciale"]
STRIKES = (0, 1)  # HitPauseState of a swing and of a special
EPSILON = 1e-9
AIMED = 0.3  # least horizontal part of the direction of a useful strike


def distance(f):
    """Horizontal gap between Ale and the ball, as a fraction of the stage."""
    return abs(f.bx - f.me.x)


def in_play(f):
    """Whether Ale can go for the ball. playable() alone also accepts a ball that is not
    served yet: only its hittable bit tells a waiting serve from one that can be struck.
    """
    if not playable(f) or f.phase in PHASES["absente"]:
        return False
    return f.hittable or f.phase == FROZEN


# Where the ball was, as Ale faces it, when 537 recorded strikes of hers froze it: the
# middle 96 %, rounded. A guide for the network, not the game's own hitboxes.
REACH_BACK, REACH_FRONT, REACH_HEIGHT = 0.03, 0.10, 0.28


def reachable(ahead, above):
    return -REACH_BACK <= ahead <= REACH_FRONT and abs(above) <= REACH_HEIGHT


VERTICAL_FULL = 2.0  # seconds of vertical bounces before the pull is complete
VERTICAL_FADE = 0.5  # seconds for a complete one to vanish


class Vertical:
    """How long the ball has bounced up and down, 0 to 1. One per match, not per seat.

    The level is an input of the network, so the potential built on it hides nothing.
    A frozen ball holds it, a ball out of play drops it, any other flight fades it.
    """

    def __init__(self):
        self.cut()

    def cut(self):
        """Start over: the time before the next frame says nothing about the ball."""
        self.level = 0.0
        self.known = False

    def step(self, frame, dt):
        """The same frame with its level, dt real seconds after the previous one."""
        dt = float(dt) if self.known and 0 < dt < math.inf else 0.0
        self.known = True
        if not frame.active or frame.phase in PHASES["absente"] or not (
                frame.hittable or frame.phase == FROZEN):
            self.level = 0.0
        elif frame.phase != FROZEN:
            steep = (frame.phase in FLYING and frame.speed > 0 and abs(frame.dir_x) < AIMED)
            self.level += dt / VERTICAL_FULL if steep else -dt / VERTICAL_FADE
            self.level = min(1.0, max(0.0, self.level))
        return replace(frame, vertical=self.level)


def potential(f, approach=True):
    """Closer below or above the ball is better. Zero whenever the ball is out of play.

    Frozen balls keep their potential, otherwise every bounce would look like an event.
    With approach, a ball that has bounced vertically for a second pulls up to twice as
    hard, but only from beyond reach. Never positive itself, but the raw step it gives is:
    waiting adds (GAMMA - 1) * potential, a little above zero. Only the discounted sum,
    the one that is learned, cancels out and leaves nothing to gain by waiting.
    """
    if not in_play(f):
        return 0.0
    away = min(1.0, distance(f))
    pull = max(0.0, 2 * f.vertical - 1) * max(0.0, away - REACH_FRONT) if approach else 0.0
    return -0.1 * (distance(f) + pull)


def strike(old, new):
    """Whether a swing or a special of Ale has just sent the ball off, in any direction.

    Ale's own hit pause separates her strikes from bounces, which freeze the ball too, and
    from bunts and grabs. The strike counts once, when the ball leaves. It may already be
    frozen again on a wall or on a victim by the next decision, but then it has moved.

    Known limits, all on the side of a miss rather than a gift:
    - a freeze shorter than one decision is only known by the energy it gave, so it is
      missed when the gauge was already full;
    - a special whose freeze outlasts Ale's pause is not seen;
    - nor is a strike cut by the end of the trajectory before the ball leaves.
    """
    me = new.me.index
    if new.owner != me:
        return False
    if old.phase != FROZEN:  # maybe a whole freeze between two decisions
        return new.phase in PHASES["en jeu"] and new.me.energy > old.me.energy + 0.1
    if old.owner != me or old.me.pause not in STRIKES:
        return False
    if new.phase == FROZEN:
        moved = math.hypot(new.bx - old.bx, new.by - old.by) > 1e-4
        return moved and new.me.pause not in STRIKES
    return new.phase in FLYING


def contact(old, new):
    """An offensive strike, the only one that is paid: the ball leaves towards a side."""
    return strike(old, new) and abs(new.dir_x) >= AIMED


# Half sizes measured on the recorded extremes against walls, floor and ceiling.
BODY = (0.030, 0.140)
BALL = (0.008, 0.020)


def threatens(f, x, y, p):
    """Whether a ball leaving (x, y) in a straight line meets p before any wall."""
    start, end = 0.0, math.inf
    for here, there, step, half in ((x, p.x, f.dir_x * f.ratio, BODY[0] + BALL[0]),
                                    (y, p.y, f.dir_y, BODY[1] + BALL[1])):
        low, high = there - half - here, there + half - here
        if abs(step) < EPSILON:
            if not low <= 0 <= high:
                return False
            continue
        near, far = sorted((low / step, high / step))
        start, end = max(start, near), min(end, far)
    if start > end:
        return False
    for here, step in ((x, f.dir_x * f.ratio), (y, f.dir_y)):  # the wall comes first
        if abs(step) >= EPSILON and start > ((1.0 if step > 0 else 0.0) - here) / step:
            return False
    return True


def dangerous(old, new):
    """An offensive strike whose straight flight heads for a living rival who can be hit.

    Misses rather than gifts: a ball that has already bounced or hit someone by the next
    decision is not judged, nor is a rival reached only after a bounce. A ball at rest
    keeps an old direction, which threatens nobody.
    """
    if not contact(old, new) or new.phase not in FLYING or new.speed <= 0:
        return False
    x, y = (old.bx, old.by) if old.phase == FROZEN else (new.bx, new.by)
    if (new.bx - x) * new.dir_x < 0:  # it already came back from a wall
        return False
    return any(
        p.hittable and (p.x - x) * new.dir_x > 0 and threatens(new, x, y, p)
        for p in new.rivals if p.team != new.me.team
    )


IDLE_CORNER = 0.10  # share of the width, from either wall
IDLE_SPAN = 0.03  # least horizontal range that counts as moving
IDLE_FAR = 0.25  # horizontal gap to the ball up to which waiting is fair
IDLE_AFTER, IDLE_LONG = 1.0, 3.0  # seconds, both still at the lower rate


def excused(f):
    """Moments when Ale cannot move or has a reason to wait. Swinging is not one of them."""
    me = f.me
    return (
        not in_play(f)
        or f.phase == FROZEN
        or f.phase in PHASES["service"]
        or me.stun > 0
        or me.pause < PAUSES
        or me.charging
        or distance(f) <= IDLE_FAR
    )


def spread(track, here):
    """Add a (clock, x) to the track, keep its last second and return the range of x."""
    track.append(here)
    while track[0][0] < here[0] - 1 - EPSILON:
        track.popleft()
    places = [x for _, x in track]
    return max(places) - min(places)


class Idle:
    """How long one seat has camped in a corner away from the ball, and what that costs.

    Leaving the corner, moving sideways within a second or a successful strike starts over.
    Jumping on the spot, swinging at nothing and pushing the wall change nothing. Excused
    moments hold the count, so a ball passing by does not erase it.
    Known limit: holding a charge excuses for as long as it lasts.
    """

    def __init__(self):
        self.cut()

    def cut(self):
        """The trajectory was interrupted: the next step only drops the anchor."""
        self.clock = 0.0
        self.recent = deque()  # (clock, x) over the last second, for the network
        self.span = 0.0
        self.restart()

    def restart(self, *anchor):
        self.still = deque(anchor)  # the same, but only since the latest restart
        self.seconds = 0.0
        self.active = False

    @property
    def inputs(self):
        return min(1.0, self.seconds / IDLE_LONG), min(1.0, self.span / 0.1)

    def step(self, frame, dt, hit=False):
        """Malus of one real decision, dt seconds after the previous one.

        hit is strike() for this decision.
        """
        x = frame.me.x
        first = not self.recent
        dt = float(dt) if not first and 0 < dt < math.inf else 0.0
        self.clock += dt
        here = self.clock, x
        self.span = spread(self.recent, here)
        self.active = False
        if first or hit or IDLE_CORNER <= x <= 1 - IDLE_CORNER:
            self.restart(here)
            return 0.0
        if spread(self.still, here) >= IDLE_SPAN - EPSILON:
            self.restart(here)
            return 0.0
        if excused(frame):
            return 0.0
        self.seconds += dt
        if self.seconds <= IDLE_AFTER + EPSILON:
            return 0.0
        self.active = True
        return -0.001 if self.seconds <= IDLE_LONG + EPSILON else -0.002


DANGER = 0.10  # below a contact, and far below any damage worth having


def reward(old, new, approach=True, danger=True):
    """Every part of one decision's reward, then "win", "loss" or None. The sum is learned.

    danger stays out of events() and score(), which keep the meaning they had in V3.3.
    """
    parts, result = events(old, new)
    after = 0.0 if result else potential(new, approach)
    parts["danger"] = DANGER if danger and not result and dangerous(old, new) else 0.0
    return {**parts, "potentiel": GAMMA * after - potential(old, approach)}, result


def events(old, new):
    me, was = new.me, old.me
    parts = dict(degats_infliges=0.0, degats_subis=0.0, ko=0.0, mort=0.0, contact=0.0)
    if me.lives < was.lives or me.deaths > was.deaths:
        return {**parts, "mort": -2.0}, "loss"
    duel = len(new.others) == 1
    if me.kills > was.kills or (duel and new.others[0].lives < old.others[0].lives):
        return {**parts, "ko": 2.0}, "win"
    # With several opponents, only damage from a ball Ale hit last is hers.
    if duel or me.index in (old.owner, new.owner):
        for p in new.others:
            before = old.player(p.index)
            if before:
                parts["degats_infliges"] += max(0.0, before.hp - p.hp)
    parts["degats_subis"] = min(0.0, me.hp - was.hp)
    parts["contact"] = 0.15 if contact(old, new) else 0.0
    return parts, None


def score(old, new):
    """Reward of the events alone, without the potential."""
    parts, result = events(old, new)
    return sum(parts.values()), result


def _mirror():
    """How each input changes when left and right are exchanged: order, sign, offset."""
    order, sign, offset = np.arange(OBS_SIZE), np.ones(OBS_SIZE, np.float32), np.zeros(OBS_SIZE, np.float32)
    at, start = {}, 0
    for name, size in INPUTS:
        at[name] = start
        start += size
    places = [at["Joueur, cible et balle"] + k for k in (0, 2, 4)]
    sign[places], offset[places] = -1, 1
    turned = [at["Joueur, cible et balle"] + k for k in (6, 10, 12, 14, 16)]
    turned += [at[f"Adversaire {k}"] + j for k in (1, 2, 3) for j in (1, 3)]
    turned += [at["Corps d'Ale"] + 3, at["Vol de la balle"] + 2]
    sign[turned] = -1
    for k in (at["Corps d'Ale"] + 1, at["Touches tenues"]):  # walls, then left and right keys
        order[[k, k + 1]] = k + 1, k
    ball = at["État de la balle"]
    special = [at["État d'Ale"] + 2, at["État d'Ale"] + STATES + 1,  # her state, her hit pause
               *(ball + list(PHASES).index(name) for name in ("tenue", "spéciale"))]
    return order, sign, offset, places, special


_ORDER, _SIGN, _OFFSET, _PLACES, _SPECIAL = _mirror()
# Left and right keys are bits 1 and 2.
MIRROR_ACTIONS = np.array([MASKS.index(m & ~3 | (m & 1) << 1 | (m & 2) >> 1) for m in MASKS])


def mirror(obs):
    """(mirrored observations, whether each may be used), for one vector or a batch.

    A position clipped at the edge of [-1, 1] has lost its true value: 1 - x would then
    invent one. Such a row is refused and returned unchanged, and so is any position whose
    mirror rounds to an edge, so that a mirrored row can always be mirrored back.

    Running, jumping, bounces and aim are mirror images in the game's code and records.
    Specials were not all checked: hers, and a ball under one or held, are refused too.
    """
    obs = np.asarray(obs, dtype=np.float32)
    if obs.shape[-1] != OBS_SIZE:
        raise ValueError(f"observations of {OBS_SIZE} values expected, got {obs.shape}")
    where = obs[..., _PLACES]
    there = 1 - where
    valid = ((where > 0) & (where < 1) & (there > 0) & (there < 1)).all(axis=-1)
    valid &= (obs[..., _SPECIAL] == 0).all(axis=-1)
    turned = obs[..., _ORDER] * _SIGN + _OFFSET
    return np.where(valid[..., None], turned, obs), valid
