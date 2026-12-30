"""Frozen-policy evaluations of Ale: what was played, and what may be compared.

The bridge protocol shows neither the stage nor the CPU level, so both are only
declared by the user in the label. Nothing here claims statistical significance.

Two files, never mixed: evaluations.jsonl holds what was asked for and feeds best() and
compare(), mesures.jsonl the regular one-match measurements against fixed opponents.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from arena import CHARACTERS, allied
from diagnostics import Stats, append, entropy
from metrics import merge, report

ROOT = Path(__file__).resolve().parent
NAMES = list(CHARACTERS.values())
FIELDS = {"model", "digest", "label", "signature", "complete", "matches", "known", "wins",
          "placement", "score", "ko_balance", "time"}


def describe(players):
    """Who sits where, as readable text. Call it on the first frame only."""
    return " | ".join(
        f"J{p.index + 1} {NAMES[p.character] if 0 <= p.character < len(NAMES) else 'inconnu'} "
        f"{'CPU' if p.cpu else 'humain'} {p.lives} vies"
        for p in players
    )


def restarted(before, now):
    """A new match began without a rematch: other seats, or counters that went back."""
    return [(p.index, p.character, p.cpu) for p in before] != [
        (p.index, p.character, p.cpu) for p in now
    ] or any(b.deaths < a.deaths or b.lives > a.lives for a, b in zip(before, now))


def mean(values):
    return sum(values) / len(values) if values else None


def measured(model, rows):
    """(line, raw sums) of the behaviour measured on Ale's seat, or (None, None)."""
    if not rows:
        return None, None
    total = merge(rows)
    return dict(seat=0, label="Ale 1", role="evaluee", model=model, **report(total)), total


class Evaluation:
    """One frozen policy, epsilon 0, no learning, over `matches` comparable matches."""

    def __init__(self, name, policy, matches, label):
        if not isinstance(name, str) or not name:
            raise ValueError("Nom de modèle manquant")
        if type(matches) is not int or not 1 <= matches <= 100:
            raise ValueError("Nombre de matchs entre 1 et 100")
        if not isinstance(label, str) or len(label) > 80 or not label.isprintable():
            raise ValueError("Libellé de 80 caractères imprimables au maximum")
        self.name, self.policy, self.target, self.label = name, policy, matches, label
        self.id = f"{time.time_ns()}-{policy.digest[:8]}"
        self.signature = self.detected = self.reason = None
        self.results = []
        self.sums = []  # behaviour of the counted matches only
        self.actions = np.zeros(policy.actions, np.int64)
        self.stats = Stats(policy.hidden)
        self.last = None
        self.counting = False

    def frame(self, frame):
        if len(self.results) >= self.target:
            return
        players = (frame.me, *frame.others)
        if self.last is None or restarted(self.last, players):
            self.start(frame, players)
        self.last = players

    def start(self, frame, players):
        self.detected = describe(players)
        self.chosen, self.activations = [], []
        if any(p.kills or p.deaths for p in players):
            self.reason = "Match pris en cours de route, il ne compte pas"
        elif not all(p.cpu for p in frame.others):
            self.reason = "Tous les adversaires doivent être des CPU"
        elif allied(frame):
            self.reason = "Équipes non prises en charge"
        elif self.signature not in (None, self.detected):
            self.reason = "Personnages, places ou vies différents du premier match compté"
        else:
            self.reason = None
        self.counting = self.reason is None

    def decision(self, action, activations, obs):
        if self.counting:
            self.chosen.append(action)
            self.activations.append(np.array(activations, np.float32))

    def end(self, result, placement, sums=None):
        """Close the match, with its Meter sums. True once the target number of matches is reached."""
        if self.counting:
            me, players = self.last[0], len(self.last)
            if result == "win":
                placement = 1
            self.signature = self.detected
            self.results.append(
                dict(result=result, placement=placement, players=players, kills=me.kills, deaths=me.deaths)
            )
            if sums is not None:
                self.sums.append(sums)
            np.add.at(self.actions, np.array(self.chosen, np.int64), 1)
            if self.activations:
                self.stats.add(np.stack(self.activations))
        self.last, self.counting = None, False
        return len(self.results) >= self.target

    def state(self):
        return dict(
            active=True,
            waiting=not self.counting,
            model=self.name,
            digest=self.policy.digest,
            label=self.label,
            done=len(self.results),
            target=self.target,
            results=[dict(row) for row in self.results],
            signature=self.signature or self.detected,
            reason=self.reason,
            metrics=measured(self.name, self.sums)[0],
        )

    def summary(self, complete):
        rows = self.results
        known = [r for r in rows if r["placement"] is not None]
        wins = sum(r["result"] == "win" for r in rows)
        steps = int(self.actions.sum())
        metrics, sums = measured(self.name, self.sums)
        return dict(
            id=self.id,
            model=self.name,
            digest=self.policy.digest,
            label=self.label,
            signature=self.signature,
            complete=bool(complete),
            matches=len(rows),
            known=len(known),
            wins=wins,
            win_rate=wins / len(rows) if rows else None,
            placement=mean([r["placement"] for r in known]),
            score=mean([(r["players"] - r["placement"]) / (r["players"] - 1) for r in known]),
            ko_balance=mean([r["kills"] - r["deaths"] for r in rows]),
            step_count=steps,
            action_entropy=entropy(self.actions) if steps else None,
            diagnostics=self.stats.layers() if self.stats.samples else None,
            metrics=metrics,
            sums=sums,
            time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )


def read(path):
    try:
        lines = Path(path).read_bytes().splitlines()
    except FileNotFoundError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and FIELDS <= row.keys():
            rows.append(row)
    return rows


def pool(rows):
    """The same weights evaluated several times, weighted by their matches."""
    matches = sum(r["matches"] for r in rows)
    known = sum(r["known"] for r in rows)
    wins = sum(r["wins"] for r in rows)

    def weighted(field, weight, total):
        return sum(r[field] * r[weight] for r in rows if r[weight]) / total if total else None

    # Older lines carry no sums: the figures cover the measured runs only.
    metrics, sums = measured(rows[-1]["model"], [r["sums"] for r in rows if r.get("sums")])
    return dict(
        rows[-1],
        runs=len(rows),
        matches=matches,
        known=known,
        wins=wins,
        win_rate=wins / matches if matches else None,
        placement=weighted("placement", "known", known),
        score=weighted("score", "known", known),
        ko_balance=weighted("ko_balance", "matches", matches),
        metrics=metrics,
        sums=sums,
        measured=sum(r["matches"] for r in rows if r.get("sums")),
        idle_measured=sum(r["matches"] for r in rows if "idle" in (r.get("sums") or {})),
    )


def grouped(rows):
    """Only equal label and signature may be compared."""
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((row["label"], row["signature"]), []).append((i, row))
    return groups


def ranked(rows):
    """Pooled rows by digest, strongest first."""
    by_digest = {}
    for row in rows:
        by_digest.setdefault(row["digest"], []).append(row)
    return sorted(
        map(pool, by_digest.values()),
        key=lambda r: (-1 if r["score"] is None else r["score"], r["ko_balance"], r["matches"]),
        reverse=True,
    )


def best(rows, available, minimum=3):
    """Best model really evaluated among `available` (name -> digest), or None."""
    groups = grouped(
        [r for r in rows if r["complete"] and r["known"] >= minimum
         and available.get(r["model"]) == r["digest"]]
    )
    if not groups:
        return None
    # The protocol with the most models tells the most; ties go to the latest.
    group = max(groups.values(), key=lambda g: (len({r["digest"] for _, r in g}), g[-1][0]))
    return ranked([r for _, r in group])[0]


def wilson(wins, matches, z=1.959964):
    """95 % interval of a win rate."""
    if not matches:
        return 0.0, 1.0
    share, scale = wins / matches, 1 + z * z / matches
    centre = (share + z * z / (2 * matches)) / scale
    half = z / scale * math.sqrt(share * (1 - share) / matches + z * z / (4 * matches * matches))
    return max(0.0, centre - half), min(1.0, centre + half)


def compare(rows):
    """Complete evaluations by protocol, latest protocol first."""
    groups = grouped([r for r in rows if r["complete"] and r["matches"]])
    return [
        dict(
            label=label,
            signature=signature,
            models=[dict(r, interval=wilson(r["wins"], r["matches"])) for r in ranked([r for _, r in group])],
        )
        for (label, signature), group in sorted(groups.items(), key=lambda g: g[1][-1][0], reverse=True)
    ]


def trend(rows, block=5):
    """Regular measurements per reference digest, chronological, pooled `block` matches at a time.

    One row is one match of one generation: alone it says nothing. Returns
    [{reference, matches, signatures, blocks: [pool() + {updates: (first, last), interval}]}].
    """
    if block < 1:
        raise ValueError("Bloc d’au moins un match")
    groups = {}
    for row in rows:
        if row["complete"] and row["matches"]:
            groups.setdefault(row.get("reference"), []).append(row)
    out = []
    for reference, group in groups.items():
        blocks = []
        for start in range(0, len(group), block):
            part = group[start:start + block]
            pooled = pool(part)
            pooled.update(updates=(part[0].get("updates"), part[-1].get("updates")),
                          interval=wilson(pooled["wins"], pooled["matches"]))
            blocks.append(pooled)
        out.append(dict(reference=reference, matches=sum(r["matches"] for r in group),
                        signatures=len({r["signature"] for r in group}), blocks=blocks))
    return out


def exams(path, block):
    """Print the regular measurements against fixed opponents."""
    groups = trend(read(path), block)
    if not groups:
        print(f"Aucune mesure régulière dans {path}")
        return

    def show(value, spec, unit=""):
        return "-" if value is None else format(value, spec) + unit

    for group in groups:
        print(f"\nAdversaires fixes, référence {str(group['reference'] or 'inconnue')[:8]} • {group['matches']} matchs")
        print(f"{'matchs':>6} {'mises à jour':>17} {'place':>6} {'score':>6} {'victoires (IC 95 %)':>22} {'KO':>6}"
              f" {'frappes/min':>11} {'coin':>5} {'vertical':>8} {'plus long':>9} {'inactif':>7}")
        for r in group["blocks"]:
            m = r["metrics"] or {}
            hits, corner, vertical, idle = (m.get(k) or {} for k in ("hits", "corner", "vertical", "idle"))
            first, last = (show(n, "d") for n in r["updates"])
            low, high = r["interval"]
            wins = f"{r['wins']} • {r['win_rate']:.0%} [{low:.0%}-{high:.0%}]"
            print(f"{r['matches']:>6} {first + ' à ' + last:>17} {show(r['placement'], '.2f'):>6}"
                  f" {show(r['score'], '.2f'):>6} {wins:>22} {show(r['ko_balance'], '+.2f'):>6}"
                  f" {show(hits.get('per_minute'), '.1f'):>11} {show(corner.get('share'), '.0%'):>5}"
                  f" {show(vertical.get('share'), '.0%'):>8} {show(vertical.get('longest'), '.1f', ' s'):>9}"
                  f" {show(idle.get('share'), '.0%'):>7}")
        if group["matches"] < 10:
            print("  Attention, moins de 10 matchs. Trop peu pour conclure.")
        if group["signatures"] > 1:
            print("  Attention, personnages, places ou vies différents au fil de ces mesures.")
    print("\nSous 10 matchs, rien ne se conclut. Aucune significativité statistique n'est calculée.")


def behaviour(row):
    """Second line of a pooled row, a dash for what was never measured."""
    m = row["metrics"] or {}
    events = m["reward"]["events"] / row["measured"] if row["measured"] else None
    corner, vertical, hits, ball, idle = (
        m.get(k) or {} for k in ("corner", "vertical", "hits", "ball", "idle")
    )
    malus = idle["malus"] / row["idle_measured"] if idle else None

    def show(value, spec, unit=""):
        return "-" if value is None else format(value, spec) + unit

    return (
        f"  frappes réussies/min {show(hits.get('per_minute'), '.1f')}"
        f" (offensives {show(hits.get('offensive_per_minute'), '.1f')})"
        f" • coin {show(corner.get('share'), '.0%')}"
        f" • vertical {show(vertical.get('share'), '.0%')}"
        f" • plus long blocage vertical {show(vertical.get('longest'), '.1f', ' s')}"
        f" • distance directe {show(m.get('distance'), '.2f')}"
        f" • écart horizontal {show(m.get('distance_x'), '.2f')}"
        f" • vitesse moy/max {show(ball.get('speed_mean'), '.2f')}/{show(ball.get('speed_max'), '.2f')}"
        f" • événements/match {show(events, '+.2f')}"
        f" • temps inactif {show(idle.get('share'), '.0%')}"
        f" • plus longue inactivité {show(idle.get('longest'), '.1f', ' s')}"
        f" • malus d'inactivité/match {show(malus, '+.3f')}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Comparer les évaluations enregistrées")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--folder", default="live-v3.4",
                        help="sous-dossier de runs, live-v3.3, live-v3.2, live-v3.1 ou live-v3 "
                        "pour les versions précédentes")
    parser.add_argument("--exams", action="store_true",
                        help="mesures régulières contre adversaires fixes, au fil de l'apprentissage")
    parser.add_argument("--block", type=int, default=5, help="matchs consécutifs regroupés par ligne, avec --exams")
    args = parser.parse_args(argv)
    if args.block < 1:
        parser.error("--block doit être positif")
    if args.exams:
        return exams(args.runs / args.folder / "mesures.jsonl", args.block)
    path = args.runs / args.folder / "evaluations.jsonl"
    groups = compare(read(path))
    if not groups:
        print(f"Aucune évaluation complète dans {path}")
        return
    for group in groups:
        print(f"\nProtocole « {group['label']} » • {group['signature']}")
        print(f"{'modèle':<28} {'poids':<8} {'matchs':>6} {'victoires (IC 95 %)':>24} {'place':>6} {'score':>6} {'KO':>6}")
        for r in group["models"]:
            low, high = r["interval"]
            rate = f"{r['wins']} • {r['win_rate']:.0%} [{low:.0%}-{high:.0%}]"
            place, score = ("-" if r[k] is None else f"{r[k]:.2f}" for k in ("placement", "score"))
            print(f"{r['model']:<28} {r['digest'][:8]:<8} {r['matches']:>6} {rate:>24} {place:>6} {score:>6} {r['ko_balance']:>+6.2f}")
            print(behaviour(r))
            if r["matches"] < 10:
                print("  Attention, moins de 10 matchs. Trop peu pour conclure.")
    print("\nTerrain et niveau CPU sont déclarés dans le libellé, le protocole ne les transmet pas.")
    print("Le jeu n'est pas déterministe. Aucune significativité statistique n'est calculée.")


if __name__ == "__main__":
    main()
