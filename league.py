"""Frozen league opponents: an older Ale and the best evaluated one."""

from pathlib import Path

import brain
from evaluation import best

BASELINE = "reference-initiale.npz"
PATTERNS = ("generation-*.npz", "autojeu-*.npz", "ligue-*.npz")
loaded = {}  # path -> ((mtime_ns, size), policy or None when unreadable)


def load(path):
    """Cached policy, so choosing between two matches stays quick."""
    try:
        info = path.stat()
    except OSError:
        return None
    key = info.st_mtime_ns, info.st_size
    if path not in loaded or loaded[path][0] != key:
        try:
            policy = brain.Policy.load(path)
            if policy.version != brain.VERSION:  # V2 weights never play, whatever the file name
                policy = None
        except Exception:  # an unreadable archive must never stop the league
            policy = None
        loaded[path] = key, policy
    return loaded[path][1]


def choose(folder, rows, match, seed=42):
    """The two frozen players of this match, older first, then strongest.

    Only the archives of `folder` and its frozen starting point are candidates,
    never auto.npz nor anything below references/.
    """
    folder = Path(folder)
    archives, broken = [], []
    for path in sorted(p for pattern in PATTERNS for p in folder.glob(pattern)):
        policy = load(path)
        if policy:
            archives.append((path.name, policy))
        else:
            broken.append(path.name)
    archives.sort(key=lambda a: (a[1].seen, a[0]))
    base = None
    if (folder / BASELINE).is_file():
        policy = load(folder / BASELINE)
        if policy:
            base = BASELINE, policy
        else:
            broken.append(BASELINE)
    if not archives and not base:
        raise ValueError("Ligue impossible • aucune archive ni référence initiale lisible")

    empty = "aucune archive, référence initiale"
    found = best(rows, {name: policy.digest for name, policy in archives})
    if found:
        strongest, why_best = (found["model"], dict(archives)[found["model"]]), None
    elif archives:
        strongest, why_best = archives[-1], "aucune évaluation suffisante, génération la plus récente"
    else:
        strongest, why_best = base, empty

    older = archives[: max(1, len(archives) // 2)]
    turn = (seed + match) % len(older) if older else 0
    candidates = older[turn:] + older[:turn] + ([base] if base else []) + archives[len(older):]
    old = next((c for c in candidates if c[1].digest != strongest[1].digest), candidates[0])
    if not archives:
        why_old = empty
    elif old[1].digest == strongest[1].digest:
        why_old = "aucun autre modèle disponible, même politique aux deux places"
    elif old[0] == BASELINE:
        why_old = "aucune archive ancienne distincte, référence initiale"
    elif old not in older:
        why_old = "aucune archive ancienne distincte, autre archive"
    else:
        why_old = None

    note = ""
    if broken:
        note = f"{len(broken)} fichier(s) illisible(s) ignoré(s) ({', '.join(broken[:3])})"
    return [
        dict(role=role, model=name, policy=policy, fallback=" • ".join(filter(None, (why, note))) or None)
        for role, (name, policy), why in (("ancienne", old, why_old), ("meilleure", strongest, why_best))
    ]
