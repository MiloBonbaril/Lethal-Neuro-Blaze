"""Export the weights of a V2 checkpoint, only to evaluate it next to V3.4.

V2 weights are never trained further. The copy keeps the version 1 header, so Policy.load
reads it with the same digest and Q values, while Brain.load refuses it and the
league never looks below references/. live-v2 is only read.
"""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from brain import Policy

ROOT = Path(__file__).resolve().parent


def export(runs, name="auto.npz"):
    """Write runs/live-v3.4/references/v2-NAME from runs/live-v2/NAME, never overwriting."""
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError("Donner un simple nom de fichier, sans chemin")
    source = Path(runs) / "live-v2" / name
    destination = Path(runs) / "live-v3.4" / "references" / f"v2-{name}"
    if os.path.lexists(destination):
        raise FileExistsError(f"Déjà exporté, rien n’est écrasé • {destination}")
    policy = Policy.load(source)
    if policy.version != 1:
        raise ValueError(f"Ce n’est pas une sauvegarde V2 • {source}")
    with np.load(source, allow_pickle=False) as data:
        meta, online = json.loads(str(data["meta"])), data["online"]
    header = {key: meta[key] for key in ("format", "version", "size", "actions", "hidden", "seen", "updates")}
    header.update(count=0, cursor=0, info=dict(source=f"live-v2/{name}", frozen=True))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "weights.npz"
        np.savez(path, meta=np.array(json.dumps(header)), online=online)
        if Policy.load(path).digest != policy.digest:
            raise ValueError("La source a changé pendant la copie, recommencer")
        os.link(path, destination)  # atomic and exclusive
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Copier les poids V2 pour une évaluation comparative")
    parser.add_argument("name", nargs="?", default="auto.npz", help="fichier de runs/live-v2")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    try:
        print(export(args.runs, args.name))
    except (ValueError, OSError) as error:
        parser.error(str(error))
