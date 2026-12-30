"""Reproducible, held-out interception benchmark, independent of the live game.

It trains a fresh network in memory and writes no checkpoint. The results only
describe this exercise, never the level in the game.
"""

import argparse
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from arena import Drill, KEYS, OBS_SIZE
from brain import Brain, NStep
from diagnostics import entropy, measure

HELD_OUT = range(100000, 100200)
STEPS = 40_000


def trial(model, seed, epsilon=0.0, nstep=None, seen=None):
    """One interception, learning through `nstep` if given: (won, transitions)."""
    task = Drill(seed)
    obs, steps = task.frame.obs(None, None), 0
    while True:
        action = model.act(obs, epsilon)[0]
        if seen is not None:
            seen.append((obs, action))
        old = task.frame
        reward, result = task.step(action)
        nxt = task.frame.obs(old, action)
        steps += 1
        if nstep:
            for item in nstep.push(0, obs, action, reward, nxt, result is not None):
                model.learn(*item)
        if result:
            return result == "win", steps
        obs = nxt


def evaluate(model):
    """Greedy on the held-out trajectories. The training generator is left untouched."""
    rng = model.rng.bit_generator.state
    seen = []
    try:
        wins = sum(trial(model, seed, seen=seen)[0] for seed in HELD_OUT)
    finally:
        model.rng.bit_generator.state = rng
    return wins, seen


def report(title, model):
    wins, seen = evaluate(model)
    counts = np.bincount([action for _, action in seen], minlength=model.actions)
    print(f"{title} • {wins}/{len(HELD_OUT)} • entropie des actions {entropy(counts):.2f}")
    for layer in measure(model, [obs for obs, _ in seen]):
        print(
            f"  {layer['name']} ({layer['size']}) • muets {layer['silent']}"
            f" • sous 0,1 % {layer['below']} • rang effectif {layer['rank']:.1f}"
        )
    return wins


def run(steps=STEPS, seed=42):
    """Train on `steps` transitions and return held-out wins (before, after)."""
    model = Brain(OBS_SIZE, len(KEYS), seed)
    nstep = NStep(3, model.gamma)
    before = after = report("Avant entraînement", model)
    done = trials = 0
    for quarter in range(1, 5):
        while done < steps * quarter // 4:
            epsilon = max(0.1, 1 - done / (steps * 0.5))
            # Training seeds never meet the held-out range.
            done += trial(model, 200_000 + seed * 1_000_000 + trials, epsilon, nstep)[1]
            trials += 1
        after = report(f"Après {done} transitions ({trials} essais)", model)
    return before, after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Banc d’essai d’interception, sans écrire de modèle")
    parser.add_argument("--steps", type=int, default=STEPS, help="transitions d’entraînement")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.seed < 0:
        parser.error("--steps doit être positif et --seed positif ou nul")
    before, after = run(args.steps, args.seed)
    assert after > before + 40, f"Progrès insuffisant : {before} puis {after}"
