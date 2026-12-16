import argparse
from time import perf_counter
from pathlib import Path

import numpy as np

from tag.arena import EVADER, MAP, PURSUER
from tag.dqn import DQNAgent, usable
from tag.episode import evaluate
from tag.mlp_ga import GAAgent
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES


def ci95(p: float, n: int) -> float:
    return 1.96 * np.sqrt(p * (1 - p) / n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross table: every pursuer vs every evader on the same seeds")
    parser.add_argument("-ne", "--evaders", type=int, default=1)
    parser.add_argument("-np", "--pursuers", type=int, default=2)
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-r", "--radius", type=int)
    parser.add_argument("-m", "--max-steps", type=int, default=200)
    parser.add_argument("-n", "--episodes", type=int, default=100)
    parser.add_argument('--grid', type=Path)
    args = parser.parse_args()

    pursuers, evaders = dict(PURSUER_STRATEGIES), dict(EVADER_STRATEGIES)
    # DQN weights only work with the role, radius and observation channels they were trained with; skip instead of crashing mid-run
    if usable(PURSUER, args.radius):
        pursuers["dqn"] = DQNAgent(PURSUER)
    if usable(EVADER, args.radius):
        evaders["dqn"] = DQNAgent(EVADER)

    if args.radius == 3:
        if Path("ga_pursuer_trained.pt").exists():
            pursuers["ga-mlp"] = GAAgent("ga_pursuer_trained.pt")
        if Path("ga_evader_trained.pt").exists():
            evaders["ga-mlp"] = GAAgent("ga_evader_trained.pt")

    if args.radius == 3:
        if Path('ga_pursuer_v2.pt').exists():
            pursuers['ga-mlp-v2'] = GAAgent('ga_pursuer_v2.pt')
        if Path('ga_evader_v2.pt').exists():
            evaders['ga-mlp-v2'] = GAAgent('ga_evader_v2.pt')

    # same seed range for every cell (common random numbers), so cells are directly comparable
    rates = np.zeros((len(pursuers), len(evaders)))
    steps = rates.copy()
    for i, pursuer in enumerate(pursuers.values()):
        for j, evader in enumerate(evaders.values()):
            strategies = {PURSUER: pursuer, EVADER: evader}
            start = perf_counter()
            rates[i, j], steps[i, j] = evaluate(strategies, args.episodes, args.evaders, args.pursuers, args.seed, args.max_steps, args.radius, grid=args.grid.read_text() if args.grid else MAP)
            print(f"{list(pursuers)[i]} vs {list(evaders)[j]}: {(perf_counter() - start) / args.episodes:.4f} seconds per episode")

    p_names, e_names = list(pursuers), list(evaders)
    out = [
        (
            f"Capture rate ±95% CI (mean steps). {args.pursuers} pursuers vs {args.evaders} evaders, {args.episodes} episodes, "
            f"seeds {args.seed}–{args.seed + args.episodes - 1}, radius {args.radius or 'full'}, max steps {args.max_steps}\n"
        ),
        "| pursuer \\ evader | " + " | ".join(e_names) + " | mean | worst |",
        "|---" * (len(e_names) + 3) + "|",
    ]
    # rank pursuers by mean capture rate; "worst" = maximin security level
    for i in np.argsort(-rates.mean(axis=1)):
        cells = [f"{rates[i, j]:.0%}±{ci95(rates[i, j], args.episodes):.0%} ({steps[i, j]:.0f})" for j in range(len(e_names))]
        out.append(f"| {p_names[i]} | " + " | ".join(cells) + f" | {rates[i].mean():.0%} | {rates[i].min():.0%} |")

    escape = 1 - rates
    out.append("\n| evader | mean escape | worst escape |\n|---|---|---|")
    for j in np.argsort(-escape.mean(axis=0)):
        out.append(f"| {e_names[j]} | {escape[:, j].mean():.0%} | {escape[:, j].min():.0%} |")

    text = "\n".join(out)
    print(text)
    Path("results.md").write_text(text + "\n")

