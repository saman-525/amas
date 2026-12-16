import numpy as np

from tag.arena import EVADER, MAP, MOVES, PURSUER, Arena, is_free


def select_actions(arena: Arena, strategies: dict, radius: int | None = None) -> list[int]:
    real, actions = arena.positions, [0] * arena.n_agents
    for team in (EVADER, PURSUER):
        arena.positions = real.copy()
        for i in np.flatnonzero(arena.roles == team):
            actions[i] = strategies[team](arena.observe(i, radius), arena.rng)
            target = arena.positions[i] + MOVES[actions[i]]
            if is_free(arena.walls, *target):
                arena.positions[i] = target
    arena.positions = real
    return actions


def run_episode(arena: Arena, strategies: dict, max_steps: int, radius: int | None = None) -> int:
    steps = 0
    while not arena.caught() and steps < max_steps:
        arena.step(select_actions(arena, strategies, radius))
        steps += 1
    return steps


def evaluate(
    strategies: dict, episodes: int, n_evaders: int, n_pursuers: int, seed: int, max_steps: int, radius: int | None = None
    , grid: str = MAP) -> tuple[float, float]:
    caught, steps = [], []
    for s in range(seed, seed + episodes):
        arena = Arena(n_evaders, n_pursuers, s, grid=grid)
        steps.append(run_episode(arena, strategies, max_steps, radius))
        caught.append(arena.caught())
    return float(np.mean(caught)), float(np.mean(steps))
