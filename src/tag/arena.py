from itertools import combinations

import numpy as np

EVADER, PURSUER = 0, 1
WALLS, TEAMMATES, OPPONENTS, VISITED = range(4)
STAY, UP, DOWN, LEFT, RIGHT = range(5)
MOVES = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])

MAP = """
..............
..............
..........#...
..####....#...
..........#...
..........#...
..#...........
..#....#......
..#....#......
.......#......
.......#.###..
.....##.......
..............
..............
"""


def is_free(walls: np.ndarray, r: int, c: int) -> bool:
    h, w = walls.shape
    return 0 <= r < h and 0 <= c < w and not walls[r, c]


class Arena:
    def __init__(self, n_evaders: int = 1, n_pursuers: int = 2, seed: int | None = None, grid: str = MAP):
        self.walls = np.array([[c == "#" for c in row] for row in grid.split()])
        self.roles = np.array([EVADER] * n_evaders + [PURSUER] * n_pursuers)
        self.n_agents = len(self.roles)
        self.rng = np.random.default_rng(seed)
        self.padded_walls = {}

        free = np.argwhere(~self.walls)
        while True:
            self.positions = free[self.rng.choice(len(free), size=self.n_agents, replace=False)]
            if not self.caught():
                break

        self.visits = np.zeros((2, *self.walls.shape), dtype=int)
        np.add.at(self.visits, (self.roles, *self.positions.T), 1)

    @property
    def evaders(self) -> np.ndarray:
        return self.positions[self.roles == EVADER]

    @property
    def pursuers(self) -> np.ndarray:
        return self.positions[self.roles == PURSUER]

    def observe(self, agent: int, radius: int | None = None) -> np.ndarray:
        if radius is None:
            radius = max(self.walls.shape) - 1
        size = 2 * radius + 1
        obs = np.zeros((4, size, size), dtype=bool)
        r, c = self.positions[agent]
        if radius not in self.padded_walls:
            self.padded_walls[radius] = np.pad(self.walls, radius, constant_values=True)
        obs[WALLS] = self.padded_walls[radius][r : r + size, c : c + size]
        team = self.positions[self.roles == self.roles[agent]]
        for j, pos in enumerate(self.positions):
            dr, dc = pos - self.positions[agent]
            if j == agent:
                continue
            if self.roles[j] == self.roles[agent]:
                if max(abs(dr), abs(dc)) <= radius:
                    obs[TEAMMATES, dr + radius, dc + radius] = True
            elif np.abs(team - pos).max(axis=1).min() <= radius:
                # shared vision: opponents seen by any teammate, clamped to the window edge if out of own view
                obs[OPPONENTS, np.clip(dr, -radius, radius) + radius, np.clip(dc, -radius, radius) + radius] = True
        obs[VISITED] = np.pad(self.visits[self.roles[agent]] > 0, radius)[r : r + size, c : c + size]
        return obs

    def caught(self) -> bool:
        return any(np.abs(e - p).sum() <= 1 for e in self.evaders for p in self.pursuers)

    def step(self, actions: list[int]) -> None:
        old = self.positions
        new = old + MOVES[actions]

        for i in range(self.n_agents):
            if not is_free(self.walls, *new[i]):
                new[i] = old[i]

        changed = True
        while changed:
            changed = False
            for i, j in combinations(range(self.n_agents), 2):
                same_cell = (new[i] == new[j]).all()
                swap = (new[i] == old[j]).all() and (new[j] == old[i]).all()
                if same_cell or swap:
                    for k in (i, j):
                        if (new[k] != old[k]).any():
                            new[k] = old[k]
                            changed = True

        self.positions = new
        np.add.at(self.visits, (self.roles, *new.T), 1)
