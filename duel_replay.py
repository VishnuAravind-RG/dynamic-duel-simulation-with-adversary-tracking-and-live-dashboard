"""Replay shortest and traffic-aware routes against one fixed congestion field."""
import json
import random

from algorithms.astar_pathfinder import AStarPathfinder


def replay(grid, seed):
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("Supply a nonempty rectangular grid")
    if any(cell not in (0, 1) for row in grid for cell in row):
        raise ValueError("Cells must be free (0) or blocked (1)")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use an integer seed in 0..4294967295")
    if grid[0][0] or grid[-1][-1]:
        raise ValueError("Start and destination must both be free")
    rng = random.Random(seed)
    goal = len(grid) - 1, len(grid[0]) - 1
    traffic = {(r, c): rng.randrange(101) for r, row in enumerate(grid)
               for c, cell in enumerate(row) if not cell}

    def route(costs):
        path = AStarPathfinder(grid, costs).find_path((0, 0), goal)
        if not path:
            raise ValueError("No connected route. Try another seed.")
        running = 0
        steps = []
        for i, cell in enumerate(path):
            if i:
                running += 100 + traffic[cell]
            steps.append(dict(cell=cell, traffic=traffic[cell], total=running))
        return steps

    user = route({})
    adversary = route({cell: 100 + delay for cell, delay in traffic.items()})
    difference = user[-1]['total'] - adversary[-1]['total']
    winner = 'TIE' if difference == 0 else ('YOUR FLEET' if difference < 0 else 'ADVERSARY')
    return dict(seed=seed, grid=grid, user=user, adversary=adversary, winner=winner)


if __name__ == '__main__':
    print(json.dumps(replay([[0, 0, 0], [0, 1, 0], [0, 0, 0]], 42), indent=2))
