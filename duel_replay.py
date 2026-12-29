"""Replay shortest and traffic-aware routes against one fixed congestion field."""
import json
import random

from algorithms.astar_pathfinder import AStarPathfinder


def replay(grid, seed):
    if (not isinstance(grid, list) or not grid or
            any(not isinstance(row, list) or not row or len(row) != len(grid[0])
                for row in grid)):
        raise ValueError("Supply a nonempty rectangular grid")
    if any(type(cell) not in (int, float) or cell not in (0, 1) for row in grid for cell in row):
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


MAX_BYTES = 1_048_576


def verify(data):
    """Recompute from the saved map, independent of the current dashboard."""
    if len(data) > MAX_BYTES:
        raise ValueError("Replay exceeds 1 MiB")
    try:
        saved = json.loads(data)
        if not isinstance(saved, dict) or not {'grid', 'seed'} <= saved.keys():
            raise ValueError("Expected a duel export with grid and seed")
        grid = saved['grid']
        if isinstance(grid, list) and sum(len(row) for row in grid if isinstance(row, list)) > 10000:
            raise ValueError("Replay exceeds 10,000 cells")
        expected = replay(grid, saved['seed'])
        if json.dumps(saved, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("Saved routes, costs or result disagree with the grid and seed")
        return expected
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid replay JSON") from exc


def timeline(race):
    """Keep a finished fleet at its goal without charging extra moves."""
    a, b = race['user'], race['adversary']
    for move in range(max(len(a), len(b))):
        user, rival = a[min(move, len(a)-1)], b[min(move, len(b)-1)]
        yield {'Move': move, 'Your cell': str(user['cell']), 'Your cost': user['total'],
               'Rival cell': str(rival['cell']), 'Rival cost': rival['total'],
               'Cost gap': user['total'] - rival['total']}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', metavar='RACE.json')
    args = parser.parse_args()
    if args.verify:
        try:
            with open(args.verify, 'rb') as stream:
                race = verify(stream.read(MAX_BYTES + 1))
            print(f"Replay matched · {race['winner']} · cost gap "
                  f"{race['user'][-1]['total'] - race['adversary'][-1]['total']}")
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    else:
        print(json.dumps(replay([[0, 0, 0], [0, 1, 0], [0, 0, 0]], 42), indent=2))
