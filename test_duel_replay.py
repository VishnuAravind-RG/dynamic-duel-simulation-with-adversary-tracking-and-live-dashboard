import random
import unittest

from duel_replay import replay


class DuelTests(unittest.TestCase):
    grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]

    def test_fixture(self):
        race = replay(self.grid, 42)
        self.assertEqual(race['user'][-1]['total'], 570)
        self.assertEqual(race['adversary'][-1]['total'], 469)
        self.assertEqual(race['winner'], 'ADVERSARY')

    def test_independent_stream(self):
        before = random.getstate()
        first = replay(self.grid, 42)
        self.assertNotEqual(first['user'], replay(self.grid, 43)['user'])
        self.assertEqual(first, replay(self.grid, 42))
        self.assertEqual(before, random.getstate())

    def test_blocked_or_invalid(self):
        for grid in ([], [[]], [[1]], [[0, 1], [1, 0]], [[0], [0, 0]], [[2]]):
            with self.assertRaises(ValueError):
                replay(grid, 42)
        with self.assertRaises(ValueError):
            replay(self.grid, -1)

    def test_common_corridor(self):
        self.assertEqual(replay([[0, 0, 0]], 7)['winner'], 'TIE')
        self.assertEqual(replay([[0]], 1)['user'][0]['total'], 0)

    def test_valid_moves_and_optimum(self):
        for seed in range(100):
            race = replay(self.grid, seed)
            self.assertLessEqual(race['adversary'][-1]['total'], race['user'][-1]['total'])
            for side in ('user', 'adversary'):
                for previous, current in zip(race[side], race[side][1:]):
                    r, c = current['cell']
                    y, x = previous['cell']
                    self.assertEqual(self.grid[r][c], 0)
                    self.assertEqual(abs(r-y) + abs(c-x), 1)
                    self.assertEqual(current['total'] - previous['total'], 100 + current['traffic'])
