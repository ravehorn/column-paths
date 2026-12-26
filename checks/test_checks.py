"""Offline smoke tests covering matrix orientation, seams and interpolation."""
from functools import lru_cache
import itertools
import json
import unittest

import numpy as np

import strip_score
import strip_volume
import turn_ct
import turn_score
from turn_data import HERE, SITES


@lru_cache(maxsize=8)
def source(path):
    a = np.memmap(path, dtype='uint8', mode='r')
    if len(a) != 128**3:
        raise ValueError('Wrong source size')
    return a


def direct(folder, xyz):
    """Direct C-order byte index, independent of both region extraction paths."""
    x, y, z = (int(value) for value in xyz)
    name = f'{z//128}-{y//128}-{x//128}'
    index = x % 128 + (y % 128)*128 + (z % 128)*128**2
    return int(source(folder/name)[index])


def scalar(folder, xyz):
    lower = np.floor(xyz).astype(int)
    frac = xyz - lower
    total = 0.
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        x, y, z = lower + (dx, dy, dz)
        weight = (frac[0] if dx else 1-frac[0]) * (frac[1] if dy else 1-frac[1]) * (frac[2] if dz else 1-frac[2])
        total += weight*direct(folder, (x, y, z))
    return total


class PhysicalChecks(unittest.TestCase):
    def test_synthetic(self):
        turn_score.tests()
        strip_score.tests()

    def test_l2(self):
        for key, arms in strip_volume.paths().items():
            for p, q in zip(arms['S'], arms['D']):
                lo, hi = strip_volume.bounds(p, q)
                block = strip_volume.subvolume(lo, hi)
                self.assertEqual(block.shape, tuple((hi-lo+1)[::-1]))
                for corner in itertools.product(*zip(lo, hi)):
                    k = tuple((np.asarray(corner) - lo)[::-1])
                    self.assertEqual(int(block[k]), direct(strip_volume.CACHE, corner))
                for point in (p, q):
                    got = strip_score.sample(block, point, lo)[10, 10, 10]
                    self.assertAlmostEqual(got, scalar(strip_volume.CACHE, point), places=8)

    def test_l0(self):
        records = json.loads((HERE/'turn-pairs.json').read_text())['sites']
        data = [p for site in SITES for p in records[site]['recto']]
        xyz = turn_ct.samples(data)
        saved = np.array(json.loads((HERE/'ct-score.json').read_text())['intensities_in_pair_order'])
        self.assertEqual(saved.shape, xyz.shape[:-1])
        # Check both faces of each matched recto pair, one offset per endpoint.
        for i in range(len(data)):
            for j in (0, 1):
                k = (i+j) % 6
                self.assertAlmostEqual(saved[i, j, k], scalar(turn_ct.CACHE, xyz[i, j, k]), places=8)


if __name__ == '__main__':
    unittest.main()
