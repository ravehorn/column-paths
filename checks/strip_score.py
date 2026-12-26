"""Reproduce the local orientation diagnostics at the 48 paired CT stations."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from strip_volume import HERE, bounds, paths, prepare, subvolume


PLAN_SHA = 'b86d1c78398426c225771458ada2aeb3c841b8b3649a507f0c377245e6bed6bc'
PARENT_SHA = '4fed6c591741289528069452ccb6b4f7478e429179a58efafc1b5ae4338a2b4c'
OFF = np.indices((21,)*3, dtype=np.float64) - 10
COORD = np.indices((13,)*3, dtype=np.float64) - 6
W = np.exp(-(COORD*COORD).sum(axis=0).reshape(-1)/18.)
W /= W.sum()


def estimate(cube):
    """Unsigned principal direction in XYZ. Read gradients from a ZYX cube."""
    if cube.shape != (21,)*3 or not np.isfinite(cube).all():
        raise ValueError('Missing CT samples')
    vectors = []
    for axis in (2, 1, 0):
        order = [0, 0, 0]
        order[axis] = 1
        d = gaussian_filter(cube, sigma=1, order=order, truncate=3., output=np.float64)
        vectors.append(d[4:-4, 4:-4, 4:-4].reshape(-1))
    g = np.column_stack(vectors)
    m = g.T @ (W[:, None]*g)
    values, vecs = np.linalg.eigh(m)
    gap = values[-1] - values[-2]
    principal = max(0., float(values[-1]))
    v = vecs[:, -1]
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    return dict(normal_xyz=v.tolist() if gap > 1e-12 else None,
                coherence=float(gap/principal) if principal > 0 else 0.,
                rms=float(np.sqrt(principal)),
                range_90_10=float(np.percentile(cube, 90)-np.percentile(cube, 10)))


def sample(block, p, lo):
    coords = OFF + (p-lo)[::-1, None, None, None]
    return map_coordinates(block, coords, order=1, output=np.float64,
                           mode='constant', cval=np.nan, prefilter=False)


def angle(v, estimate_, tangent=False):
    if estimate_['normal_xyz'] is None:
        return 90.
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length <= 0.:
        raise ValueError('Invalid projection or strip direction')
    dot = np.clip(abs((v/length) @ estimate_['normal_xyz']), 0., 1.)
    return float(np.degrees(np.arcsin(dot) if tangent else np.arccos(dot)))


def tests():
    v = np.array([3., 1., -2.])
    xyz = OFF[::-1]
    ramp = 127. + np.einsum('i,izyx->zyx', v, xyz)
    check = estimate(ramp)
    np.testing.assert_allclose(check['normal_xyz'], v/np.linalg.norm(v), atol=1e-12)
    np.testing.assert_allclose(angle(-v, check), 0., atol=1e-5)
    np.testing.assert_allclose(angle([1., -3., 0.], check, True), 0., atol=1e-5)
    constant = estimate(np.ones((21,)*3))
    if constant['normal_xyz'] is not None or angle(v, constant) != 90.:
        raise ValueError('Incorrect handling of missing gradients')
    zz, yy, xx = np.indices((26,)*3)
    block = (xx + 2*yy + 4*zz).astype(np.uint8)
    p = np.array([11.25, 12.5, 13.75])
    np.testing.assert_allclose(sample(block, p, np.zeros(3))[10, 10, 10], p @ [1, 2, 4])


def site_result(k, arms, runs):
    scans = []
    tangent = {'S': [], 'D': []}
    for i, (p, q) in enumerate(zip(arms['S'], arms['D'])):
        lo, hi = bounds(p, q)
        block = subvolume(lo, hi)
        scan = {name: estimate(sample(block, arm[i], lo)) for name, arm in arms.items()}
        scan['spacing_L2'] = float(np.linalg.norm(p-q))
        scans.append(scan)
        for key in ('S', 'D'):
            arm = arms[key]
            secant = arm[min(i+1, len(arm)-1)] - arm[max(i-1, 0)]
            tangent[key].append(angle(secant, scan[key], True))
    orientation = {}
    for mode in ('H', 'HV'):
        proj = runs[mode][k]['arms']
        orientation[mode] = {
            name: [float(np.mean([angle(stats['projection'], row[location]) for location in ('S', 'D')]))
                   for row in scans] for name, stats in proj.items()}
    quality = [row[loc] for row in scans for loc in ('S', 'D')]
    return dict(scans=scans, tangent=tangent, normals=orientation,
                overlapping=sum(row['spacing_L2'] <= 1e-10 for row in scans),
                ambiguous=sum(s['normal_xyz'] is None for s in quality),
                low_coherence=sum(s['coherence'] < .5 for s in quality),
                weak=sum(s['rms'] < 1 for s in quality),
                median_range=float(np.median([s['range_90_10'] for s in quality])))


def aggregate(metrics):
    cells = {k: {arm: float(np.median(values)) for arm, values in row.items()}
             for k, row in metrics.items()}
    common = sorted(set.intersection(*(set(row) for row in cells.values())))
    groups = {}
    for prefix in ('A', 'B', ''):
        rows = [v for k, v in cells.items() if k.startswith(prefix)]
        means = {arm: float(np.mean([row[arm] for row in rows])) for arm in common}
        delta = np.asarray([row['D']-row['S'] for row in rows])
        groups[prefix or 'all'] = dict(means=means, D_minus_S=means['D']-means['S'],
                                       reduction_percent=100*(1-means['D']/means['S']) if means['S'] else None,
                                       better=int(sum(delta < -1e-10)), worse=int(sum(delta > 1e-10)),
                                       tied=int(sum(np.abs(delta) <= 1e-10)))
    return dict(medians=cells, means=groups)


def run():
    tests()
    parent = HERE.parent / 'fiber-score.json'
    for name, digest in [(Path(__file__).resolve().parent/'strip-endpoint.md', PLAN_SHA), (parent, PARENT_SHA)]:
        if hashlib.sha256(name.read_bytes()).hexdigest() != digest:
            raise ValueError('Source changed: '+str(name))
    prepare()
    runs = json.loads(parent.read_text())['runs']
    sites = {k: site_result(k, arms, runs) for k, arms in paths().items()}
    results = {'sites': sites,
               'normal': {mode: aggregate({k: row['normals'][mode] for k, row in sites.items()})
                          for mode in ('H', 'HV')},
               'tangent': aggregate({k: row['tangent'] for k, row in sites.items()}),
               'quality': {key: sum(row[key] for row in sites.values())
                           for key in ('ambiguous', 'low_coherence', 'weak', 'overlapping')}}
    for key, row in sites.items():
        print(key, 'normal H', {arm: round(median, 5)
                                for arm, median in results['normal']['H']['medians'][key].items()},
              'tangent', {arm: round(median, 5) for arm, median in results['tangent']['medians'][key].items()})
    for key, agg in [*results['normal'].items(), ('tangent', results['tangent'])]:
        print(key, {slab: round(info['reduction_percent'], 5)
                    for slab, info in agg['means'].items()}, agg['means']['all'])
    print(results['quality'])
    (HERE/'strip-score.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    run()
