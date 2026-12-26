"""Score the fixed local proxy on adjacent-turn labels from the two-faced release."""
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

from turn_data import HERE, SITES, sha
from turn_pairs import PAIRS, FACES, center, load_axis


PARENT = HERE.parent / 'fiber-score.json'
PARENT_SHA = '4fed6c591741289528069452ccb6b4f7478e429179a58efafc1b5ae4338a2b4c'
PAIR_SHA = '062753bc98878b76483e2b321c8d97c2d5bf9cea8ffbf417485a4781c785f441'
PLAN_SHA = '4adc0e6f262b07ece68924984522a97e182cc32f4b4addd5fa2e91e944537f2c'


def align(vector, reference):
    p = np.asarray(vector, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or np.linalg.norm(p) <= 0.:
        raise ValueError('Degenerate normal')
    return p/np.linalg.norm(p)*(-1 if p @ reference < 0 else 1)


def vectors(site, runs, axis):
    middle = np.asarray(SITES[site]).reshape(3, 2).mean(axis=1)
    inward = np.r_[center(axis, middle[2]) - middle[:2], 0.]
    ref = align(runs['H'][site]['arms']['base']['projection'], inward)
    out = {}
    for mode in ('H', 'HV'):
        values = runs[mode][site]['arms']
        out[mode] = {k: align(rec['projection'], ref) for k, rec in values.items()}
    return out


def spans(rows, p, q):
    z = ((p + q)*0.5)[:, 2]
    matches = defaultdict(list)
    for i, row in enumerate(rows):
        matches[(row['w'], row['angle'])].append(i)
    keep = []
    for key in sorted(matches):
        candidates = matches[key]
        lo = min(candidates, key=lambda i: z[i])
        hi = max(candidates, key=lambda i: z[i])
        if z[hi] - z[lo] >= 32:
            keep.append([lo, hi])
    return np.asarray(keep, dtype=np.int64).reshape(-1, 2)


def score(p, q, tracks, unit):
    diff = q - p
    ratio = (diff @ unit) / np.linalg.norm(diff, axis=1)
    # Cross-height margin is the overlap of the two allowed threshold intervals.
    # Empty thresholds give a nonpositive margin, including exact collapse.
    outer = (p @ unit)[tracks]
    inner = (q @ unit)[tracks]
    den = np.abs(inner-outer).mean(axis=1)
    gap = inner.min(axis=1) - outer.max(axis=1)
    cross = np.divide(gap, den, out=np.zeros_like(gap), where=den > 0)
    return ratio, cross


def summary(values):
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite score')
    out = {'n': len(values)}
    if len(values):
        out.update(median=float(np.median(values)), p10=float(np.percentile(values, 10)),
                   reversed_or_zero=int((values <= 0).sum()), low_count=int((values < 0.5).sum()),
                   low_fraction=float((values < 0.5).mean()), values=values.tolist())
    return out


def compare(scores):
    s = np.array(scores['S']['values'])
    d = np.array(scores['D']['values'])
    return dict(risk_D_minus_S=float(((d < .5).astype(int) - (s < .5)).mean()),
                low_to_ok=int(((d >= .5) & (s < .5)).sum()),
                ok_to_low=int(((d < .5) & (s >= .5)).sum()),
                margin_wins=int((d > s).sum()), margin_losses=int((d < s).sum()),
                median_paired_margin_change=float(np.median(d-s)))


def evaluate_site(rows, axes):
    if not rows:
        return {'pairs': 0}
    p, q = (np.array([r[n] for r in rows]) for n in ('p', 'q'))
    tracks = spans(rows, p, q)
    info = dict(pairs=len(rows), z_bins=len({r['zbin'] for r in rows}),
                unique_rows=len({r[n] for n in ('row0', 'row1') for r in rows}),
                label_pairs=dict(Counter(r['w'] for r in rows)),
                height_range=[float(np.minimum(p[:, 2], q[:, 2]).min()),
                              float(np.maximum(p[:, 2], q[:, 2]).max())],
                gap_voxels=np.percentile(np.linalg.norm(q-p, axis=1), [0, 50, 100]).tolist(),
                height_pairs=tracks.tolist(),
                z_control=summary(score(p, q, tracks, np.array([0., 0., 1.]))[0]),
                modes={})
    for mode, projections in axes.items():
        result = {'local': {}, 'cross_height': {}}
        for label, unit in projections.items():
            local, cross = score(p, q, tracks, unit)
            result['local'][label] = summary(local)
            result['cross_height'][label] = summary(cross)
        for key in ('local', 'cross_height'):
            if result[key]['S']['n']:
                result[key + '_comparison'] = compare(result[key])
        info['modes'][mode] = result
    return info


def aggregate(by_site):
    results = {}
    for mode in ('H', 'HV'):
        results[mode] = {}
        for key in ('local', 'cross_height'):
            supported = {k: row['modes'][mode][key] for k, row in by_site.items()
                         if row['pairs'] and row['modes'][mode][key]['D']['n']}
            if not supported:
                continue
            risks = {arm: float(np.mean([scores[arm]['low_fraction'] for scores in supported.values()]))
                     for arm in ('base', 'S', 'D')}
            results[mode][key] = dict(sites=list(supported), mean_low_fraction=risks,
                                      D_minus_S=risks['D']-risks['S'])
    return results


def tests():
    p = np.array([[0., 0., 0.], [0., 0., 64.]])
    q = p + np.array([32., 0., 0.])
    pairs = np.array([[0, 1]])
    normal = np.array([1., 0., 0.])
    for sign in (-1, 1):
        local, cross = score(p, q, pairs, sign*normal)
        np.testing.assert_allclose(local, [sign, sign])
        np.testing.assert_allclose(cross, [sign])
    vertical = np.array([0., 0., 1.])
    local, cross = score(p, q, pairs, vertical)
    np.testing.assert_allclose(local, [0, 0])
    np.testing.assert_allclose(cross, [0])
    v = align([1., 0., .5], normal)
    local, cross = score(p, q, pairs, v)
    np.testing.assert_allclose(local, 1/np.sqrt(1.25))
    np.testing.assert_allclose(cross, [0], atol=1e-12)
    np.testing.assert_allclose(align([-4., 0., 0.], normal), normal)


def run():
    tests()
    for path, digest in [(Path(__file__).resolve().parent/'endpoint.md', PLAN_SHA), (PARENT, PARENT_SHA), (PAIRS, PAIR_SHA)]:
        if sha(path) != digest:
            raise ValueError('Input changed at ' + str(path))
    labels = json.loads(PAIRS.read_text())
    axis = load_axis()
    runs = json.loads(PARENT.read_text())['runs']
    results = {'plan': PLAN_SHA, 'pairs': PAIR_SHA, 'parent': PARENT_SHA, 'faces': {}}
    for face in FACES:
        by_site = {}
        for site in SITES:
            rows = labels['sites'][site][face]
            row = evaluate_site(rows, vectors(site, runs, axis))
            by_site[site] = row
            if rows:
                if row['z_control']['low_count'] != len(rows):
                    raise ValueError('Negative control failed')
                print(face, site, 'local', row['pairs'], 'Z bins', row['z_bins'],
                      'cross', len(row['height_pairs']), 'source rows', row['unique_rows'])
                for key in ('local', 'cross_height'):
                    data = row['modes']['H'][key]
                    if data['D']['n']:
                        print(key, {arm: (t['low_count'], round(t['median'], 6)) for arm,t in data.items()})
            else:
                print(face, site, 'no pairs')
        combined = aggregate(by_site)
        results['faces'][face] = dict(sites=by_site, equal_site=combined)
        print(face, combined)
    (HERE/'turn-score.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    run()
