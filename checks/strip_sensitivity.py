"""Post hoc derivative and common-gradient checks. No external actions."""
import json
import sys
from pathlib import Path

import numpy as np

from strip_score import aggregate, angle
from strip_volume import HERE, paths
from turn_data import sha


def original_lines():
    code = Path(__file__).resolve().parents[1]
    if sha(code/'fibers.py') != '0ee9104c70ef97205501c26eec49399d7e0d57f14935ccbafe6ee7738db984c4':
        raise ValueError('Parent fit pipeline changed')
    sys.path.insert(0, str(code))
    import fibers
    mesh = fibers.Surface.open(HERE.parent/'geoms'/'samples'/'w023')
    records = json.loads((HERE.parent/'eval.json').read_text())['w023']
    curves = {key: [list(mesh.runs(row['pixels'])) for row in records[tag]]
              for key, tag in [('S', 'straight'), ('D', 'dynamic')]}
    full = {}
    for k, box in fibers.REGIONS.items():
        full[k] = {}
        for key in ('S', 'D'):
            line = fibers.in_box(curves[key][int(k[1])-1], box)/4
            if line[0, 2] > line[-1, 2]:
                line = line[::-1]
            if not np.all(np.diff(line[:, 2]) > 0):
                raise ValueError('Source must be monotone')
            full[k][key] = line
    return full


def local_slopes(line, stations):
    z = line[:, 2]
    reconstructed = np.column_stack([np.interp(stations[:, 2], z, v) for v in line.T])
    np.testing.assert_allclose(reconstructed, stations, rtol=0., atol=1e-8)
    slopes = np.diff(line, axis=0)/np.diff(z)[:, None]
    selectors = [(z[:-1] <= p[2]) & (p[2] <= z[1:]) for p in stations]
    if any(sel.sum() not in (1, 2) for sel in selectors):
        raise ValueError('Failed to bracket a station')
    return [slopes[sel].mean(axis=0) for sel in selectors]


def run():
    scores = json.loads((HERE/'strip-score.json').read_text())
    full = original_lines()
    values = {f'{method}_{loc}': {} for method in ('secant', 'local') for loc in ('own', 'common')}
    for site, arms in paths().items():
        scans = scores['sites'][site]['scans']
        for name in values:
            values[name][site] = {}
        for arm, stations in arms.items():
            directions = {'secant': np.gradient(stations, axis=0),
                          'local': local_slopes(full[site][arm], stations)}
            for method, unit in directions.items():
                own = [angle(u, scan[arm], True) for u, scan in zip(unit, scans)]
                common = [float(np.mean([angle(u, scan[other], True) for other in ('S','D')]))
                          for u, scan in zip(unit, scans)]
                if method == 'secant':
                    np.testing.assert_allclose(own, scores['sites'][site]['tangent'][arm], atol=1e-10)
                values[method+'_own'][site][arm] = own
                values[method+'_common'][site][arm] = common
    results = {name: aggregate(data) for name, data in values.items()}
    for name, result in results.items():
        print(name, {k: round(row['reduction_percent'], 3) for k, row in result['means'].items()},
              result['means']['all'])
    (HERE/'sensitivity.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    run()
