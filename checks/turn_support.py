"""Export the unchanged matched strips from the parent and audit labeled-pair distances."""
from pathlib import Path
import json
import sys

import numpy as np

from turn_data import HERE, SITES, sha


def export_paths():
    code = Path(__file__).resolve().parents[1]
    if sha(code/'fibers.py') != '0ee9104c70ef97205501c26eec49399d7e0d57f14935ccbafe6ee7738db984c4':
        raise ValueError('Parent fit pipeline changed')
    sys.path.insert(0, str(code))
    import fibers
    strips = fibers.strips(HERE.parent)
    out = {}
    for k in SITES:
        arm = strips[k]
        if not np.allclose(arm['S'][:, 2], arm['D'][:, 2]):
            raise ValueError('Strips require shared station heights')
        out[k] = {name: arm[name].tolist() for name in ('S', 'D')}
    (HERE/'matched-strips.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    return strips


def audit(strips):
    pairs = json.loads((HERE/'turn-pairs.json').read_text())['sites']
    out = {}
    for k, rows in pairs.items():
        if not rows['recto']:
            out[k] = None
            continue
        out[k] = {}
        ends = np.array([[r['p'], r['q']] for r in rows['recto']])
        for key in ('S', 'D'):
            x, y, z = strips[k][key].T
            inside = (ends[:, :, 2] >= z[0]) & (ends[:, :, 2] <= z[-1])
            h = np.stack([np.interp(ends[:, :, 2], z, v) for v in (x, y)], axis=-1)
            d = np.where(inside, np.linalg.norm(ends[:, :, :2]-h, axis=-1), np.inf).min(axis=1)
            valid = d[np.isfinite(d)]
            out[k][key] = dict(height_matched=len(valid), total=len(rows['recto']),
                               min_median_max_L0=np.percentile(valid, [0, 50, 100]).tolist())
            print(k, key, out[k][key])
    (HERE/'distance.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    audit(export_paths())
