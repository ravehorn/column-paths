"""Reproduce the six-site coverage audit, offline after public data retrieval."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import os
CONFIG = Path(__file__).resolve().parent
HERE = Path(os.environ['COLUMN_PATHS_DATA']).resolve() / 'checks'
PARQUET = HERE / 'two-faced.parquet'
SHA = '769447044cda0f8e9e60df054a445d231fdeb586bdf5769c6358907cf611c8de'
SITES = {
    'A1': (3020.980, 4113.863, 8300.061, 9226.055, 11264, 12800),
    'A2': (4802.482, 6016.087, 2312.387, 3522.043, 11264, 12800),
    'A3': (7943.511, 9473.031, 7963.884, 9054.272, 11264, 12800),
    'B1': (3108.545, 4079.140, 8257.485, 9232.249, 13824, 15360),
    'B2': (4616.964, 5649.476, 2450.143, 3456.963, 13824, 15360),
    'B3': (7390.775, 8541.134, 7850.495, 8922.932, 13824, 15360),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def points():
    if sha(PARQUET) != SHA:
        raise ValueError('The public two-faced release differs from the checked file.')
    f = pq.ParquetFile(PARQUET)
    cols = ['group', 'label', 'winding', 'points_zyx', 'touching']
    if f.metadata.num_rows != 296339:
        raise ValueError('Row count mismatch')
    offset = 0
    for batch in f.iter_batches(batch_size=8192, columns=cols, use_threads=False):
        groups, labels, winding, geom, touch = batch.columns
        xyz = geom.values.values.to_numpy().reshape(-1, 3)[:, ::-1]
        ends = geom.offsets.to_numpy()
        if ends[0] != 0 or ends[-1] != len(xyz) or not np.isfinite(xyz).all():
            raise ValueError('Unexpected point layout')
        touch_offsets = touch.offsets.to_numpy()
        touching = touch.values.to_numpy(zero_copy_only=False)
        x, y, z = xyz.T
        for key, (x0, x1, y0, y1, z0, z1) in SITES.items():
            mask = ((z >= z0) & (z < z1) & (y >= y0) & (y < y1)
                    & (x >= x0) & (x < x1))
            if not mask.any():
                continue
            row_ids = np.searchsorted(ends[1:], np.flatnonzero(mask), side='right')
            for i in np.unique(row_ids):
                group = groups[i].as_py()
                w = winding[i].as_py()
                a, b = ends[i:i+2]
                local = mask[a:b]
                p = xyz[a:b][local].astype(np.float64)
                hit = None
                if group in ('recto', 'verso'):
                    u, v = touch_offsets[i:i+2]
                    if v-u != b-a or w is None:
                        raise ValueError('Missing face metadata')
                    hit = touching[u:v][local]
                yield key, int(offset+i), group, labels[i].as_py(), w, p, hit
        offset += batch.num_rows
    if offset != f.metadata.num_rows:
        raise ValueError('Short read')


def coverage():
    summary = {k: {} for k in SITES}
    for key, i, group, label, w, p, hit in points():
        name = group if group != 'scribble' else 'scribble-' + label
        row = summary[key].setdefault(name, {}).setdefault(str(w), {
            'rows': 0, 'points': 0, 'touching': 0, 'z_min': 1e9, 'z_max': -1e9})
        row['rows'] += 1
        row['points'] += len(p)
        row['touching'] += int(hit.sum()) if hit is not None else 0
        row['z_min'] = min(row['z_min'], float(np.min(p[:, 2])))
        row['z_max'] = max(row['z_max'], float(np.max(p[:, 2])))
    for key, groups in summary.items():
        print(key)
        for group, turns in groups.items():
            print(' ', group, ' '.join(
                f"{w}={r['rows']}/{r['points']}/{r['touching']}" for w, r in sorted(turns.items())))
    (HERE / 'coverage.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    coverage()
