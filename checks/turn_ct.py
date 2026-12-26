"""Reproduce the prespecified local CT quality check with a bounded public download."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import urllib.request

import numpy as np

from turn_data import HERE, SITES, sha
from turn_pairs import PAIRS


ROOT = ('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
        'PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0/')
CACHE = HERE / 'ct'
HASHES = Path(__file__).resolve().parent / 'ct-manifest.json'
EDGE = 128
OFFSETS = np.asarray([-16., -12., -8., 8., 12., 16.])
PAIR_SHA = '062753bc98878b76483e2b321c8d97c2d5bf9cea8ffbf417485a4781c785f441'
META = {'shape': [37076, 15229, 15229], 'chunks': [EDGE]*3, 'dtype': '|u1',
        'fill_value': 0, 'order': 'C', 'filters': None, 'dimension_separator': '/',
        'compressor': None, 'zarr_format': 2}


def samples(pairs):
    a = np.asarray([[row['p'], row['q']] for row in pairs])
    v = a[:, 1] - a[:, 0]
    d = np.linalg.norm(v, axis=1)
    if not np.all(np.isfinite(d) & (d >= 16)):
        raise ValueError('Pair separation outside frozen population')
    return a[:, :, None, :] + (v/d[:, None])[:, None, None, :]*OFFSETS[None, None, :, None]


def corner_values(xyz):
    """Return all eight trilinear neighbors in public storage order."""
    coord = xyz.reshape(-1, 3)[:, ::-1]
    whole = np.floor(coord).astype(np.int64)
    frac = coord - whole
    corners = np.asarray(list(itertools.product([0, 1], repeat=3)))
    ind = whole[:, None, :] + corners[None, :, :]
    weights = np.where(corners[None, :, :] == 1, frac[:, None, :], 1-frac[:, None, :]).prod(axis=2)
    if (ind < 0).any() or (ind >= META['shape']).any() or not np.allclose(weights.sum(axis=1), 1):
        raise ValueError('Invalid native-coordinate points')
    return ind, weights


def chunk_names(ind):
    group, lookup = np.unique((ind // EDGE).reshape(-1, 3), axis=0, return_inverse=True)
    names = ['/'.join(str(int(v)) for v in group_id) for group_id in group]
    if len(names) > 40:
        raise ValueError('Unexpected public download size')
    return names, lookup.reshape(ind.shape[:-1])


def api_get(item, maximum):
    req = urllib.request.Request(ROOT + item, headers={'User-Agent': 'Columnpaths-research/0.1'})
    with urllib.request.urlopen(req, timeout=40) as data:
        block = data.read(maximum+1)
        if data.status != 200 or len(block) > maximum:
            raise ValueError('Invalid data in ' + item)
        return block


def load_chunks(names, fetch):
    expected = json.loads(HASHES.read_text()) if HASHES.exists() else None
    if expected is not None and set(names) != set(expected):
        raise ValueError('Different CT chunk inventory')
    if fetch:
        meta = json.loads(api_get('.zarray', 2048))
        if meta != META:
            raise ValueError('Unexpected zarr layout')
        CACHE.mkdir(exist_ok=True)

    def handle(item):
        dst = CACHE / item.replace('/', '-')
        if not dst.exists() and fetch:
            data = api_get(item, EDGE**3)
            if len(data) != EDGE**3:
                raise ValueError('Truncated chunk ' + item)
            dst.write_bytes(data)
        if dst.stat().st_size != EDGE**3:
            raise ValueError('Chunk length mismatch')
        digest = sha(dst)
        if expected is not None and expected[item] != digest:
            raise ValueError('Chunk hash mismatch in ' + item)
        return digest

    with ThreadPoolExecutor(max_workers=3) as pool:
        digests = dict(zip(names, pool.map(handle, names)))
    if expected is None:
        if not fetch:
            raise ValueError('Missing source manifest')
        HASHES.write_text(json.dumps(digests, indent=2, sort_keys=True) + '\n')
    print(len(names), 'chunks,', len(names)*EDGE**3, 'bytes')


def read_at(xyz, fetch):
    ind, weights = corner_values(xyz)
    names, lookup = chunk_names(ind)
    load_chunks(names, fetch)
    values = np.empty_like(weights)
    for j, name in enumerate(names):
        blk = np.fromfile(CACHE/name.replace('/', '-'), dtype=np.uint8).reshape((EDGE,)*3)
        active = lookup == j
        values[active] = blk[tuple((ind[active] % EDGE).T)]
    return ((values * weights).sum(axis=-1)).reshape(xyz.shape[:-1])


def run(fetch=False):
    if sha(PAIRS) != PAIR_SHA:
        raise ValueError('Unexpected pair set')
    data = json.loads(PAIRS.read_text())['sites']
    keys, pairs = [], []
    for key in SITES:
        for r in data[key]['recto']:
            keys.append(key)
            pairs.append(r)
    positions = samples(pairs)
    samples_l0 = read_at(positions, fetch)
    contrasts = np.median(samples_l0[:, :, :3], axis=2) - np.median(samples_l0[:, :, 3:], axis=2)
    out = {'sites': {}, 'offsets': OFFSETS.tolist(), 'pairs_sha': PAIR_SHA}
    for key in SITES:
        mask = np.array(keys) == key
        stats = {'pairs': int(mask.sum())}
        if np.any(mask):
            c, vals = contrasts[mask], samples_l0[mask]
            loc = positions[mask]
            lo, hi = np.array(SITES[key])[::2], np.array(SITES[key])[1::2]
            stats.update(
                contrast_medians=np.median(c, axis=0).tolist(),
                both_positive=int((c > 0).all(axis=1).sum()),
                both_ge10=int((c >= 10).all(axis=1).sum()),
                zeros=int((vals == 0).sum()),
                outside_box=int(((loc < lo) | (loc >= hi)).any(axis=-1).sum()),
                samples=int(vals.size),
            )
        print(key, stats)
        out['sites'][key] = stats
    out['contrasts_in_pair_order'] = contrasts.tolist()
    out['intensities_in_pair_order'] = samples_l0.tolist()
    (HERE/'ct-score.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='Fetch missing public native CT data')
    run(parser.parse_args().fetch)
