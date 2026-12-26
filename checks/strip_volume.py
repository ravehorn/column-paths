"""Sparse PHerc1667 CT cache. Python 3.9 + NumPy. Fetch is explicit and bounded."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np


import os
CONFIG = Path(__file__).resolve().parent
HERE = Path(os.environ['COLUMN_PATHS_DATA']).resolve() / 'checks'
ROOT = ('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
        'PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/')
PATHS = HERE / 'matched-strips.json'
PATH_SHA = '40a231139a8c49e4e18288b8d1313b86e351ad9cf6385ad20919c9b197128629'
CACHE = HERE / 'strip-ct'
HASHES = Path(__file__).resolve().parent / 'strip-ct-manifest.json'
EDGE = 128
PADDING = [24, 24, 12]
META = {'shape': [9269, 3808, 3808], 'chunks': [EDGE]*3, 'dtype': '|u1',
        'fill_value': 0, 'order': 'C', 'filters': None, 'dimension_separator': '/',
        'compressor': None, 'zarr_format': 2}


def paths():
    data = PATHS.read_bytes()
    if hashlib.sha256(data).hexdigest() != PATH_SHA:
        raise ValueError('Different station set')
    return {k: {arm: np.array(xyz, dtype=np.float64)/4 for arm, xyz in v.items()}
            for k, v in json.loads(data).items()}


def bounds(p, q):
    """Paired L2 XYZ bounding box inclusive of both stations and their context."""
    lo = np.floor(np.minimum(p, q) - PADDING).astype(int)
    hi = np.ceil(np.maximum(p, q) + PADDING).astype(int)
    if np.any(lo < 0) or np.any(hi >= META['shape'][::-1]):
        raise ValueError('Outside volume')
    return lo, hi


def names_for(lo, hi):
    start = lo[::-1] // EDGE
    stop = hi[::-1] // EDGE
    for zyx in np.ndindex(tuple(stop-start+1)):
        yield '/'.join(str(int(v)) for v in start + zyx)


def inventory():
    needed = set()
    for arms in paths().values():
        for p, q in zip(arms['S'], arms['D']):
            needed.update(names_for(*bounds(p, q)))
    if len(needed) != 54:
        raise ValueError('Unexpected public CT footprint')
    return sorted(needed)


def get(item, maximum):
    req = urllib.request.Request(ROOT + item, headers={'User-Agent': 'Columnpaths-research/0.1'})
    with urllib.request.urlopen(req, timeout=50) as remote:
        data = remote.read(maximum+1)
        if remote.status != 200 or len(data) > maximum:
            raise ValueError('Unexpected response for ' + item)
        return data


def chunk_file(name):
    return CACHE / name.replace('/', '-')


def prepare(fetch=False):
    names = inventory()
    expected = json.loads(HASHES.read_text()) if HASHES.exists() else None
    if expected is not None and set(expected) != set(names):
        raise ValueError('Different CT chunk inventory')
    if fetch:
        attrs = json.loads(get('.zattrs', 65536))['multiscales'][0]
        transforms = next(s for s in attrs['datasets'] if s['path'] == '2')['coordinateTransformations']
        if (json.loads(get('2/.zarray', 2048)) != META
                or [x['name'] for x in attrs['axes']] != ['z', 'y', 'x']
                or transforms != [{'scale': [4., 4., 4.], 'type': 'scale'}]):
            raise ValueError('Unrecognized CT grid')
        CACHE.mkdir(exist_ok=True)

    def check(name):
        local = chunk_file(name)
        if fetch and not local.exists():
            buf = get('2/' + name, EDGE**3)
            if len(buf) != EDGE**3:
                raise ValueError('Short CT block ' + name)
            local.write_bytes(buf)
        if local.stat().st_size != EDGE**3:
            raise ValueError('Incorrect chunk length')
        digest = hashlib.sha256(local.read_bytes()).hexdigest()
        if expected is not None and digest != expected[name]:
            raise ValueError('Bad SHA256 for ' + name)
        return digest

    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes = dict(zip(names, pool.map(check, names)))
    if expected is None:
        if not fetch:
            raise ValueError('Missing source manifest')
        HASHES.write_text(json.dumps(hashes, indent=2, sort_keys=True) + '\n')
    print(len(names), 'L2 CT chunks,', len(names)*EDGE**3, 'bytes')


@lru_cache(maxsize=10)
def chunk(name):
    return np.fromfile(chunk_file(name), dtype=np.uint8).reshape((EDGE,)*3)


def subvolume(lo, hi):
    """Stitch raw CT in ZYX order from inclusive L2 integer XYZ bounds."""
    out = np.empty(tuple((hi-lo+1)[::-1]), dtype=np.uint8)
    for name in names_for(lo, hi):
        origin = np.array([int(n) for n in name.split('/')])*EDGE
        begin = np.maximum(origin, lo[::-1])
        end = np.minimum(origin + EDGE, hi[::-1]+1)
        src = tuple(slice(a, b) for a, b in zip(begin-origin, end-origin))
        dst = tuple(slice(a, b) for a, b in zip(begin-lo[::-1], end-lo[::-1]))
        out[dst] = chunk(name)[src]
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='Fetch missing public native CT data')
    prepare(parser.parse_args().fetch)
