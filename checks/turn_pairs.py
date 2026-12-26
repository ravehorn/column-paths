"""Match neighboring PHerc1667 layers on fixed local rays. No fit data used."""
import json
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from turn_data import HERE, SITES, points, sha


LINE = HERE / 'centerline.json'
LINE_SHA = '23406e557039cdba9effa8147773a665911b99b3713dc7156bd7550c25cd8037'
PAIRS = HERE / 'turn-pairs.json'
FACES = ('recto', 'verso')


def load_axis():
    if sha(LINE) != LINE_SHA:
        raise ValueError('Center line changed')
    controls = json.loads(LINE.read_text())['control_points']
    axis = np.asarray([[p[key] for key in ('x', 'y', 'z')] for p in controls])
    if not np.all(np.diff(axis[:, 2]) > 0) or axis[0, 2] > 11264 or axis[-1, 2] < 15360:
        raise ValueError('Invalid center line')
    return axis


def center(axis, z):
    return np.stack([np.interp(z, axis[:, 2], axis[:, dim]) for dim in [0, 1]], axis=-1)


def indexed_groups(xyzrow, axis):
    """Map label, quarter degree, and 16-voxel Z bin to points in source order."""
    data = np.vstack(xyzrow)
    xy = data[:, :2] - center(axis, data[:, 2])
    theta = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2 * np.pi)
    radius = np.linalg.norm(xy, axis=1)
    data = np.column_stack((data, theta, radius))
    a = np.floor(np.rad2deg(theta) * 4).astype(np.int64)
    z = np.floor(data[:, 2] / 16).astype(np.int64)
    if np.any((a < 0) | (a >= 1440)) or np.any((z < 0) | (z >= 10000)):
        raise ValueError('Invalid ray bin')
    # No angle bin wraps the +x seam. All sites are far from that seam.
    code = a * 10000 + z
    order = np.argsort(code, kind='stable')
    values, start = np.unique(code[order], return_index=True)
    data = data[order]
    return {divmod(int(k), 10000): data[i:j]
            for k, i, j in zip(values, start, list(start[1:]) + [len(order)])}


def closest(g, h):
    """Return shortest (arc, Z) distance, matching original record order on ties."""
    r = np.median(np.r_[g[:, 5], h[:, 5]])
    a = np.column_stack((g[:, 4] * r, g[:, 2]))
    b = np.column_stack((h[:, 4] * r, h[:, 2]))
    nearest = cKDTree(b).query(a, k=1)[0]
    i = np.argmin(nearest)
    d2 = ((b - a[i]) ** 2).sum(axis=1)
    j = np.argmin(d2)
    return float(np.sqrt(d2[j])), g[i], h[j]


def build():
    axis = load_axis()
    all_points = {s: {f: {} for f in FACES} for s in SITES}
    for site, i, face, label, w, p, touching in points():
        if face not in FACES:
            continue
        if face != label:
            raise ValueError('Inconsistent label')
        xyz = p[~touching]
        if len(xyz):
            all_points[site][face].setdefault(w, []).append(
                np.column_stack((xyz, np.full(len(xyz), i))))
    out = {'sites': {}, 'audit': {}}
    for site in SITES:
        out['sites'][site] = {}
        out['audit'][site] = {}
        for face in FACES:
            data = all_points[site][face]
            by_w = {w: indexed_groups(v, axis) for w, v in data.items()}
            audit = Counter()
            pairs = []
            for w in sorted(by_w):
                if w+1 not in by_w:
                    continue
                left, right = by_w[w], by_w[w+1]
                for a, z in sorted(left.keys() & right.keys()):
                    audit['common'] += 1
                    g, h = left[a, z], right[a, z]
                    if min(len(g), len(h)) < 3:
                        audit['sparse'] += 1
                        continue
                    if max(np.ptp(g[:, 5]), np.ptp(h[:, 5])) > 48:
                        audit['wide'] += 1
                        continue
                    mismatch, p, q = closest(g, h)
                    if mismatch > 2:
                        audit['unmatched'] += 1
                        continue
                    dist = float(np.linalg.norm(q[:3] - p[:3]))
                    if dist < 16:
                        audit['short'] += 1
                        continue
                    if p[5] <= q[5]:
                        audit['unexpected_order_kept'] += 1
                    audit['retained'] += 1
                    pairs.append(dict(w=w, angle=a, zbin=z, row0=int(p[3]), row1=int(q[3]),
                                      p=p[:3].tolist(), q=q[:3].tolist(),
                                      mismatch=mismatch, gap=dist, dr=float(p[5]-q[5])))
            out['sites'][site][face] = pairs
            out['audit'][site][face] = dict(audit)
            print(site, face, dict(audit))
    PAIRS.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(PAIRS.name, sha(PAIRS))


if __name__ == '__main__':
    build()
