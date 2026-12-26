"""Audit generated samples by directly reading the mesh with SciPy, independent of lift.py."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
import tifffile
import json
import argparse
import hashlib

def fixture(dir,section):
    kind,key=section.split('/')
    if kind=='transfer':
        return dir/'transfer'/'p4'
    if kind in ('139','172'):
        return dir/'extension'/'meshes'/key
    return dir/'geoms'/('t2' if kind=='second' else kind)/key


def check(shape,current,channels):
    # Test every anchor, 31 interior samples and the midpoint between anchors.
    # This empirical check complements the cell-wise bound.
    r=current['refinement']
    params=np.asarray(r['position'])
    base=np.array(current['centers'])
    xyz=np.array(r['xyz'])
    old=np.array(current['xyz'])
    assert len(params)==len(xyz) and np.all(np.diff(params)>0)
    np.testing.assert_array_equal(params[r['original_indices']],np.arange(len(base)))
    np.testing.assert_array_equal(xyz[r['original_indices']],old)
    def trial(t,data):
        t=np.linspace(t[:-1],t[1:],33)[:-1].T.flatten().tolist()+[t[-1]]
        u,v=[np.interp(t,np.arange(len(base)),p) for p in base.T]
        grid=np.array([(v+.5)*8*shape[1],(u+.5)*8*shape[0]])
        truth=np.column_stack([map_coordinates(c,grid,output=np.float64,order=1) for c in channels])
        along=params if data is xyz else np.arange(len(data))
        approx=np.column_stack([np.interp(t,along,p) for p in data.T])
        return len(t),float(np.linalg.norm(truth-approx,axis=1).max())
    n,err=trial(params,xyz)
    m,base_err=trial(np.arange(len(old)),old)
    if err>r['refined_bound']+1e-7 or err>2.0000001 or base_err>r['original_bound']+1e-7:
        raise ValueError('Measured departure exceeds declared bound')
    return dict(control_vertices=len(old),subdivided_count=r['before_compaction'],export_points=len(params),
                original_samples=m,original_max=base_err,refined_samples=n,refined_max=err,bound=r['refined_bound'])


def audit(root,js):
    file=Path(js).read_text()
    if not file.startswith('window.columnExamples=') or file[-2:]!=';\n':
        raise ValueError('Expected generated Column Paths fixture')
    data=json.loads(file.split('=',1)[1][:-2])
    if len(data['items'])!=28 or len(data['profiles'])!=5:
        raise ValueError('Missing review example')
    tracks={}
    for info in data['items']:
        home=fixture(root,info['example'])
        scale=json.loads((home/'meta.json').read_text())['scale']
        for name,value in info['geometry_sha256'].items():
            if name not in {'.zattrs','meta.json','x.tif','y.tif','z.tif'}:
                raise ValueError('Unexpected file in manifest')
            if hashlib.sha256((home/name).read_bytes()).hexdigest()!=value:
                raise ValueError(f'Geometry changed in {home}')
        xyz=[tifffile.memmap(home/(key+'.tif'),mode='r') for key in 'xyz']
        for key,p in info['paths'].items():
            stats=check(scale,p,xyz)
            tracks[info['example']+'/'+key]=stats
    if len(tracks)!=49:
        raise ValueError('Missing test tracks')
    return tracks


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('root',type=Path)
    args.add_argument('bundle',type=Path)
    opt=args.parse_args()
    tracks=audit(opt.root,opt.bundle)
    res=list(tracks.values())
    print('Tracks',len(tracks))
    for k in ('control_vertices','subdivided_count','export_points','original_samples','refined_samples'):
        print(k,sum(x[k] for x in res))
    print('Original above two voxels',sum(x['original_max']>2 for x in res))
    for k in ('original_max','refined_max','bound'):
        print(k,'median',np.median([x[k] for x in res]),'max',max(x[k] for x in res))
