"""Same point budgets. Compare interpolation against the lifted *entire* path.

Use the original polyline as a fixed coordinate system. Samples that cut
a corner must be checked on both sides, even if neither end was retained.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import audit
from lift import Surface
import resample


def arc_length(xy):
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if len(ds)<1 or not np.isfinite(ds).all() or ds.min()<=0:
        raise ValueError('Expected distinct finite UV vertices')
    return np.r_[0.,np.cumsum(ds)]


def intervals(arc,count):
    """Equal pieces within each anchor interval, splitting longest averages first."""
    if count<len(arc):
        raise ValueError('Cannot retain all anchors')
    lengths=np.diff(arc)
    n=np.ones(len(lengths),dtype=int)
    for _ in range(count-len(arc)):
        n[np.argmax(lengths/n)]+=1
    return np.concatenate([np.linspace(a,b,num=m+1)[:-1] for a,b,m in zip(arc,arc[1:],n)]+[arc[-1:]])


def interpolate(positions,s,points):
    return np.column_stack([np.interp(positions,s,row) for row in np.asarray(points).T])


def compare(mesh,source,locations,xyz):
    """Continuous upper bound, plus observed lower bound, in native voxels."""
    arc=arc_length(source)
    if (len(locations)!=len(xyz) or len(locations)<2 or
            not (np.isfinite(locations).all() and (np.diff(locations)>0).all()) or
            locations[0]!=arc[0] or locations[-1]!=arc[-1]):
        raise ValueError('Need strictly increasing arc length and original endpoints')
    marks=np.union1d(arc,locations)
    p=interpolate(marks,arc,source)
    q=interpolate(marks,locations,xyz)
    _,_,_,upper,seen,_=resample.pieces(mesh,p,q,tight=True)
    return dict(points=len(xyz),observed=float(seen.max()),bound=float(upper.max()))


def chain(row):
    xy=np.asarray(row['centers'])
    s=arc_length(xy)
    r=row['refinement']
    dist=np.interp(r['position'],np.arange(len(s)),s)
    return xy,s,dist,np.array(r['xyz'])


def controls(mesh,row):
    xy,arc,s,dense=chain(row)
    result={'input':compare(mesh,xy,arc,np.asarray(row['xyz'])),
            'adapted':compare(mesh,xy,s,dense),
            'float32':compare(mesh,xy,s,dense.astype(np.float32).astype(float))}
    for key,loc in (('equal',np.linspace(0,arc[-1],len(s))),('anchored',intervals(arc,len(s)))):
        lifted=mesh.project(interpolate(loc,arc,xy))
        result[key]=compare(mesh,xy,loc,lifted)
    return result


def examples(root,bundle,initial_study=False):
    file=Path(bundle).read_text()
    if not file.startswith('window.columnExamples=') or file[-2:]!=';\n':
        raise ValueError('Expected the generated review bundle')
    items=json.loads(file.split('=',1)[1][:-2])['items']
    for info in items:
        if not info['paths']:
            continue
        folder=audit.fixture(root,info['example'])
        mesh=Surface.open(folder)
        for key,row in info['paths'].items():
            if initial_study:
                row['refinement']=resample.refine(mesh,row['centers'],row['xyz'],initial_study=True)
            yield info['example']+'/'+key,mesh,row


def describe(rows):
    if len(rows)!=49:
        raise ValueError('Test set has changed')
    for key in next(iter(rows.values())):
        records=[item[key] for item in rows.values()]
        points=sum(item['points'] for item in records)
        y=np.array([item['observed'] for item in records])
        z=np.array([item['bound'] for item in records])
        if (y>z+1e-8).any() or not np.isfinite(y+z).all():
            raise ValueError('Invalid error bounds')
        print(key,points,int((y>resample.LIMIT).sum()),'proven misses,',
              int((z<=resample.LIMIT).sum()),'within, median peak %.6f, max observed %.6f, max bound %.6f'%
              (np.median(y),y.max(),z.max()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('bundle',type=Path)
    p.add_argument('--initial-study',action='store_true',help='Reproduce the double-only construction')
    p.add_argument('-o','--output',type=Path,required=True)
    args=p.parse_args()
    study={key:controls(mesh,row) for key,mesh,row in examples(args.root,args.bundle,args.initial_study)}
    describe(study)
    with args.output.open('x') as out:
        json.dump(study,out,allow_nan=False,indent=2,sort_keys=True)
        out.write('\n')
