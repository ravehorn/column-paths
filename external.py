"""Use other authors' input curves without changing the registered anchor frame.

All anchors are checked against the earlier lifting convention. The reference
targets are the segments connecting their original sample positions, not an
inference about their full downstream workflow or winding validity.
"""
import argparse
import hashlib
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import extract
import published
import resample
import retrieve
import spacing
from lift import Surface


def cases(root):
    root=Path(root)
    manifest=retrieve.manifest()
    for group in ('baseline','demo','compare','paris'):
        for name,value in manifest[group].items():
            retrieve.cached(root,name,value)
    raw=(root/'baseline'/'projection.py').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=published.PIN:
        raise ValueError('Unverified source')
    func='\n'.join(raw.decode().splitlines()[103:119])
    scope=dict(np=np)
    exec(compile(func,'pinned_bilinear_xyz','exec'),scope)
    reports=json.loads((root/'published.json').read_text())
    for name,q in reports.items():
        records=q['external']['paths']
        if not records:
            continue
        surf=Surface.open(root/'geoms'/'t2'/name)
        with Image.open(root/'t2'/(name+'.jpg')) as im:
            ratio=np.array(im.size)/surf.size
        xyz=np.stack(surf.axes,axis=2).astype('f')
        mask=(np.isfinite(xyz)&(xyz>0)).all(axis=2)
        for i,rec in enumerate(records):
            # In the benchmark, the detector coordinates have been multiplied
            # by two. Undo the pooling when applying the author's ratio.
            uv=(np.asarray(rec['pixels'],float)/2)*(2/ratio)
            expected,ok=scope['bilinear_xyz'](xyz,mask,uv[:,1],uv[:,0])
            centers=uv/(surf.scale*8)-.5
            residual=np.linalg.norm(surf.project(centers)-expected,axis=1)
            err=float(residual.max()) if ok.all() and np.isfinite(residual).all() else None
            yield 'projection/'+name+'/'+str(i),surf,centers,err
    folder=root/'transfer'
    surf=Surface.open(folder/'p4')
    paths=json.loads((folder/'prior.json').read_text())['paths']
    collections=json.loads((folder/'xyz.json').read_text())['collections']
    if len(collections)!=len(paths):
        raise ValueError('Wrong number of published collections')
    for key,collection in collections.items():
        path=paths[int(key)]
        trace=np.column_stack([path['cols'],path['rows']])-.5
        points=collection['points']
        ref=np.array([points[k]['p'] for k in sorted(points,key=int)])*4.
        potential=surf.project(trace)
        valid=np.flatnonzero(np.isfinite(potential).all(axis=1))
        d,j=cKDTree(potential[valid]).query(ref)
        select=valid[j]
        err=float(d.max()) if (np.diff(select)>0).all() else None
        yield 'paris/'+key,surf,trace[select],err


def study(root):
    results={}
    for name,mesh,xy,error in cases(root):
        rec=dict(anchor_error=error,anchors=len(xy))
        results[name]=rec
        if error is None or error>=1e-3:
            rec['status']='unmatched'
        else:
            runs=list(mesh.runs(xy))
            if len(runs)!=1 or len(runs[0][1])!=len(xy):
                rec.update(status='split',parts=len(runs))
            else:
                try:
                    xyz=runs[0][1]
                    report=resample.refine(mesh,xy,xyz)
                    control=spacing.controls(mesh,dict(centers=xy,xyz=xyz,refinement=report))
                    rec.update(status='ok',comparisons=control)
                except ValueError as exc:
                    rec.update(status='rejected',reason=str(exc))
        show=rec.get('comparisons',{})
        print(name,rec['status'],len(xy),error,
              *(f"{k} {v['observed']:.4f}/{v['bound']:.4f} ({v['points']})" for k,v in show.items()),
              rec.get('reason',''),flush=True)
    if len(results)!=15:
        raise ValueError('Unexpected external cohort')
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--reviewed-source',action='store_true',required=True)
    p.add_argument('-o','--output',type=Path,required=True)
    opt=p.parse_args()
    summary=study(opt.root)
    extract.dump(opt.output,summary)
